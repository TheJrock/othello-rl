"""Checkpoint regret of every run's final agent, MADRID-style (spec §4.7, E5).

    python scripts/regret.py --exp e1-4x4 e2-6x6        # 4 processes
    make regret EXPS="e1-4x4 e2-6x6"

For each run's final checkpoint T, over its board's positions θ:
    4×4  the 7,912 positions of the accuracy eval set (solver.eval_positions_4x4)
    6×6  the 2,000 of data/regret_positions_6x6.json (8-28 empties)
    8×8  none (spec §4.8: no regret on 8×8); --positions supplies a set for any board
it plays V^θ(T, T) once, then reg_R(θ) = V^θ(R, T) - V^θ(T, T) for every reference R in the two
sets of othello_rl.regret (self-history: the run's earlier trained checkpoints; held-out: the
heuristic players and every 5th checkpoint of the experiment's other runs), and on 4×4 the true
regret against π*. -> runs/<exp>/<target>-<sampling>/seed<k>/regret.npz, holding:

    v_tt                       (P,)    int8   V^θ(T, T)
    self_names, self_R         (S,), (S, P)   int8 regrets in -2..2, one row per name
    heldout_names, heldout_R   (H,), (H, P)
    true                       (P,)    int8   4×4 only: V^θ(π*, T) - V^θ(T, T)
    empties, disc_diff         (P,)    int8   per position, for the (empties × disc differential) grid
    meta                       JSON: target, references and positions (with hashes), summaries

Read them with othello_rl.regret.load_regret_file; analyze.py draws F7 and F8 from them. A file
is recomputed only when its target, references or positions change (checkpoints are matched by a
hash of their contents, so a retrained run counts as a change, and E2+'s new runs change every E2
target's held-out set), when an older version of this script wrote it (FORMAT), or with --force.
The held-out set depends on every run, so an experiment with an unfinished run is skipped whole.

Randomness: the nets are greedy, so the random reference and π*'s tie-breaking are the only draws.
Each part gets its own generator, default_rng([RNG_SEED, i]) for the i-th of PARTS, so no part's
numbers depend on which parts ran before it.

CPU only, one thread per process and one target per process (--jobs, default 4), so it runs beside
training on the GPU. Cost (measured Nov 27): ~2 s per reference per target on 4×4 and ~3.6 s on
6×6, so ~25 min for E1 (20 targets, 146 references + π*) and for E2 (12 targets, 130 references).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from othello_rl import evaluate, nets, regret, rundir, solver
from othello_rl.config import Config
from othello_rl.engine import State
from othello_rl.players import NetPlayer

ROOT = Path(__file__).resolve().parents[1]
FORMAT = 1
RNG_SEED = 0
HELDOUT_EVERY = 5  # spec §4.7: every 5th checkpoint of every other run
EVAL_SET_4X4 = "4x4 eval set"  # solver.eval_positions_4x4: every position the accuracy metric uses
POSITIONS = {4: EVAL_SET_4X4, 6: "data/regret_positions_6x6.json"}  # by board size
PARTS = ("tt", "self", "heldout", "true")  # the order of the per-part generators' seeds


def _resolve(path: str) -> Path:
    """Data paths are relative to the repo root, as in the configs."""
    return Path(path) if Path(path).is_absolute() else ROOT / path


def load_table(cfg: Config) -> solver.Table:
    """The 4×4 solve: the run's cached table if it exists, otherwise solved again (~0.5 s)."""
    if cfg.solver_table and _resolve(cfg.solver_table).exists():
        return solver.load_table(_resolve(cfg.solver_table))
    return solver.solve_4x4()


def load_positions(source: str, cfg: Config) -> list[State]:
    if source == EVAL_SET_4X4:
        return solver.eval_positions_4x4(load_table(cfg))
    return evaluate.load_states(_resolve(source))


def positions_sha1(positions: list[State]) -> str:
    text = "\n".join(f"{s.n} {s.me} {s.opp} {int(s.black_to_move)}" for s in positions)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _run_name(run: Path) -> str:
    return f"{run.parent.name}/{run.name}"


@dataclass
class Job:
    """One target: the run's final checkpoint, its two reference sets and the positions."""

    out: Path
    run: Path
    runs: list[Path]  # every run of the experiment (the held-out set comes from the others)
    target: tuple[int, Path]  # (games, path) of the final checkpoint
    source: str  # where the positions come from: EVAL_SET_4X4 or a path
    meta: dict[str, Any]  # what the file is computed from; equal meta means an up-to-date file

    def up_to_date(self) -> bool:
        if not self.out.exists():
            return False
        _, old = regret.load_regret_file(self.out)
        return all(old.get(k) == v for k, v in self.meta.items())


def plan(runs_root: Path, exp: str, force: bool, positions: str | None = None) -> tuple[list[Job], list[str]]:
    """One job per run of the experiment, plus a line for each one skipped."""
    runs = rundir.find_runs(runs_root, exp)
    unfinished = [r for r in runs if not rundir.is_finished(r)]
    if unfinished:
        names = ", ".join(_run_name(r) for r in unfinished)
        return [], [f"skip {exp}: {len(unfinished)} of {len(runs)} runs unfinished ({names})"]
    cfg = rundir.load_run_config(runs[0])
    source = positions or POSITIONS.get(cfg.board)
    if source is None:
        return [], [f"skip {exp}: no regret positions for {cfg.board}×{cfg.board} (--positions to give some)"]
    states = load_positions(source, cfg)
    hashes: dict[Path, str] = {}

    def sha1(path: Path) -> str:  # many targets share each checkpoint, so hash each file once
        if path not in hashes:
            hashes[path] = hashlib.sha1(path.read_bytes()).hexdigest()[:16]
        return hashes[path]

    def refs(picked: list[tuple[str, Path, Path]]) -> list[dict[str, Any]]:
        return [{"name": name, "sha1": sha1(path)} for name, _, path in picked]

    heuristics = [{"name": name, "sha1": None} for name in evaluate.reference_players(cfg.board)]
    jobs = []
    for run in runs:
        games, path = rundir.list_checkpoints(run)[-1]
        meta = {
            "format": FORMAT,
            "target": {"run": _run_name(run), "games": games, "sha1": sha1(path)},
            "references": {
                "self": refs(regret.self_history_checkpoints(run)),
                "heldout": heuristics + refs(regret.heldout_checkpoints(run, runs, HELDOUT_EVERY)),
            },
            "positions": {"count": len(states), "sha1": positions_sha1(states)},
            "rng_seed": RNG_SEED,
        }
        jobs.append(Job(run / rundir.REGRET_FILE, run, runs, (games, path), source, meta))
    notes = []
    if not force:
        current = [j for j in jobs if j.up_to_date()]
        notes = [f"skip {j.out}: up to date (--force to recompute)" for j in current]
        jobs = [j for j in jobs if j not in current]
    return jobs, notes


def compute(job: Job) -> str:
    """Play every position for the target and its references, write the file, return a summary
    line. Runs in a worker process."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = rundir.load_run_config(job.run)
    positions = load_positions(job.source, cfg)
    if positions_sha1(positions) != job.meta["positions"]["sha1"]:
        raise RuntimeError(f"{job.source} changed while {job.out} was being computed")
    gen: dict[str, np.random.Generator] = {
        p: np.random.default_rng([RNG_SEED, i]) for i, p in enumerate(PARTS)
    }
    target = NetPlayer(nets.load_net(job.target[1], cfg), epsilon=0.0, device="cpu", name="target")
    v_tt = regret.position_values(target, target, positions, gen["tt"])

    def matrix(part: str, references: dict) -> tuple[list[str], np.ndarray]:
        expected = [r["name"] for r in job.meta["references"][part]]
        if list(references) != expected:  # the checkpoints changed since plan() looked
            raise RuntimeError(f"{job.out}: {part} references changed while it was being computed")
        return regret.regret_matrix(target, references, positions, gen[part], v_tt=v_tt)

    self_names, self_r = matrix("self", regret.self_history_references(job.run))
    heldout = regret.heldout_references(job.run, job.runs, cfg.board, HELDOUT_EVERY)
    heldout_names, heldout_r = matrix("heldout", heldout)
    arrays: dict[str, Any] = {
        "v_tt": v_tt,
        "self_names": self_names,
        "self_R": self_r,
        "heldout_names": heldout_names,
        "heldout_R": heldout_r,
        "empties": np.array([regret.empties(s) for s in positions], dtype=np.int8),
        "disc_diff": np.array([regret.disc_differential(s) for s in positions], dtype=np.int8),
    }
    if cfg.board == 4:
        arrays["true"] = regret.true_regret_4x4(target, positions, load_table(cfg), gen["true"], v_tt=v_tt)
    summary = summarize(arrays)
    meta = {
        **job.meta,
        "positions_source": job.source,
        "heldout_every": HELDOUT_EVERY,
        "summary": summary,
        "seconds": round(time.perf_counter() - t0, 1),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        **rundir.git_info(),
    }
    regret.save_regret_file(job.out, arrays, meta)
    return f"{job.out}: {describe(summary)}  [{meta['seconds']:.0f}s]"


# --- summaries (printed and kept in meta; F7, F8 and the report's numbers come from analyze.py) ----


def summarize(arrays: dict[str, Any]) -> dict[str, Any]:
    """Per reference set, regret.summarize without the per-reference means (the arrays have
    those). On 4×4 also: the share of positions with true regret > 0, and the share of those
    where some reference (either set) has regret > 0 too."""
    out: dict[str, Any] = {}
    for part in ("self", "heldout"):
        names, r = arrays[f"{part}_names"], arrays[f"{part}_R"]
        if not names:
            out[part] = {"references": 0}
            continue
        s = regret.summarize(r, names)
        out[part] = {"references": len(names), "frac_positive": s["frac_positive"], "mean_max": s["mean_max"]}
    if "true" in arrays:
        lost = np.asarray(arrays["true"]) > 0
        best = np.concatenate([arrays["self_R"], arrays["heldout_R"]]).max(axis=0, initial=-2)
        out["true"] = {
            "frac_positive": float(lost.mean()),
            "found": float((best[lost] > 0).mean()) if lost.any() else None,
        }
    return out


def describe(summary: dict[str, Any]) -> str:
    parts = []
    for part, label in (("self", "self-history"), ("heldout", "held-out")):
        s = summary[part]
        if s["references"] == 0:
            parts.append(f"{label}: no references")
        else:
            parts.append(
                f"{label} ({s['references']} refs) any > 0 at {s['frac_positive']:.1%}, "
                f"mean max {s['mean_max']:.3f}"
            )
    if "true" in summary:
        t = summary["true"]
        found = "" if t["found"] is None else f", {t['found']:.0%} of them found by a reference"
        parts.append(f"true regret > 0 at {t['frac_positive']:.1%}{found}")
    return "; ".join(parts)


# --- entry point --------------------------------------------------------------------------------


def _run_all(jobs: list[Job], workers: int, report: Callable[[str], None]) -> None:
    if workers <= 1:
        for job in jobs:
            report(compute(job))
        return
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(compute, job) for job in jobs]):
            report(future.result())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", nargs="+", required=True, help="experiments, e.g. e1-4x4 e2-6x6")
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    p.add_argument("--positions", help="a positions file (data/README.md format) instead of the board's set")
    p.add_argument("--jobs", type=int, default=4, help="targets at once, one process each")
    p.add_argument("--force", action="store_true", help="recompute files that are up to date")
    args = p.parse_args(argv)

    jobs: list[Job] = []
    for exp in args.exp:
        if not rundir.find_runs(args.runs_root, exp):
            sys.exit(f"no runs found for {exp} under {args.runs_root}")
        exp_jobs, notes = plan(args.runs_root, exp, args.force, args.positions)
        for note in notes:
            print(note)
        jobs += exp_jobs
    if not jobs:
        return
    print(f"{len(jobs)} targets, {min(args.jobs, len(jobs))} at a time", flush=True)
    _run_all(jobs, args.jobs, lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
