"""E8's pre-registered tests (spec §4.8, "E8 plan"): on the full 8×8 board, does the target change
how well the agent plays from the start (Q1), and how far its score vs greedy falls (Q2)?

    python scripts/e8_tests.py            # runs/e6-8x8 -> tables/e6-8x8/e8_tests.{txt,json}
    make e8-tests

Run it once, after all 8 runs have finished and `make crossplay EXPS=e6-8x8` has written the
across-run round robin. Until then it refuses, and it checks that every run is finished before it
reads a single score, so it can't show a partial result.

Both questions use the same test: an exact permutation test over the 70 ways to split the 8 runs
4/4 (evaluate.permutation_test), one-sided in the direction predicted before the runs existed. p is
the share of the 70 splits whose statistic is at least the observed one, the true split included,
and a test passes if p <= 3/70, i.e. the true split is among the 3 most extreme.

Q1 (primary)    the N runs' mean score against the A runs over the 16 N-vs-A cells of the across-run
                matrix from the starting position (crossplay_finals.json "start": each cell is the
                mean of 5 round robins over each run's last 5 checkpoints). Predicted: high.
Q1 (secondary)  the same on the opening-bank matrix of final checkpoints ("score"). Supporting
                evidence only; Q1's conclusion rests on the primary test.
Q2              each run's drop vs greedy: its mean score_greedy at 40k-100k games (4 eval points)
                minus its mean over its last 10 (820k-1M), positive when the score falls. The
                statistic is the A runs' mean drop minus the N runs'. Predicted: high (N drops less).

Also reported, per run: the early and late greedy levels (a smaller drop from a lower start isn't
robustness) and each run's score against the other target's runs. N-pool vs N-naive and the H4
interaction are descriptive (2 runs against 2) and come from T1 and F4 (`make figures EXPS=e6-8x8`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from othello_rl import rundir
from othello_rl.evaluate import permutation_test

ROOT = Path(__file__).resolve().parents[1]
EXP = "e6-8x8"
RUNS_PER_TARGET = 4  # 2 samplers × 2 seeds
BAR = 3  # pass if at most this many of the splits are at least as extreme (3/70 ≈ 0.043)
METRIC = "score_greedy"
EARLY_GAMES = (40_000, 60_000, 80_000, 100_000)
LATE_GAMES = tuple(range(820_000, 1_000_001, 20_000))  # the last 10 eval points
SHORT = {"env": "A", "negamax": "N"}


class NotReady(Exception):
    """The data the tests need isn't all there yet."""


def _crossplay_module():
    """scripts/crossplay.py, whose own skip rule decides whether the across-run file is current.
    Registered in sys.modules before it runs, as its dataclass needs."""
    if "crossplay" not in sys.modules:
        spec = importlib.util.spec_from_file_location("crossplay", Path(__file__).with_name("crossplay.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["crossplay"] = module
        spec.loader.exec_module(module)
    return sys.modules["crossplay"]


def check_ready(root: Path, exp: str) -> tuple[list[Path], dict[str, Any]]:
    """The experiment's runs and its across-run cross-play result, or NotReady. Only checkpoint
    lists and configs are read before every run is known to be finished."""
    runs = rundir.find_runs(root, exp)
    by_target = {t: [r for r in runs if rundir.run_condition(r)[0] == t] for t in SHORT}
    if any(len(v) != RUNS_PER_TARGET for v in by_target.values()) or len(runs) != 2 * RUNS_PER_TARGET:
        counts = ", ".join(f"{len(v)} {t}" for t, v in by_target.items())
        raise NotReady(
            f"{exp} needs {RUNS_PER_TARGET} env and {RUNS_PER_TARGET} negamax runs, found {counts}"
        )
    unfinished = [r for r in runs if not rundir.is_finished(r)]
    if unfinished:
        names = ", ".join(f"{r.parent.name}/{r.name}" for r in unfinished)
        raise NotReady(
            f"{len(unfinished)} of {len(runs)} runs unfinished ({names}); run once all have finished"
        )
    crossplay = _crossplay_module()
    stale, _ = crossplay.plan(root, exp, ["across"], crossplay.CHECKPOINTS, force=False)
    if stale:
        raise NotReady(f"{stale[0].out} is missing or out of date: make crossplay EXPS={exp}")
    return runs, json.loads((root / exp / rundir.CROSSPLAY_FINALS_FILE).read_text())


def greedy_levels(rows: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """(early, late): a run's mean score vs greedy at EARLY_GAMES and at LATE_GAMES, which must be
    its last 10 eval points. ValueError if the log doesn't have exactly those points."""
    scores = {r["games"]: r[METRIC] for r in rows if METRIC in r}
    missing = [g for g in (*EARLY_GAMES, *LATE_GAMES) if g not in scores]
    if missing:
        raise ValueError(f"no {METRIC} at games {missing}")
    last = tuple(sorted(scores)[-len(LATE_GAMES) :])
    if last != LATE_GAMES:
        raise ValueError(f"the last {len(LATE_GAMES)} eval points are {last}, not 820k-1M as pre-registered")
    return float(np.mean([scores[g] for g in EARLY_GAMES])), float(np.mean([scores[g] for g in LATE_GAMES]))


def cross_target_mean(m: np.ndarray) -> Callable[[np.ndarray], float]:
    """Q1's statistic: the mean of m[i, j] over i in the mask (N) and j outside it (A)."""
    return lambda mask: float(m[np.ix_(mask, ~mask)].mean())


def drop_gap(drops: np.ndarray) -> Callable[[np.ndarray], float]:
    """Q2's statistic: the mean drop outside the mask (A) minus the mean drop inside it (N)."""
    return lambda mask: float(drops[~mask].mean() - drops[mask].mean())


def _test(statistic: Callable[[np.ndarray], float], is_n: np.ndarray) -> dict[str, Any]:
    observed, count, total = permutation_test(statistic, is_n)
    return {
        "statistic": observed,
        "count": count,
        "splits": total,
        "p": count / total,
        "passes": count <= BAR,
    }


def run_tests(runs: Sequence[Path], crossplay: dict[str, Any]) -> dict[str, Any]:
    """Every number the tests and the per-run table report, in crossplay's run order (check_ready
    has made sure the file covers exactly these runs)."""
    names = [p["run"] for p in crossplay["players"]]
    by_name = {f"{r.parent.name}/{r.name}": r for r in runs}
    is_n = np.array([n.startswith("negamax-") for n in names])
    start = np.array(crossplay["start"]["score"], dtype=float)
    bank = np.array(crossplay["score"], dtype=float)
    levels = np.array([greedy_levels(rundir.read_log(by_name[n])) for n in names])
    drops = levels[:, 0] - levels[:, 1]

    def vs_other_target(m: np.ndarray) -> list[float]:
        return [float(m[i, is_n != is_n[i]].mean()) for i in range(len(names))]

    per_run = [
        {"run": n, "early": e, "late": la, "drop": d, "start_vs_other": s, "bank_vs_other": b}
        for n, (e, la), d, s, b in zip(names, levels, drops, vs_other_target(start), vs_other_target(bank))
    ]
    group = {
        t: {"early": float(levels[members, 0].mean()), "late": float(levels[members, 1].mean()),
            "drop": float(drops[members].mean())}
        for t, members in (("A", ~is_n), ("N", is_n))
    }  # fmt: skip
    return {
        "q1_start": _test(cross_target_mean(start), is_n),
        "q1_bank": _test(cross_target_mean(bank), is_n),
        "q2_drop": _test(drop_gap(drops), is_n),
        "greedy": group,
        "per_run": per_run,
        "start_checkpoints": len(crossplay["start"]["players"]),
    }


def _verdict(t: dict[str, Any]) -> str:
    met = "meets" if t["passes"] else "does not meet"
    return f"p = {t['count']}/{t['splits']} = {t['p']:.3f}, {met} the bar (p <= {BAR}/{t['splits']})"


def describe(exp: str, result: dict[str, Any]) -> list[str]:
    q1, q1b, q2, g = result["q1_start"], result["q1_bank"], result["q2_drop"], result["greedy"]
    splits = q1["splits"]
    header = (
        f"E8 pre-registered tests (spec §4.8), runs/{exp}: exact permutation tests over the {splits} ways "
        f"to split the 8 runs 4/4, one-sided; a test passes if p <= {BAR}/{splits} ({BAR / splits:.3f})."
    )
    q1_line = (
        f"Q1 (primary)    from the start: N's mean score vs A = {q1['statistic']:.3f} (16 cells, each "
        f"run's last {result['start_checkpoints']} checkpoints); {_verdict(q1)}"
    )
    levels = (
        f"                A: {g['A']['early']:.3f} at 40k-100k -> {g['A']['late']:.3f} at 820k-1M "
        f"(drop {g['A']['drop']:.3f}); N: {g['N']['early']:.3f} -> {g['N']['late']:.3f} "
        f"(drop {g['N']['drop']:.3f})"
    )
    table_head = (
        "Per run (vs greedy: early = 40k-100k, late = 820k-1M; vs N/A = mean score against the other "
        "target's 4 runs):"
    )
    lines = [
        header,
        "",
        q1_line,
        f"Q1 (secondary)  from the opening bank: N's mean score vs A = {q1b['statistic']:.3f}; {_verdict(q1b)}",
        f"Q2              drop vs greedy, A minus N = {q2['statistic']:+.3f}; {_verdict(q2)}",
        levels,
        "",
        table_head,
        f"  {'run':<22}{'early':>8}{'late':>8}{'drop':>8}{'start vs N/A':>15}{'bank vs N/A':>14}",
    ]
    for r in sorted(result["per_run"], key=lambda r: r["run"]):
        lines.append(
            f"  {r['run']:<22}{r['early']:>8.3f}{r['late']:>8.3f}{r['drop']:>8.3f}"
            f"{r['start_vs_other']:>15.3f}{r['bank_vs_other']:>14.3f}"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", default=EXP)
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    p.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = p.parse_args(argv)
    try:
        runs, crossplay = check_ready(args.runs_root, args.exp)
        result = run_tests(runs, crossplay)
    except NotReady as e:
        sys.exit(f"not ready: {e}")
    lines = describe(args.exp, result)
    out = args.tables / args.exp
    out.mkdir(parents=True, exist_ok=True)
    (out / "e8_tests.txt").write_text("\n".join(lines) + "\n")
    meta = {"created": datetime.now(UTC).isoformat(timespec="seconds"), **rundir.git_info()}
    (out / "e8_tests.json").write_text(json.dumps({**result, **meta}, indent=1) + "\n")
    print("\n".join(lines))
    print(f"-> {out / 'e8_tests.txt'}, {out / 'e8_tests.json'}")


if __name__ == "__main__":
    main()
