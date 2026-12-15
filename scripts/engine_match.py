"""E9 (spec §4.8, E9 plan, fixed Nov 30 before anything was run; details of the later parts fixed
Dec 4, before they were run): our 8×8 finals against Lievaart's 1987 engine.

    python scripts/engine_match.py                      # make engine-match
    python scripts/engine_match.py --part targets       # make engine-match-targets
    python scripts/engine_match.py --part original      # make engine-match-original
    python scripts/engine_match.py --part deeper        # make engine-match-deeper
    python scripts/engine_match.py --part curve         # make lievaart-curve
    python scripts/engine_match.py --part edax          # make edax-ladder (needs make edax)

- main: the demo's two finals against the port (src/othello_rl/lievaart.py) at levels 1, 2 and 3
  (hewgill.com's Easy, Medium and Hard: 2, 3 and 4 plies, no endgame deepening).
  → tables/e6-8x8/engine_match.{txt,json}
- targets (exploratory): all 8 finals against level 3, the same games as main, and N's mean score
  minus A's with the exact permutation test over the 70 4/4 splits (one-sided, N higher, as E8).
  → tables/e6-8x8/engine_match_targets.{txt,json}
- original: the demo's two finals as Black against the compiled C program (scripts/lievaart_c.py,
  `make lievaart-check` builds it) at levels 1-6, with its endgame deepening: one game per level.
  Until the program deepens, each of its moves is checked against the port's.
  → tables/e6-8x8/engine_match_original.{txt,json}
- deeper (the plan's "if time" row): the demo's two finals against the port at levels 4 and 5, on
  the bank's first 50 openings (100 games), to find where each starts to lose.
  → tables/e6-8x8/engine_match_deeper.{txt,json}
- curve (added Dec 14, exploratory, fixed before running): every checkpoint of the demo's two runs
  against level 3, the main result's games, with each game's disc margin; then the nightly copies'
  level-3 scores (runs/ft-8x8, measured every night in the same setting), from 1M games on. The 1M
  checkpoints are the finals, so they must reproduce the targets part's rows: checked.
  → tables/e6-8x8/lievaart_curve.{txt,json}
- edax (E11, fixed Dec 14 before running): the demo's two finals against Edax (src/othello_rl/edax.py,
  built by `make edax`) at levels 1-10, the main result's games with Edax in Lievaart's place, plus
  each game's disc margin and the two games from the standard start.
  → tables/e6-8x8/edax_ladder.{txt,json}

In main, targets and deeper, each agent and level plays the 8×8 opening bank
(data/openings_8x8.json), each opening with each colour (evaluate.play_match), reported as a score
with a Wilson 95% interval, plus the two games from the standard start, one per colour, with their
disc counts. The agents play greedily (epsilon 0), as on the site. The engine is deterministic; an
agent is too, except where its Q-values tie exactly (late in a won game, at 1.0), which the job's
seeded generator breaks, so a rerun reproduces every game. CPU only, one process per job.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from othello_rl import edax, engine, evaluate, finetune, lievaart, nets, rundir
from othello_rl.lievaart import HEWGILL_LEVELS, LievaartPlayer
from othello_rl.players import NetPlayer, Player
from othello_rl.selfplay import play_games

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "runs" / "e6-8x8"
AGENTS = {  # the demo's two finals (spec §5.1 item 4)
    "August (A: env-pool/seed0)": EXP / "env-pool" / "seed0",
    "Nash (N: negamax-naive/seed1)": EXP / "negamax-naive" / "seed1",
}
LEVELS = (1, 2, 3)
TARGETS_LEVEL = 3
ORIGINAL_LEVELS = (1, 2, 3, 4, 5, 6)
DEEPER_LEVELS = (4, 5)
DEEPER_OPENINGS = 50  # the bank's first 50: 100 games
CURVE_LEVEL = 3
EDAX_LEVELS = tuple(range(1, 11))
FT_ROOT = ROOT / "runs" / "ft-8x8"  # the nightly fine-tuning (spec §5.6)
OPENINGS = ROOT / "data" / "openings_8x8.json"
OUT = ROOT / "tables" / "e6-8x8"
NAMES = {level: name for name, level in HEWGILL_LEVELS.items()}


def _lievaart_c():
    """scripts/lievaart_c.py: the compiled original's driver (Original) and its constants."""
    if "lievaart_c" not in sys.modules:
        spec = importlib.util.spec_from_file_location("lievaart_c", Path(__file__).with_name("lievaart_c.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["lievaart_c"] = module
        spec.loader.exec_module(module)
    return sys.modules["lievaart_c"]


def final_player(run: Path) -> NetPlayer:
    cfg = rundir.load_run_config(run)
    games, ckpt = rundir.list_checkpoints(run)[-1]
    if games != cfg.games:
        raise ValueError(f"{run}: the last checkpoint is at {games} games, not the run's {cfg.games}")
    return NetPlayer(nets.load_net(ckpt, cfg), epsilon=0.0)


def _discs(final: engine.State, agent_black: bool) -> tuple[int, int]:
    """(agent's discs, opponent's discs) in a finished game."""
    black, white = (final.me, final.opp) if final.black_to_move else (final.opp, final.me)
    mine, theirs = (black, white) if agent_black else (white, black)
    return mine.bit_count(), theirs.bit_count()


def _result(mine: int, theirs: int) -> str:
    return "win" if mine > theirs else "draw" if mine == theirs else "loss"


def one(job: tuple[str, str, int, int | None]) -> dict:
    """One agent against the port at one level: the bank's first `n_openings` openings (all of
    them if None), each with each colour, then the two games from the standard start."""
    agent, run, level, n_openings = job
    torch.set_num_threads(1)
    t0 = time.time()
    me, lv = final_player(Path(run)), LievaartPlayer(level)
    rng = np.random.default_rng(0)
    openings = evaluate.load_states(OPENINGS)[:n_openings]
    bank = evaluate.play_match(me, lv, openings, rng)
    start = engine.initial(8)
    start_games = {}
    for agent_black in (True, False):  # one per colour, from the standard start
        (t,) = play_games([me if agent_black else lv], [lv if agent_black else me], [start], rng)
        you, it = _discs(t.final, agent_black)
        result = {1: "win", 0: "draw", -1: "loss"}[t.outcome_for(agent_black)]
        start_games["as_black" if agent_black else "as_white"] = {"result": result, "score": f"{you}-{it}"}
    lo, hi = bank.ci()
    return {
        "agent": agent,
        "level": level,
        "hewgill": NAMES.get(level),
        "bank": {
            "games": bank.games,
            "wins": bank.wins,
            "draws": bank.draws,
            "losses": bank.losses,
            "score": bank.score,
            "ci95": [lo, hi],
        },
        "start": start_games,
        "seconds": round(time.time() - t0, 1),
    }


def table(rows: list[dict], title: str | None = None) -> str:
    lines = [
        title
        or "E9 main result: the demo's finals vs Lievaart (1987), 200 bank games each (100 openings x both colours),",
        "score with Wilson 95% interval; plus the two games from the standard start (agent's discs first).",
        "",
        f"{'agent':<31} {'level':<11} {'score':>6} {'95% CI':>14} {'W-D-L':>10}   from the start",
    ]
    for r in rows:
        b = r["bank"]
        start = ", ".join(f"{v['result']} {v['score']} {k.replace('_', ' ')}" for k, v in r["start"].items())
        level = f"{r['level']} ({r['hewgill']})" if r["hewgill"] else str(r["level"])
        lo, hi = b["ci95"]
        ci = f"[{lo:.3f}, {hi:.3f}]"
        wdl = f"{b['wins']}-{b['draws']}-{b['losses']}"
        lines.append(f"{r['agent']:<31} {level:<11} {b['score']:>6.3f} {ci:>14} {wdl:>10}   {start}")
    return "\n".join(lines) + "\n"


# --- targets: all 8 finals at level 3 ---------------------------------------------------------


def final_runs(exp: Path = EXP) -> list[Path]:
    """The experiment's runs, in condition then seed order."""
    return sorted(p for p in exp.glob("*/seed*") if (p / "config.yaml").exists())


def target_test(rows: list[dict]) -> dict:
    """N's mean bank score minus A's over the runs in `rows` (labelled by run, e.g.
    "negamax-pool/seed1"), with the exact one-sided permutation test (N higher) over every split
    that keeps the group sizes: 70 for 4/4."""
    scores = np.array([r["bank"]["score"] for r in rows])
    is_n = np.array([r["agent"].startswith("negamax") for r in rows])
    if is_n.all() or not is_n.any():
        raise ValueError("the comparison needs runs of both targets")

    def gap(mask: np.ndarray) -> float:
        return float(scores[mask].mean() - scores[~mask].mean())

    observed, count, total = evaluate.permutation_test(gap, is_n)
    return {
        "statistic": "mean bank score of the N finals minus the A finals",
        "n_mean": float(scores[is_n].mean()),
        "a_mean": float(scores[~is_n].mean()),
        "gap": observed,
        "count": count,
        "splits": total,
        "p": count / total,
    }


def targets_text(rows: list[dict], test: dict) -> str:
    title = (
        f"E9 target comparison (exploratory): every 8x8 final vs Lievaart level {TARGETS_LEVEL}, "
        "200 bank games each (100 openings x both colours),"
    )
    demo = {str(run.relative_to(EXP)) for run in AGENTS.values()}
    marked = [{**r, "agent": r["agent"] + (" (site)" if r["agent"] in demo else "")} for r in rows]
    return (
        table(marked, title)
        + "\n"
        + f"N mean {test['n_mean']:.3f}, A mean {test['a_mean']:.3f}: N - A = {test['gap']:+.3f}. "
        + f"Permutation test (one-sided, N higher): {test['count']} of {test['splits']} splits at least "
        + f"as extreme, p = {test['p']:.3f}.\n"
    )


# --- original: the compiled C program, with its endgame deepening -----------------------------


def play_original(binary: Path, level: int, black: Player, rng: np.random.Generator) -> dict:
    """One game from the standard start: `black` against the compiled original at `level`, which
    deepens by 2 a move once fewer than 15 squares are empty (to 10, or 11 from an odd level). While
    it hasn't deepened, each of its moves and values is checked against the port's search."""
    c = _lievaart_c()
    s = engine.initial(lievaart.N)
    u = level  # the original's current level
    moves: list[int] = []
    checked = 0
    deepened_at = None  # empty squares when it first deepened
    with c.Original(binary, level) as original:
        while not engine.is_terminal(s):
            a = black.act([s], rng)[0]
            moves.append(a)
            s, _, done = engine.step(s, a)
            if done:
                break  # the original would wait for a move that never comes: the harness ends it
            empties = 64 - (s.me | s.opp).bit_count()
            if empties < c.ENDGAME_EMPTIES and u < c.MAX_LEVEL:
                u += 2  # done after Black's move, as in its loop
                if deepened_at is None:
                    deepened_at = empties
            w, value = original.reply(a)
            if u == level:
                port = lievaart.search(s, level)
                if port != (w, value):
                    raise AssertionError(
                        f"level {level}, {empties} empty squares: original (move, value) {(w, value)}, port {port}"
                    )
                checked += 1
            if not engine.legal_mask(s)[w]:
                raise AssertionError(f"the original played an illegal move: {_name(w)}")
            moves.append(w)
            s = engine.step(s, w)[0]
    mine, theirs = _discs(s, agent_black=True)
    return {
        "level": level,
        "result": _result(mine, theirs),
        "score": f"{mine}-{theirs}",
        "deepened_at_empties": deepened_at,
        "final_level": u,
        "checked_against_port": checked,
        "moves": " ".join(_name(a) for a in moves),
    }


def _name(a: int) -> str:
    return "pass" if a == lievaart.PASS else "abcdefgh"[a % 8] + str(a // 8 + 1)


def original_job(job: tuple[str, str, int]) -> dict:
    agent, run, level = job
    torch.set_num_threads(1)
    t0 = time.time()
    game = play_original(
        _lievaart_c().binary_path(), level, final_player(Path(run)), np.random.default_rng(0)
    )
    return {"agent": agent, **game, "seconds": round(time.time() - t0, 1)}


def original_text(rows: list[dict]) -> str:
    lines = [
        "E9, the original program: the demo's finals as Black vs Lievaart's compiled lievaart2.c, from the standard",
        "start, one game per level. The original deepens by 2 a move once fewer than 15 squares are empty (up to 10,",
        "or 11 from an odd level); before that, every one of its moves matched the port's (checked). Agent's discs first.",
        "",
        f"{'agent':<31} {'level':>5}   {'result':<12} {'deepened from':>13} {'to':>3}   {'checked':>7}",
    ]
    for r in rows:
        deep = f"{r['deepened_at_empties']} empties" if r["deepened_at_empties"] is not None else "-"
        lines.append(
            f"{r['agent']:<31} {r['level']:>5}   {r['result'] + ' ' + r['score']:<12} {deep:>13} "
            f"{r['final_level']:>3}   {r['checked_against_port']:>7}"
        )
    return "\n".join(lines) + "\n"


# --- curve: every checkpoint of the demo's runs at level 3, then the nightly copies -------------


def _match_fields(stats: evaluate.MatchStats, margins: list[int]) -> dict:
    lo, hi = stats.ci()
    return {
        "games": stats.games,
        "wins": stats.wins,
        "draws": stats.draws,
        "losses": stats.losses,
        "score": stats.score,
        "ci95": [lo, hi],
        "margin_mean": float(np.mean(margins)),
    }


def checkpoint_job(job: tuple[str, str, int, str]) -> dict:
    """One checkpoint against level CURVE_LEVEL: the main result's bank games, seeded 0, bank first."""
    agent, run, games, ckpt = job
    torch.set_num_threads(1)
    t0 = time.time()
    me = NetPlayer(nets.load_net(ckpt, rundir.load_run_config(Path(run))), epsilon=0.0)
    stats, margins = evaluate.play_match_margins(
        me, LievaartPlayer(CURVE_LEVEL), evaluate.load_states(OPENINGS), np.random.default_rng(0)
    )
    return {
        "agent": agent,
        "games_trained": games,
        "level": CURVE_LEVEL,
        "bank": _match_fields(stats, margins),
        "seconds": round(time.time() - t0, 1),
    }


def nightly_rows(root: Path = FT_ROOT) -> list[dict]:
    """Each nightly copy of the demo's agents, each night: its level-CURVE_LEVEL bank score, at the
    source run's games plus the copy's nightly games so far."""
    rows = []
    runs = {str(run.resolve()): agent for agent, run in AGENTS.items()}
    for copy in sorted(p for p in root.glob("*-*") if (p / "copy.json").exists()):
        info = json.loads((copy / "copy.json").read_text())
        agent = runs.get(str((ROOT / info["source"]).resolve()))
        if agent is None:
            continue
        base = rundir.load_run_config(ROOT / info["source"]).games
        for night in finetune.night_dirs(copy):
            ev = json.loads((night / "eval.json").read_text())
            lv = ev.get("lievaart")
            if not lv or lv["level"] != CURVE_LEVEL:
                continue
            meta = json.loads((night / "meta.json").read_text())
            b = lv["bank"]
            rows.append(
                {
                    "agent": agent,
                    "copy": info["name"],
                    "arm": info["arm"],
                    "night": meta["night"],
                    "games_trained": base + meta["total_games"],
                    "bank": {k: b[k] for k in ("games", "wins", "draws", "losses", "score")}
                    | {"ci95": b["ci"]},
                }
            )
    return rows


def check_finals(rows: list[dict], out: Path) -> list[str]:
    """The 1M points against the targets part's rows for the same runs: the same games, so the same
    W-D-L. Raises if they differ."""
    targets = json.loads((out / "engine_match_targets.json").read_text())["rows"]
    by_run = {r["agent"]: r["bank"] for r in targets}
    lines = []
    for agent, run in AGENTS.items():
        final = max((r for r in rows if r["agent"] == agent), key=lambda r: r["games_trained"])["bank"]
        want = by_run[str(run.relative_to(EXP))]
        got, expected = ((b["wins"], b["draws"], b["losses"]) for b in (final, want))
        if got != expected:
            raise AssertionError(f"{agent}: the final checkpoint went {got}, E9's targets row {expected}")
        lines.append(f"{agent}: the 1M point reproduces E9's level-3 row ({'-'.join(map(str, got))})")
    return lines


def curve_text(rows: list[dict], nightly: list[dict], checks: list[str]) -> str:
    lines = [
        f"Level {CURVE_LEVEL} across training (added Dec 14, exploratory): every checkpoint of the demo's runs vs",
        f"Lievaart's port at level {CURVE_LEVEL}, 200 bank games each (100 openings x both colours), greedy;",
        "margin: the mean final disc difference, agent minus engine. Then the nightly copies' level-3 scores.",
        "",
    ]
    for agent in AGENTS:
        lines.append(agent)
        lines.append(f"  {'games':>9} {'score':>6} {'95% CI':>14} {'W-D-L':>10} {'margin':>7}")
        for r in sorted((r for r in rows if r["agent"] == agent), key=lambda r: r["games_trained"]):
            b = r["bank"]
            lo, hi = b["ci95"]
            wdl = f"{b['wins']}-{b['draws']}-{b['losses']}"
            lines.append(
                f"  {r['games_trained']:>9,} {b['score']:>6.3f} {f'[{lo:.3f}, {hi:.3f}]':>14} {wdl:>10} "
                f"{b['margin_mean']:>+7.1f}"
            )
        for arm in ("visitor", "control"):
            ns = [r for r in nightly if r["agent"] == agent and r["arm"] == arm]
            if ns:
                scores = " ".join(f"{r['bank']['score']:.3f}" for r in sorted(ns, key=lambda r: r["night"]))
                lines.append(f"  nightly {arm:<8} (nights 1-{max(r['night'] for r in ns)}): {scores}")
        lines.append("")
    return "\n".join(lines + checks) + "\n"


# --- edax: the demo's finals against Edax's levels (E11) --------------------------------------


def edax_job(job: tuple[str, str, int]) -> dict:
    """One final against Edax at one level: the bank's games (seeded 0, bank first), then the two
    games from the standard start."""
    agent, run, level = job
    torch.set_num_threads(1)
    t0 = time.time()
    me, opponent = final_player(Path(run)), edax.EdaxPlayer(level)
    rng = np.random.default_rng(0)
    stats, margins = evaluate.play_match_margins(me, opponent, evaluate.load_states(OPENINGS), rng)
    return {
        "agent": agent,
        "level": level,
        "bank": _match_fields(stats, margins),
        "start": evaluate.start_games(me, opponent, 8, rng),
        "seconds": round(time.time() - t0, 1),
    }


def edax_text(rows: list[dict]) -> str:
    lines = [
        f"E11 ladder (fixed Dec 14 before running, exploratory): the demo's finals vs Edax {edax.VERSION},",
        "200 bank games per level (100 openings x both colours), greedy; Edax: one thread, no book, level L =",
        "an L-ply search, exact once 2L or fewer squares are empty. margin: mean final disc difference, agent",
        "minus Edax. Then the two games from the standard start (agent's discs first).",
        "",
        f"{'agent':<31} {'level':>5} {'score':>6} {'95% CI':>14} {'W-D-L':>10} {'margin':>7}   from the start",
    ]
    for r in rows:
        b = r["bank"]
        lo, hi = b["ci95"]
        wdl = f"{b['wins']}-{b['draws']}-{b['losses']}"
        start = ", ".join(f"{v['result']} {v['score']} {k.replace('_', ' ')}" for k, v in r["start"].items())
        lines.append(
            f"{r['agent']:<31} {r['level']:>5} {b['score']:>6.3f} {f'[{lo:.3f}, {hi:.3f}]':>14} {wdl:>10} "
            f"{b['margin_mean']:>+7.1f}   {start}"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--part", choices=("main", "targets", "original", "deeper", "curve", "edax"), default="main"
    )
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.part == "main":
        jobs = [(agent, str(run), level, None) for agent, run in AGENTS.items() for level in LEVELS]
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(one, jobs))
        (args.out / "engine_match.json").write_text(json.dumps(rows, indent=1) + "\n")
        text = table(rows)
        (args.out / "engine_match.txt").write_text(text)
    elif args.part == "targets":
        runs = final_runs()
        jobs = [(str(run.relative_to(EXP)), str(run), TARGETS_LEVEL, None) for run in runs]
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(one, jobs))
        test = target_test(rows)
        data = {"level": TARGETS_LEVEL, "rows": rows, "test": test}
        (args.out / "engine_match_targets.json").write_text(json.dumps(data, indent=1) + "\n")
        text = targets_text(rows, test)
        (args.out / "engine_match_targets.txt").write_text(text)
    elif args.part == "deeper":
        jobs = [
            (agent, str(run), level, DEEPER_OPENINGS)
            for agent, run in AGENTS.items()
            for level in DEEPER_LEVELS
        ]
        jobs.sort(key=lambda j: -j[2])  # the slow level first
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(one, jobs))
        rows.sort(key=lambda r: (list(AGENTS).index(r["agent"]), r["level"]))
        (args.out / "engine_match_deeper.json").write_text(json.dumps(rows, indent=1) + "\n")
        title = (
            f"E9, levels 4-5 (the plan's 'if time' row): the demo's finals vs Lievaart (1987), "
            f"{2 * DEEPER_OPENINGS} bank games each (the first {DEEPER_OPENINGS} openings x both colours),"
        )
        text = table(rows, title)
        (args.out / "engine_match_deeper.txt").write_text(text)
    elif args.part == "edax":
        if not edax.binary_path().exists():
            raise SystemExit(f"{edax.binary_path()} isn't built: run `make edax` first")
        jobs = [(agent, str(run), level) for agent, run in AGENTS.items() for level in EDAX_LEVELS]
        jobs.sort(key=lambda j: -j[2])  # the slow levels first
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(edax_job, jobs))
        rows.sort(key=lambda r: (list(AGENTS).index(r["agent"]), r["level"]))
        data = {"edax_version": edax.VERSION, "levels": list(EDAX_LEVELS), "rows": rows}
        (args.out / "edax_ladder.json").write_text(json.dumps(data, indent=1) + "\n")
        text = edax_text(rows)
        (args.out / "edax_ladder.txt").write_text(text)
    elif args.part == "curve":
        jobs = [
            (agent, str(run), games, str(ckpt))
            for agent, run in AGENTS.items()
            for games, ckpt in rundir.list_checkpoints(run)
        ]
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(checkpoint_job, jobs))
        nightly = nightly_rows()
        data = {"level": CURVE_LEVEL, "checkpoints": rows, "nightly": nightly}
        (args.out / "lievaart_curve.json").write_text(json.dumps(data, indent=1) + "\n")
        checks = check_finals(rows, args.out)  # after saving, so a mismatch keeps the games
        text = curve_text(rows, nightly, checks)
        (args.out / "lievaart_curve.txt").write_text(text)
    else:
        binary = _lievaart_c().binary_path()
        if not binary.exists():
            raise SystemExit(f"{binary} isn't built: run `make lievaart-check` first")
        jobs = [(agent, str(run), level) for agent, run in AGENTS.items() for level in ORIGINAL_LEVELS]
        jobs.sort(key=lambda j: -j[2])  # the slow levels first
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = list(ex.map(original_job, jobs))
        rows.sort(key=lambda r: (list(AGENTS).index(r["agent"]), r["level"]))
        (args.out / "engine_match_original.json").write_text(json.dumps(rows, indent=1) + "\n")
        text = original_text(rows)
        (args.out / "engine_match_original.txt").write_text(text)
    print(text)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
