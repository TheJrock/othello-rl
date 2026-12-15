"""E10, added Dec 14: the endgame of real games, graded exactly (spec §4.8 E10): `make endgame-grading`.

Fixed in the spec before it was built. The positions come from E9's games of the site's two finals
against Lievaart's level 3 (400 games, replayed): every position with 1-20 empty squares where the
side to move has at least two legal moves, each kept once. Edax (E11) at level 60 gives every legal
move's exact score, and each player's move in each position is graded:

- a mistake: its exact result (win, draw or loss) is worse than the best move's;
- discs lost: the best move's score minus its score (scores count empty squares for the winner).

Graded on these positions: every checkpoint of the two runs, every nightly copy, a random legal move
(exactly, as an expectation) and Lievaart's level 3. Then each final in its own games: its own moves,
and each game's exact result at 20 empties against how the game ended.

Three checks run before any result is written, and stop the script if they fail:
- the replayed games reproduce E9's W-D-L against level 3;
- our own solver (perfect_play.move_values) agrees with Edax on the result of every move in every
  position with 12 or fewer empties;
- the finals keep or lose the draw on E10's line at exactly the positions E10 recorded.

Edax's values are cached in data/cache/edax/endgame_values.json, so re-running doesn't re-solve.

    .venv/bin/python scripts/endgame_grading.py --jobs 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import engine_match  # E9's agents, openings, final checkpoints and level-3 check
from othello_rl import edax, evaluate, finetune, nets, perfect_play, rundir
from othello_rl.engine import State, legal_mask
from othello_rl.lievaart import LievaartPlayer
from othello_rl.players import NetPlayer

MAX_EMPTIES = 20
CHECK_EMPTIES = 12  # our solver checks Edax's results up to here (~0.1 s a position)
LINE_FROM, LINE_TO = 42, 60  # E10 solved the line's moves 43-60: positions 42-59 (60 is the end)
BUCKETS = ((1, 5), (6, 10), (11, 15), (16, 20))
OUT = ROOT / "tables" / "e6-8x8"
CACHE_FILE = edax.CACHE / "endgame_values.json"
RESULT = {1: "win", 0: "draw", -1: "loss"}

Values = list[dict[int, int]]  # per position: square -> exact score for the mover


def wld(score: int) -> int:
    return (score > 0) - (score < 0)


def choices(s: State) -> int:
    return int(legal_mask(s)[: edax.PASS].sum())


def gradable(s: State) -> bool:
    return 1 <= edax.empties(s) <= MAX_EMPTIES and choices(s) >= 2


# --- the games and the positions ------------------------------------------------------------------


def replay(job: tuple[str, str]) -> dict:
    """One final's E9 games against level 3, replayed exactly as E9 played them."""
    agent, run = job
    torch.set_num_threads(1)
    me = engine_match.final_player(Path(run))
    opponent = LievaartPlayer(engine_match.CURVE_LEVEL)
    bank = evaluate.load_states(engine_match.OPENINGS)
    games, agent_black = evaluate.match_games(me, opponent, bank, np.random.default_rng(0))
    return {"agent": agent, "games": games, "agent_black": agent_black}


def check_replays(replays: list[dict], out: Path) -> list[str]:
    """Each replay's W-D-L must be E9's level-3 row (engine_match.check_finals)."""
    rows = []
    for r in replays:
        results = [g.outcome_for(b) for g, b in zip(r["games"], r["agent_black"])]
        wdl = {"wins": results.count(1), "draws": results.count(0), "losses": results.count(-1)}
        rows.append({"agent": r["agent"], "games_trained": 0, "bank": wdl})
    return [line.replace("the 1M point", "the replay") for line in engine_match.check_finals(rows, out)]


def graded_positions(replays: list[dict]) -> list[State]:
    """Every gradable position in the games, once, in order of first appearance."""
    seen: dict[State, None] = {}
    for r in replays:
        for g in r["games"]:
            for ply in g.plies:
                if gradable(ply.state):
                    seen.setdefault(ply.state, None)
    return list(seen)


def solve(positions: Sequence[State], jobs: int, cache_file: Path = CACHE_FILE) -> Values:
    """Every legal move's exact score in each position, from Edax, through the cache."""
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    keys = [edax.to_obf(s) for s in positions]
    missing = [s for s, k in zip(positions, keys) if k not in cache]
    if missing:
        for k, scores in zip((edax.to_obf(s) for s in missing), edax.move_scores(missing, jobs=jobs)):
            cache[k] = {str(a): v for a, v in scores.items()}
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache))
    return [{int(a): v for a, v in cache[k].items()} for k in keys]


# --- the checks -----------------------------------------------------------------------------------


def check_solver(positions: Sequence[State], values: Values, jobs: int) -> dict:
    """Our solver's win/draw/loss for every move must be the sign of Edax's score."""
    idx = [i for i, s in enumerate(positions) if edax.empties(s) <= CHECK_EMPTIES]
    with ProcessPoolExecutor(jobs) as ex:
        ours = list(ex.map(perfect_play.move_values, [positions[i] for i in idx], chunksize=16))
    wrong = [i for i, o in zip(idx, ours) if o != {a: wld(v) for a, v in values[i].items()}]
    if wrong:
        raise AssertionError(
            f"our solver and Edax disagree in {len(wrong)} positions, e.g. {edax.to_obf(positions[wrong[0]])}"
        )
    return {"positions": len(idx), "moves": sum(len(values[i]) for i in idx), "max_empties": CHECK_EMPTIES}


def check_line(jobs: int, out: Path) -> dict[str, int]:
    """The finals on E10's exact positions: the same moves as E10 recorded, keeping or losing the
    draw at the same positions."""
    e10 = json.loads((out / "perfect_play.json").read_text())["runs"]
    states = perfect_play.line_states()[LINE_FROM:LINE_TO]
    values = edax.move_scores(states, jobs=jobs)
    kept = {}
    for agent, run in engine_match.AGENTS.items():
        recorded = e10[str(run.relative_to(engine_match.EXP))]["final"]["positions"][LINE_FROM:LINE_TO]
        moves = engine_match.final_player(run).act(states, np.random.default_rng(0))
        keeps = [wld(v[a]) == 0 for v, a in zip(values, moves)]
        if [perfect_play.square_name(a) for a in moves] != [r["agent"] for r in recorded]:
            raise AssertionError(f"{agent}: not E10's moves on the line")
        if keeps != [r["keeps_draw"] for r in recorded]:
            raise AssertionError(f"{agent}: Edax and E10 disagree on which line moves keep the draw")
        kept[agent] = sum(keeps)
    return kept


# --- grading --------------------------------------------------------------------------------------


def _summary(rows: list[tuple[int, float, float]]) -> dict:
    """rows: (empties, mistake 0/1 or its probability, discs lost or their expectation)."""

    def part(sel: list[tuple[int, float, float]]) -> dict:
        n = len(sel)
        mistakes = sum(r[1] for r in sel)
        return {
            "moves": n,
            "mistakes": round(mistakes, 2),
            "mistake_rate": round(mistakes / n, 4) if n else None,
            "discs_lost": round(sum(r[2] for r in sel) / n, 3) if n else None,
        }

    by = {f"{lo}-{hi}": part([r for r in rows if lo <= r[0] <= hi]) for lo, hi in BUCKETS}
    return part(rows) | {"by_empties": by}


def grade(positions: Sequence[State], values: Values, moves: Sequence[int]) -> dict:
    rows = []
    for s, v, a in zip(positions, values, moves, strict=True):
        best = max(v.values())
        rows.append((edax.empties(s), float(wld(v[a]) < wld(best)), float(best - v[a])))
    return _summary(rows)


def grade_random(positions: Sequence[State], values: Values) -> dict:
    """A uniformly random legal move's expected grade: the average over the legal moves."""
    rows = []
    for s, v in zip(positions, values):
        best, n = max(v.values()), len(v)
        mistakes = sum(wld(x) < wld(best) for x in v.values()) / n
        rows.append((edax.empties(s), mistakes, sum(best - x for x in v.values()) / n))
    return _summary(rows)


def own_games(r: dict, index: dict[State, int], values: Values, jobs: int) -> dict:
    """One final in its own games: its moves with a choice at 20 or fewer empties, graded, and each
    game's exact result for it at the first position with 20 or fewer empties against the end."""
    positions, moves, firsts = [], [], []
    for g, black in zip(r["games"], r["agent_black"]):
        first = None
        for ply in g.plies:
            s = ply.state
            if first is None and edax.empties(s) <= MAX_EMPTIES:
                first = s
            if s.black_to_move == black and s in index:
                positions.append(s)
                moves.append(ply.action)
        firsts.append(first)
    graded = grade(positions, [values[index[s]] for s in positions], moves)
    reached = [i for i, s in enumerate(firsts) if s is not None]
    scores = edax.exact_scores([firsts[i] for i in reached], jobs=jobs)
    table = {a: {b: 0 for b in RESULT.values()} for a in RESULT.values()}
    for i, score in zip(reached, scores):
        black = r["agent_black"][i]
        at_20 = wld(score) if firsts[i].black_to_move == black else -wld(score)
        table[RESULT[at_20]][RESULT[r["games"][i].outcome_for(black)]] += 1
    return {
        "agent": r["agent"],
        "graded": graded,
        "at_20_to_end": table,
        "ended_before_20": len(firsts) - len(reached),
    }


_POSITIONS: list[State] = []


def _init(positions: list[State]) -> None:
    global _POSITIONS
    _POSITIONS = positions
    torch.set_num_threads(1)


def net_moves(job: tuple[str, str]) -> list[int]:
    """A checkpoint's greedy move in every test position (job: checkpoint, folder of its config)."""
    ckpt, config_dir = job
    net = nets.load_net(ckpt, rundir.load_run_config(config_dir))
    return NetPlayer(net, epsilon=0.0).act(_POSITIONS, np.random.default_rng(0))


def lievaart_moves(bounds: tuple[int, int]) -> list[int]:
    lo, hi = bounds
    return LievaartPlayer(engine_match.CURVE_LEVEL).act(_POSITIONS[lo:hi], np.random.default_rng(0))


def nightly_nets(root: Path = engine_match.FT_ROOT) -> list[dict]:
    """Each night's checkpoint of each nightly copy of the site's agents, as in the level-3 curve."""
    runs = {str(run.resolve()): agent for agent, run in engine_match.AGENTS.items()}
    out = []
    for copy in sorted(p for p in root.glob("*-*") if (p / "copy.json").exists()):
        info = json.loads((copy / "copy.json").read_text())
        agent = runs.get(str((ROOT / info["source"]).resolve()))
        if agent is None:
            continue
        base = rundir.load_run_config(ROOT / info["source"]).games
        for night in finetune.night_dirs(copy):
            meta = json.loads((night / "meta.json").read_text())
            out.append(
                {
                    "agent": agent,
                    "copy": info["name"],
                    "arm": info["arm"],
                    "night": meta["night"],
                    "games_trained": base + meta["total_games"],
                    "ckpt": str(night / "ckpt.pt"),
                    "config": str(night),
                }
            )
    return out


# --- output ---------------------------------------------------------------------------------------


def _row(label: str, g: dict) -> str:
    by = " / ".join(f"{g['by_empties'][f'{lo}-{hi}']['mistake_rate']:.3f}" for lo, hi in BUCKETS)
    return f"  {label:<34} {g['moves']:>6} {g['mistake_rate']:>9.3f} {g['discs_lost']:>8.2f}   {by}"


def text(data: dict) -> str:
    p = data["positions"]
    by = ", ".join(f"{k}: {v}" for k, v in p["by_empties"].items())
    head = f"  {'':<34} {'moves':>6} {'mistakes':>9} {'discs':>8}   mistake rate by empties 1-5 / 6-10 / 11-15 / 16-20"
    lines = [
        "E10 addition (Dec 14, fixed before running, exploratory): the endgame of real games, graded exactly.",
        f"Positions: every position with 1-{MAX_EMPTIES} empties and at least two legal moves in E9's games of the",
        f"site's finals vs Lievaart level 3 (400 games), each kept once: {p['count']} ({by}).",
        f"Exact values: Edax {edax.VERSION}, level {edax.EXACT_LEVEL}, one thread. A mistake: a move with a worse",
        "exact result (win/draw/loss) than the best move. discs: mean discs lost per move (best score minus",
        "the move's, empty squares to the winner).",
        "",
        "Checks:",
        *(f"  {c}" for c in data["checks"]["replays"]),
        (
            f"  our solver agrees with Edax on every move ({data['checks']['solver']['moves']}) of the "
            f"{data['checks']['solver']['positions']} positions with <= {CHECK_EMPTIES} empties"
        ),
        "  E10's line, moves 43-60, position by position as E10 recorded: "
        + ", ".join(f"{a.split(' (')[0]} keeps the draw on {k}" for a, k in data["checks"]["line"].items()),
        "",
        "On the fixed positions:",
        head,
        _row("random legal move (expected)", data["references"]["random"]),
        _row(f"Lievaart level {engine_match.CURVE_LEVEL}", data["references"]["lievaart"]),
    ]
    for agent in engine_match.AGENTS:
        final = max((r for r in data["checkpoints"] if r["agent"] == agent), key=lambda r: r["games_trained"])
        lines.append(_row(f"{agent.split(' (')[0]} final", final["graded"]))
    for agent in engine_match.AGENTS:
        lines += ["", f"{agent}, over training", head]
        for r in sorted(
            (r for r in data["checkpoints"] if r["agent"] == agent), key=lambda r: r["games_trained"]
        ):
            lines.append(_row(f"{r['games_trained']:>9,} games", r["graded"]))
        for arm in ("visitor", "control"):
            ns = sorted(
                (r for r in data["nightly"] if r["agent"] == agent and r["arm"] == arm),
                key=lambda r: r["night"],
            )
            if ns:
                rates = " ".join(f"{r['graded']['mistake_rate']:.3f}" for r in ns)
                lines.append(
                    f"  nightly {arm} mistake rate (nights {ns[0]['night']}-{ns[-1]['night']}): {rates}"
                )
    lines += ["", "The finals in their own games (their moves with a choice at <= 20 empties):", head]
    for r in data["own_games"]:
        lines.append(_row(r["agent"].split(" (")[0], r["graded"]))
    for r in data["own_games"]:
        t = r["at_20_to_end"]
        lines += [
            "",
            f"{r['agent']}: exact result at 20 empties (rows) -> how the game ended (columns), for the agent",
            f"  {'':<8} {'win':>5} {'draw':>5} {'loss':>5}",
            *(
                f"  {a:<8} {t[a]['win']:>5} {t[a]['draw']:>5} {t[a]['loss']:>5}"
                for a in ("win", "draw", "loss")
            ),
            f"  games over before 20 empties: {r['ended_before_20']}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    if not edax.binary_path().exists():
        raise SystemExit(f"{edax.binary_path()} isn't built: run `make edax` first")
    t0 = time.time()

    def say(msg: str) -> None:
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    with ProcessPoolExecutor(2) as ex:
        replays = list(ex.map(replay, [(a, str(r)) for a, r in engine_match.AGENTS.items()]))
    checks: dict = {"replays": check_replays(replays, args.out)}
    say("\n".join(checks["replays"]))
    positions = graded_positions(replays)
    say(f"{len(positions)} positions")
    values = solve(positions, args.jobs)
    say("solved")
    checks["solver"] = check_solver(positions, values, args.jobs)
    checks["line"] = check_line(args.jobs, args.out)
    say(f"checks passed: {checks['solver']}, line {checks['line']}")

    ckpts = [
        (a, g, str(c), str(run))
        for a, run in engine_match.AGENTS.items()
        for g, c in rundir.list_checkpoints(run)
    ]
    nightly = nightly_nets()
    step = -(-len(positions) // (args.jobs * 4))
    bounds = [(lo, min(lo + step, len(positions))) for lo in range(0, len(positions), step)]
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(positions,)) as ex:
        ckpt_moves = list(ex.map(net_moves, [(c, run) for _, _, c, run in ckpts]))
        night_moves = list(ex.map(net_moves, [(n["ckpt"], n["config"]) for n in nightly]))
        lievaart = [a for part in ex.map(lievaart_moves, bounds) for a in part]
    say("moves chosen")

    index = {s: i for i, s in enumerate(positions)}
    by_empties = {f"{lo}-{hi}": sum(lo <= edax.empties(s) <= hi for s in positions) for lo, hi in BUCKETS}
    data = {
        "max_empties": MAX_EMPTIES,
        "edax_version": edax.VERSION,
        "positions": {"count": len(positions), "by_empties": by_empties},
        "checks": checks,
        "references": {
            "random": grade_random(positions, values),
            "lievaart": grade(positions, values, lievaart) | {"level": engine_match.CURVE_LEVEL},
        },
        "checkpoints": [
            {"agent": a, "games_trained": g, "graded": grade(positions, values, m)}
            for (a, g, _, _), m in zip(ckpts, ckpt_moves)
        ],
        "nightly": [
            {k: n[k] for k in ("agent", "copy", "arm", "night", "games_trained")}
            | {"graded": grade(positions, values, m)}
            for n, m in zip(nightly, night_moves)
        ],
        "own_games": [own_games(r, index, values, args.jobs) for r in replays],
    }
    (args.out / "endgame_grading.json").write_text(json.dumps(data, indent=1) + "\n")
    (args.out / "endgame_grading.txt").write_text(text(data))
    say(f"wrote {args.out / 'endgame_grading.txt'}")


if __name__ == "__main__":
    main()
