"""E9's main result (spec §4.8, E9 plan, fixed Nov 30 before anything was run): the demo's two finals
against Lievaart's 1987 engine (src/othello_rl/lievaart.py) at levels 1, 2 and 3 (hewgill.com's
Easy, Medium and Hard: 2, 3 and 4 plies, no endgame deepening).

    python scripts/engine_match.py          # make engine-match
    → tables/e6-8x8/engine_match.{txt,json}

Each agent and level: the 100-opening 8×8 bank (data/openings_8x8.json), each opening played with
each colour (200 games, evaluate.play_match), reported as a score with a Wilson 95% interval; and
the two games from the standard start, one per colour, both fully deterministic, with their disc
counts. The agents play greedily (epsilon 0), as on the site. CPU only, one process per agent and
level. The plan's other parts (the exploratory 8-run comparison at level 3, the original C program
from the start, and the "if time" levels 4-5) aren't here yet.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from othello_rl import engine, evaluate, nets, rundir
from othello_rl.lievaart import HEWGILL_LEVELS, LievaartPlayer
from othello_rl.players import NetPlayer
from othello_rl.selfplay import play_games

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {  # the demo's two finals (spec §5.1 item 4)
    "August (A: env-pool/seed0)": ROOT / "runs" / "e6-8x8" / "env-pool" / "seed0",
    "Nash (N: negamax-naive/seed1)": ROOT / "runs" / "e6-8x8" / "negamax-naive" / "seed1",
}
LEVELS = (1, 2, 3)
OPENINGS = ROOT / "data" / "openings_8x8.json"
OUT = ROOT / "tables" / "e6-8x8"
NAMES = {level: name for name, level in HEWGILL_LEVELS.items()}


def final_player(run: Path) -> NetPlayer:
    cfg = rundir.load_run_config(run)
    games, ckpt = rundir.list_checkpoints(run)[-1]
    if games != cfg.games:
        raise ValueError(f"{run}: the last checkpoint is at {games} games, not the run's {cfg.games}")
    return NetPlayer(nets.load_net(ckpt, cfg), epsilon=0.0)


def one(job: tuple[str, str, int]) -> dict:
    agent, run, level = job
    torch.set_num_threads(1)
    t0 = time.time()
    me, lv = final_player(Path(run)), LievaartPlayer(level)
    rng = np.random.default_rng(0)
    bank = evaluate.play_match(me, lv, evaluate.load_states(OPENINGS), rng)
    start = engine.initial(8)
    start_games = {}
    for agent_black in (True, False):  # one per colour, from the standard start
        (t,) = play_games([me if agent_black else lv], [lv if agent_black else me], [start], rng)
        mine, theirs = t.final.me.bit_count(), t.final.opp.bit_count()
        black, white = (mine, theirs) if t.final.black_to_move else (theirs, mine)
        you, it = (black, white) if agent_black else (white, black)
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


def table(rows: list[dict]) -> str:
    lines = [
        "E9 main result: the demo's finals vs Lievaart (1987), 200 bank games each (100 openings x both colours),",
        "score with Wilson 95% interval; plus the two games from the standard start (agent's discs first).",
        "",
        f"{'agent':<31} {'level':<11} {'score':>6} {'95% CI':>14} {'W-D-L':>10}   from the start",
    ]
    for r in rows:
        b = r["bank"]
        start = ", ".join(f"{v['result']} {v['score']} {k.replace('_', ' ')}" for k, v in r["start"].items())
        level = f"{r['level']} ({r['hewgill']})"
        lo, hi = b["ci95"]
        ci = f"[{lo:.3f}, {hi:.3f}]"
        wdl = f"{b['wins']}-{b['draws']}-{b['losses']}"
        lines.append(f"{r['agent']:<31} {level:<11} {b['score']:>6.3f} {ci:>14} {wdl:>10}   {start}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    jobs = [(agent, str(run), level) for agent, run in AGENTS.items() for level in LEVELS]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "engine_match.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.out / "engine_match.txt").write_text(table(rows))
    print(table(rows))


if __name__ == "__main__":
    main()
