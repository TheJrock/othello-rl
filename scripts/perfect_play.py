"""E10 (spec §4.8): the 8×8 agents against perfect play, using Takizawa's weak solution of Othello.

    python scripts/perfect_play.py          # make perfect-play
    → tables/e6-8x8/perfect_play.{txt,json}; figures F11 and F12 come from analyze.py (make figures)

Perfect play from the start is a draw, and the paper's optimal game (perfect_play.TAKIZAWA_LINE)
ends 32-32, so every position on it is a draw for the side to move. Three parts, all deterministic:

1. The line, every checkpoint of every 8×8 run. At each of the line's 60 positions the net, as the
   side to move, gives its greedy move and Q-values. Each position is judged on its own: the line is
   played up to it, and the agent doesn't play a game. Reported: how many of its moves are the
   line's (a mirror image of it counts, which only matters at move 1), how often the line's move is
   in its top 3, and its value estimate (max Q; the truth is 0). For the last EXACT_EMPTIES
   positions every legal move is solved exactly, so a move that isn't the line's is graded too:
   still a draw, or a loss. Random-move baselines come from the same counts.
2. The site's training stages of August and Nash (web/public/data/manifest.json), read from part 1.
3. Playouts against perfect play, the final of every run. From the line's position with k empties
   (k in PLAYOUT_EMPTIES, each a known draw), the agent plays one side and perfect_play.PerfectPlayer
   the other, once with each side. Reported: does the agent hold the draw, the empties at its first
   losing move, and the final discs. The perfect player plays for the result, not the margin.

Agents are greedy (epsilon 0), as on the site. CPU only; the playouts run in parallel (--jobs).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from othello_rl import nets, rundir
from othello_rl.perfect_play import (
    TAKIZAWA_LINE,
    equivalent_moves,
    line_moves,
    line_states,
    move_values,
    playout,
    square_name,
)
from othello_rl.players import NetPlayer, legal_masks

ROOT = Path(__file__).resolve().parents[1]
EXP = "e6-8x8"
OUT = ROOT / "tables" / EXP
MANIFEST = ROOT / "web" / "public" / "data" / "manifest.json"
EXACT_EMPTIES = 18  # the line's last 18 positions are solved exactly (~30 s in all)
PLAYOUT_EMPTIES = tuple(range(12, 19))
PHASES = (("moves 1-20", range(20)), ("21-40", range(20, 40)), ("41-60", range(40, 60)))
SOURCE = 'Takizawa, "Othello is Solved", arXiv 2310.19387v3 (2024), Fig. 1'


def runs() -> list[Path]:
    return [r for r in rundir.find_runs(ROOT / "runs", EXP) if rundir.list_checkpoints(r)]


def run_label(run: Path) -> str:
    return f"{run.parent.name}/{run.name}"  # e.g. env-pool/seed0


def load_player(run: Path, ckpt: Path) -> NetPlayer:
    return NetPlayer(nets.load_net(ckpt, rundir.load_run_config(run)), epsilon=0.0)


def line_setup(exact: dict[int, dict[int, int]] | None = None) -> dict:
    """The line's positions, its moves' mirror images, and exact values for its last positions
    (solved here unless given: ~30 s)."""
    states, moves = line_states()[:60], line_moves()
    equiv = [equivalent_moves(s, a) for s, a in zip(states, moves)]
    if exact is None:
        exact = {}
        for i, s in enumerate(states):
            if 60 - i <= EXACT_EMPTIES:
                exact[i] = move_values(s)
                if exact[i][moves[i]] != 0 or max(exact[i].values()) != 0:
                    raise AssertionError(f"move {i + 1}: the solver disagrees that the line keeps the draw")
    return {"states": states, "moves": moves, "equiv": equiv, "exact": exact, "masks": legal_masks(states)}


def grade(q: np.ndarray, line: dict) -> dict:
    """One net's Q-values on the line's 60 positions -> its moves, matches, ranks and value estimates."""
    q = np.where(line["masks"], q, -np.inf)
    best = q.argmax(axis=1)
    rows = []
    for i in range(60):
        a, la = int(best[i]), line["moves"][i]
        row = {
            "move": i + 1,
            "line": square_name(la),
            "agent": square_name(a),
            "match": a in line["equiv"][i],
            "rank": int((q[i] > q[i, la]).sum()) + 1,
            "max_q": round(float(q[i, a]), 4),
            "q_line": round(float(q[i, la]), 4),
        }
        if i in line["exact"]:
            row["keeps_draw"] = line["exact"][i][a] == 0
        rows.append(row)
    return summarize(rows) | {"positions": rows}


def summarize(rows: list[dict]) -> dict:
    exact = [r for r in rows if "keeps_draw" in r]
    first = next((r for r in rows if not r["match"]), None)
    return {
        "matches": sum(r["match"] for r in rows),
        "matches_by_phase": [sum(rows[i]["match"] for i in idx) for _, idx in PHASES],
        "top3": sum(r["rank"] <= 3 for r in rows),
        "keeps_draw": sum(r["keeps_draw"] for r in exact),
        "first_departure": first and {"move": first["move"], "line": first["line"], "agent": first["agent"]},
        "first_losing_move": next(
            (
                {"move": r["move"], "empties": 61 - r["move"], "line": r["line"], "agent": r["agent"]}
                for r in exact
                if not r["keeps_draw"]
            ),
            None,
        ),
        "mean_max_q": round(float(np.mean([r["max_q"] for r in rows])), 4),
        "mean_max_q_by_phase": [
            round(float(np.mean([rows[i]["max_q"] for i in idx])), 4) for _, idx in PHASES
        ],
    }


def baselines(line: dict) -> dict:
    """What a uniformly random legal move would score on the same counts, in expectation."""
    legal = line["masks"][:, :64].sum(axis=1)
    p = np.array([len(e) for e in line["equiv"]]) / legal
    keep = [
        sum(v == 0 for v in line["exact"][i].values()) / len(line["exact"][i]) for i in sorted(line["exact"])
    ]
    return {
        "matches": round(float(p.sum()), 2),
        "matches_by_phase": [round(float(p[list(idx)].sum()), 2) for _, idx in PHASES],
        "top3": round(float(np.minimum(3 / legal, 1).sum()), 2),
        "keeps_draw": round(float(sum(keep)), 2),
        "drawing_moves": {
            str(i + 1): sum(v == 0 for v in line["exact"][i].values()) for i in sorted(line["exact"])
        },
        "legal_moves": {str(i + 1): int(legal[i]) for i in sorted(line["exact"])},
    }


def line_job(job: tuple[str, dict[int, dict[int, int]]]) -> dict:
    """Every checkpoint of one run along the line (the curve), with the final's positions."""
    run, exact = job
    torch.set_num_threads(1)
    line = line_setup(exact)
    run_dir = Path(run)
    curve, final = [], None
    for games, ckpt in rundir.list_checkpoints(run_dir):
        g = grade(load_player(run_dir, ckpt).q_values(line["states"]), line)
        curve.append({"games": games} | {k: v for k, v in g.items() if k != "positions"})
        final = g
    return {"run": run_label(run_dir), "curve": curve, "final": final}


def playout_job(job: tuple[str, int]) -> list[dict]:
    """One run's final against perfect play from the line's position with k empties, both sides."""
    run, k = job
    torch.set_num_threads(1)
    run_dir = Path(run)
    games, ckpt = rundir.list_checkpoints(run_dir)[-1]
    agent = load_player(run_dir, ckpt)
    start = line_states()[60 - k]
    tt: dict = {}  # the solver's table, shared by the two games
    out = []
    for agent_first in (True, False):
        t0 = time.time()
        p = playout(agent, start, agent_first, np.random.default_rng(0), tt)
        out.append(
            {"run": run_label(run_dir), "games": games} | asdict(p) | {"seconds": round(time.time() - t0, 1)}
        )
    return out


def site_stages(results: dict) -> list[dict]:
    """The site's stages of each agent, read from the run's curve at the stage's checkpoint."""
    manifest = json.loads(MANIFEST.read_text())
    out = []
    for agent in manifest["agents"]:
        run = Path(agent["run"]).parent.name + "/" + Path(agent["run"]).name
        curve = {row["games"]: row for row in results[run]["curve"]}
        for snap in agent["snapshots"]:
            out.append(
                {"agent": agent["label"], "run": run, "stage": snap["id"], "games": snap["games"]}
                | {
                    k: curve[snap["games"]][k]
                    for k in ("matches", "matches_by_phase", "top3", "keeps_draw", "mean_max_q")
                }
            )
    return out


def text(data: dict) -> str:
    b = data["random_baseline"]
    agreement = (
        "Agreement with the line (of 60; a mirror image of the line's move counts), its top 3, and the exact endgame "
        f"(moves {61 - EXACT_EMPTIES}-60: does the agent's move keep the draw, of {EXACT_EMPTIES})"
    )
    lines = [
        f"E10: the agents against perfect play. Source: {SOURCE}.",
        "Every position on the line is a draw (true value 0). Agents are greedy; each position is judged on its own.",
        "",
        agreement,
        "",
    ]
    head = f"{'':28s} {'matches':>7s} {'1-20':>5s} {'21-40':>5s} {'41-60':>5s} {'top 3':>6s} {'keeps draw':>10s}   first departure, first losing move"
    lines += [
        head,
        f"{'random legal move':28s} {b['matches']:7.1f} "
        + " ".join(f"{x:5.1f}" for x in b["matches_by_phase"])
        + f" {b['top3']:6.1f} {b['keeps_draw']:10.1f}",
    ]

    def row(label, r, extra=""):
        return (
            f"{label:28s} {r['matches']:7d} "
            + " ".join(f"{x:5d}" for x in r["matches_by_phase"])
            + f" {r['top3']:6d} {r['keeps_draw']:10d}"
            + extra
        )

    lines += ["", "The site's stages:"]
    for s in data["site_stages"]:
        lines.append(row(f"{s['agent']} {s['stage']} ({s['games']:,})", s))
    lines += ["", "Every run's final (1M games):"]
    for run, r in data["runs"].items():
        f = r["final"]
        dep, loss = f["first_departure"], f["first_losing_move"]
        extra = f"   move {dep['move']} ({dep['agent']} for {dep['line']})" if dep else "   none"
        extra += (
            f", move {loss['move']} ({loss['agent']} for {loss['line']}, {loss['empties']} empties)"
            if loss
            else ", none"
        )
        lines.append(row(run, f, extra))
    lines += [
        "",
        "Value estimate along the line, finals: mean max Q for the side to move (the truth is 0, a draw)",
        "",
    ]
    lines.append(f"{'':28s} {'all':>6s} {'1-20':>6s} {'21-40':>6s} {'41-60':>6s}")
    for run, r in data["runs"].items():
        f = r["final"]
        lines.append(
            f"{run:28s} {f['mean_max_q']:+6.2f} " + " ".join(f"{x:+6.2f}" for x in f["mean_max_q_by_phase"])
        )
    playouts = (
        "Playouts against perfect play from the line (a draw at every start): the final plays one side, the exact "
        "solver the other. D = held the draw, L = lost (agent's discs-perfect's). Column = empties at the start."
    )
    lines += ["", playouts, ""]
    ks = data["playout_empties"]
    lines.append(f"{'':28s} {'side':6s} " + " ".join(f"{k:>7d}" for k in ks) + "   held")
    for run in data["runs"]:
        ps = [p for p in data["playouts"] if p["run"] == run]
        for first in (True, False):
            cells = []
            for k in ks:
                p = next(p for p in ps if p["empties"] == k and p["agent_first"] == first)
                cells.append(
                    "D"
                    if p["result"] == 0
                    else ("W" if p["result"] > 0 else f"L{p['agent_discs']}-{p['perfect_discs']}")
                )
            held = sum(p["result"] >= 0 for p in ps if p["agent_first"] == first)
            lines.append(
                f"{run if first else '':28s} {'moves' if first else 'second':6s} "
                + " ".join(f"{c:>7s}" for c in cells)
                + f"   {held}/{len(ks)}"
            )
    lines += [
        "",
        "(side: 'moves' = the agent is the side to move at the start; 'second' = the perfect player moves first.)",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    t0 = time.time()
    found = runs()
    print(
        f"{len(found)} runs; solving the line's last {EXACT_EMPTIES} positions and grading every checkpoint...",
        flush=True,
    )
    line = line_setup()
    with ProcessPoolExecutor(args.jobs) as pool:
        line_results = list(pool.map(line_job, [(str(r), line["exact"]) for r in found]))
        print(
            f"  line done ({time.time() - t0:.0f}s); playouts from {PLAYOUT_EMPTIES[0]}-{PLAYOUT_EMPTIES[-1]} empties...",
            flush=True,
        )
        jobs = sorted(
            ((str(r), k) for r in found for k in PLAYOUT_EMPTIES), key=lambda j: -j[1]
        )  # slowest first
        playouts = [p for batch in pool.map(playout_job, jobs) for p in batch]
    results = {r["run"]: r for r in line_results}
    data = {
        "source": SOURCE,
        "line": TAKIZAWA_LINE,
        "exact_empties": EXACT_EMPTIES,
        "playout_empties": list(PLAYOUT_EMPTIES),
        "random_baseline": baselines(line),
        "runs": {k: {"curve": v["curve"], "final": v["final"]} for k, v in sorted(results.items())},
        "site_stages": site_stages(results),
        "playouts": sorted(playouts, key=lambda p: (p["run"], p["empties"], not p["agent_first"])),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "perfect_play.json").write_text(json.dumps(data, indent=1) + "\n")
    (args.out / "perfect_play.txt").write_text(text(data))
    print(text(data))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}/perfect_play.{{txt,json}}")


if __name__ == "__main__":
    main()
