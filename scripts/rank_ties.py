"""How far apart must two moves' Q-values be before a net's order of them is stable? (spec §5.3)

    python scripts/rank_ties.py runs/e6-8x8/env-naive/seed0 runs/e6-8x8/negamax-pool/seed1

TEMPORARY: it checks the demo's tie threshold (RANK_TIE in web/src/agent.ts) on the two runs the
demo will show. Delete it once they're exported after E8.

For each run, take its last four checkpoints (the final net and the three before it) and play
greedy games, with each move random at RANDOM_MOVE probability for variety, the final net choosing
the rest. In every position with two or more legal moves, find the final net's top two moves and
how often the three earlier checkpoints order them the same way. The table bins that agreement by
the final net's gap between the two. CPU only, so it can run beside training.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from othello_rl import engine, nets, rundir

RANDOM_MOVE = 0.25
LAST_CHECKPOINTS = 4
BINS = (0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 2)


def collect(run: Path, games: int, seed: int) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """(legal actions, [Q of each checkpoint, oldest first]) for every position with ≥ 2 moves."""
    cfg = rundir.load_run_config(run)
    last = [r["games"] for r in rundir.read_log(run)][-LAST_CHECKPOINTS:]
    qnets = [nets.load_net(rundir.checkpoint_path(run, g), cfg) for g in last]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(games):
        s, done = engine.initial(cfg.board), False
        while not done:
            legal = np.flatnonzero(engine.legal_mask(s))
            with torch.no_grad():
                x = torch.from_numpy(engine.to_planes(s)[None]).float()
                qs = [net(x)[0].numpy() for net in qnets]
            if len(legal) >= 2:
                out.append((legal, qs))
            if len(legal) == 1 or rng.random() < RANDOM_MOVE:
                a = int(rng.choice(legal))
            else:
                a = int(legal[np.argmax(qs[-1][legal])])
            s, _, done = engine.step(s, a)
    return out


def report(run: Path, positions: list[tuple[np.ndarray, list[np.ndarray]]]) -> str:
    gaps, agree = [], []
    for legal, qs in positions:
        final = qs[-1][legal]
        first, second = np.argsort(-final)[:2]
        a1, a2 = legal[first], legal[second]
        gaps.append(final[first] - final[second])
        agree.append(np.mean([q[a1] > q[a2] for q in qs[:-1]]))
    gaps, agree = np.array(gaps), np.array(agree)
    lines = [
        f"{run}: {len(positions)} positions",
        (
            f"gap between the final net's top two moves: median {np.median(gaps):.3f}, "
            f"quartiles {np.quantile(gaps, 0.25):.3f}-{np.quantile(gaps, 0.75):.3f}"
        ),
        "gap bin          positions  earlier checkpoints agree on the order",
    ]
    for lo, hi in itertools.pairwise(BINS):
        inside = (gaps >= lo) & (gaps < hi)
        if inside.any():
            lines.append(f"[{lo:.3f}, {hi:.3f})  {inside.sum():>9}  {agree[inside].mean():.2f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for run in args.runs:
        print(report(run, collect(run, args.games, args.seed)), end="\n\n")


if __name__ == "__main__":
    main()
