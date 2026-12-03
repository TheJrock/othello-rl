"""Write collector/play_openings_8x8.json, the play API's opening bank (collector/play.py, spec §5.6).

    python scripts/make_play_openings.py        # make play-openings

Every position reachable in exactly 6 plies from the start, merged under the board's 8 symmetries (a
position and its mirror image make the same game, and training augments with all 8 anyway), minus
any position symmetric to one of the evaluation openings: finetune.gate_bank(8), the gate's 200,
whose first 100 are data/openings_8x8.json (every experiment's bank and E9's). Training on games
from the evaluation openings would leak into the gate and the evaluations. Each kept position is
stored as the move sequence that first reaches it, in a seeded random order, so the schedule
(collector/play.py: day_slots) walks through varied openings. Deterministic: rerunning writes the
same file.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from othello_rl import engine, finetune

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "collector" / "play_openings_8x8.json"
N = 8
PLIES = 6
SEED = 20261202


def symmetry_key(s: engine.State) -> str:
    """The same string for a position and all its images under the board's 8 symmetries."""
    return min(engine.to_string(engine.transform_state(s, k)) for k in range(8)) + (
        "b" if s.black_to_move else "w"
    )


def square_name(a: int, n: int = N) -> str:
    return f"{'abcdefgh'[a % n]}{a // n + 1}"


def openings(n: int = N, plies: int = PLIES, seed: int = SEED) -> list[list[str]]:
    sequences: list[tuple[list[int], engine.State]] = []

    def walk(s: engine.State, path: list[int]) -> None:
        if len(path) == plies:
            sequences.append((path, s))
            return
        for a in np.flatnonzero(engine.legal_mask(s)):
            walk(engine.step(s, int(a))[0], [*path, int(a)])

    walk(engine.initial(n), [])
    excluded = {symmetry_key(s) for s in finetune.gate_bank(n)}
    first: dict[str, list[int]] = {}
    for path, s in sequences:  # walk order is fixed, so "first" is too
        if engine.is_terminal(s):
            continue
        key = symmetry_key(s)
        if key not in excluded and key not in first:
            first[key] = path
    kept = [first[k] for k in sorted(first)]
    rng = random.Random(seed)
    rng.shuffle(kept)
    # The first sequence found always opens d3. Turn each by a random symmetry that leaves the start
    # unchanged (it stays a legal game reaching an equivalent position), so all four openings appear.
    start = engine.initial(n)
    keeps_start = [k for k in range(8) if engine.transform_state(start, k) == start]
    turned = []
    for path in kept:
        k = rng.choice(keeps_start)
        turned.append([square_name(engine.transform_action(a, n, k), n) for a in path])
    return turned


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    bank = openings()
    doc = {
        "n": N,
        "plies": PLIES,
        "seed": SEED,
        "note": "scripts/make_play_openings.py: distinct up to symmetry, none symmetric to finetune.gate_bank(8)",
        "openings": bank,
    }
    head = json.dumps({k: v for k, v in doc.items() if k != "openings"}, indent=2)[:-2]
    rows = ",\n".join("    " + json.dumps(o) for o in bank)
    args.out.write_text(f'{head},\n  "openings": [\n{rows}\n  ]\n}}\n')
    print(f"{args.out}: {len(bank)} openings")


if __name__ == "__main__":
    main()
