"""Edax as a player (spec §4.8, E11): Richard Delorme's Othello engine, driven as a separate program.

Edax is GPL-3.0, so none of it is in this repository. scripts/edax.py downloads a pinned release into
data/cache/edax/ (gitignored), checks its SHA-256, builds it there and checks it on known positions.
This file only talks to the built program.

How a move is chosen
    `EdaxPlayer.act` writes the positions it is asked about to a problem file, one per line in
    Edax's OBF format, and runs `edax -solve <file> -l <level> -n 1`. For each position Edax clears
    its hash tables, sets the search for the level, searches, and prints a row ending in its
    principal variation, whose first move is the one it plays. So:
    - every position is searched on its own: the other positions in the batch don't change its move;
    - one thread and a fixed level make it deterministic;
    - the opening book is never used (the solve mode doesn't read it).
    A batch costs one program start (~0.1 s, mostly loading the evaluation weights).

What a level means (Edax's LEVEL table, src/search.c)
    At level L ≤ 10, Edax searches L plies deep with its evaluation, and once 2L or fewer squares are
    empty it searches to the end of the game exactly. Level 1: 1 ply, exact in the last 2 empties;
    level 10: 10 plies, exact from 20 empties. Higher levels add selective endgame searches.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .engine import State, legal_mask

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "edax"
VERSION = "4.7"
BIN = CACHE / f"edax-reversi-{VERSION}" / "bin"
EXE = "mEdax-armv8.5-a"  # scripts/edax.py builds it for Apple silicon (ARCH=armv8.5-a, OS=osx)
TIMEOUT = 600  # seconds per batch
PASS = 64  # our pass action (engine.py)
SQUARE = re.compile(r"^[a-hA-H][1-8]$")
ROW = re.compile(r"^\s*(\d+)\|")


def binary_path(bin_dir: Path = BIN) -> Path:
    return bin_dir / EXE


def to_obf(s: State) -> str:
    """Edax's position format: 64 squares a1, b1, ..., h8 as X (Black), O (White) or -, then the
    side to move. Our states store the side to move's discs as `me`, so White to move swaps them."""
    if s.n != 8:
        raise ValueError("Edax plays 8×8 only")
    black, white = (s.me, s.opp) if s.black_to_move else (s.opp, s.me)
    cells = "".join("X" if black >> i & 1 else "O" if white >> i & 1 else "-" for i in range(64))
    return f"{cells} {'X' if s.black_to_move else 'O'};"


def from_obf(line: str) -> State:
    """Inverse of to_obf, for a line of an .obf problem file (anything after the side is ignored)."""
    cells, side = line.split()[:2]
    if len(cells) != 64 or side.rstrip(";") not in ("X", "O"):
        raise ValueError(f"not an OBF position: {line!r}")
    black = sum(1 << i for i, c in enumerate(cells) if c == "X")
    white = sum(1 << i for i, c in enumerate(cells) if c == "O")
    black_to_move = side.rstrip(";") == "X"
    me, opp = (black, white) if black_to_move else (white, black)
    return State(me=me, opp=opp, n=8, black_to_move=black_to_move)


def square_index(name: str) -> int:
    """'g8' or 'G8' → our action index (a1 = 0, h1 = 7, a2 = 8, ...)."""
    return "abcdefgh".index(name[0].lower()) + 8 * (int(name[1]) - 1)


def parse_moves(output: str, count: int) -> list[int]:
    """The first move of each row's principal variation, in problem order. A row is
    `  n| depth score time nodes [N/s] pv...`; the move is the first square after the time."""
    moves: dict[int, int] = {}
    for line in output.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        tokens = line[m.end() :].split()
        after_time = next(i for i, t in enumerate(tokens) if ":" in t) + 1
        move = next((t for t in tokens[after_time:] if SQUARE.match(t)), None)
        if move is None:
            raise RuntimeError(f"no move in Edax's row: {line!r}")
        moves[int(m.group(1))] = square_index(move)
    if sorted(moves) != list(range(1, count + 1)):
        raise RuntimeError(f"Edax answered {len(moves)} of {count} positions:\n{output[-2000:]}")
    return [moves[i] for i in range(1, count + 1)]


def best_moves(states: Sequence[State], level: int, bin_dir: Path = BIN) -> list[int]:
    """Edax's move in each position (each must have a legal move) at `level`, one thread."""
    exe = binary_path(bin_dir)
    if not exe.exists():
        raise FileNotFoundError(f"{exe} isn't built: run `make edax` first")
    with tempfile.NamedTemporaryFile("w", suffix=".obf", delete=False) as f:
        f.write("".join(to_obf(s) + "\n" for s in states))
        problems = f.name
    try:
        out = subprocess.run(
            [str(exe), "-l", str(level), "-n", "1", "-solve", problems],
            cwd=bin_dir,  # it reads data/eval.dat from here
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=True,
        ).stdout
    finally:
        Path(problems).unlink()
    moves = parse_moves(out, len(states))
    for s, a in zip(states, moves):
        if not legal_mask(s)[a]:
            raise RuntimeError(f"Edax played an illegal move {a} in {to_obf(s)}")
    return moves


class EdaxPlayer:
    """Edax at a fixed level as a Player: deterministic, so `rng` is unused."""

    def __init__(self, level: int, bin_dir: Path = BIN):
        if not 1 <= level <= 60:
            raise ValueError(f"Edax's levels are 1-60, got {level}")
        self.level = level
        self.bin_dir = bin_dir
        self.name = f"edax-{level}"

    def act(self, states: Sequence[State], rng: np.random.Generator) -> list[int]:
        """Edax's move where there is one, and a pass where there isn't (Edax isn't asked)."""
        out = [PASS] * len(states)
        to_ask = [i for i, s in enumerate(states) if legal_mask(s)[:PASS].any()]
        if to_ask:
            for i, a in zip(to_ask, best_moves([states[i] for i in to_ask], self.level, self.bin_dir)):
                out[i] = a
        return out
