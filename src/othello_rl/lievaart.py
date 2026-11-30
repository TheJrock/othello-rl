"""Roemer B. Lievaart's Othello engine (IOCCC 1987), ported to Python as a player (spec §4.8, E9).

Attribution and license
    This file is an adaptation of `lievaart2.c`, Roemer B. Lievaart's Grand Prize entry to the 1987
    International Obfuscated C Code Contest (IOCCC):
        https://www.ioccc.org/1987/lievaart/index.html
        https://github.com/ioccc-src/winner/blob/master/1987/lievaart/lievaart2.c
    The original is Copyright © 1987-2024 by Landon Curt Noll and is shared under the Creative
    Commons Attribution-ShareAlike 4.0 International license (CC BY-SA 4.0). As an adaptation, this
    file is licensed under CC BY-SA 4.0 as well: https://creativecommons.org/licenses/by-sa/4.0/
    That license covers this file only, not the rest of the repository.

    Changes from the original:
    - Translated from C to Python, keeping only the search and its evaluation. There is no board
      printing, input loop or game loop, and it plays either colour from any position.
    - Moves come from this project's bitboard engine (engine.py) instead of the program's 10×10
      board. The legal moves, the order they are tried in, and the positions they lead to are the
      same.
    - No endgame deepening. The C program adds 2 to its level on each of its moves once fewer than
      15 squares are empty, until the level reaches 10. This port searches at the level it is
      given, as hewgill.com/othello's JavaScript port of the same program does. The level is a
      parameter of `search`, so a caller can still reproduce the deepening.

How it plays (all from the C source)
    - Alpha-beta negamax, level + 1 plies deep (a pass counts as a ply). The C program takes levels
      0-10. hewgill.com's Easy, Medium and Hard are levels 1, 2 and 3.
    - Moves are tried in square order a1, b1, ..., h8 (the program's squares 11, 12, ..., 88), and
      the first of equally good moves is kept. There is no randomness, so it always plays the same
      move in the same position.
    - A leaf scores, for the side to move there, +300 per own corner and −300 per opposing corner.
      For each empty corner, its X-square scores −50 if it is the side to move's disc and +50 if it
      is the opponent's. The two levels above the leaves add 8 × their number of legal moves.
    - A finished game (two passes in a row) scores 8000 + the disc difference when the side to move
      is ahead, and the disc difference − 8000 otherwise, so a draw counts as a loss.
    - A node stops searching as soon as one of its moves scores 8003 or more.

`_search` follows the C function S(d, v, f, _, a, b) statement by statement, including its quirks:
the two levels above the leaves search with a full window and return a beta cutoff's value without
the mobility bonus, and a pass is searched without widening the window.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .engine import State, flips, is_terminal, legal_moves

N = 8  # the program only plays 8×8
PASS = N * N  # our pass action; the C program prints 0 for its own pass and reads 99 for yours
LEVELS = range(11)  # the levels the C program accepts
HEWGILL_LEVELS = {"easy": 1, "medium": 2, "hard": 3}  # hewgill.com/othello's difficulty menu

CORNERS = (0, 7, 56, 63)  # a1 h1 a8 h8: the program's squares 11, 18, 81, 88
X_SQUARES = (9, 14, 49, 54)  # b2 g2 b7 g7: 22, 27, 72, 77. X_SQUARES[i] is diagonal to CORNERS[i]
CORNER_VALUE = 300
X_SQUARE_VALUE = 50
MOBILITY_VALUE = 8  # the C source's c << 3
WIN = 8000  # a finished game's base value
SURE_WIN = WIN + 3  # a move scoring this much ends the search at its node
WINDOW = 9000  # the program's infinity: the root searches the window (−9000, 9000)


def c_square(a: int) -> int:
    """Our square a = 8r + c (r = row from the top, c = column) as the C program numbers it:
    10(r + 1) + (c + 1). Both programs try squares in this same order."""
    if not 0 <= a < N * N:
        raise ValueError(f"square must be in 0..63, got {a}")
    r, c = divmod(a, N)
    return 10 * (r + 1) + (c + 1)


def from_c_square(z: int) -> int:
    """Inverse of c_square."""
    r, c = divmod(z, 10)
    if not (1 <= r <= N and 1 <= c <= N):
        raise ValueError(f"{z} is not one of the C program's squares 11..88")
    return (r - 1) * N + (c - 1)


def _leaf(me: int, opp: int) -> int:
    score = 0
    for corner, x in zip(CORNERS, X_SQUARES, strict=True):
        if me >> corner & 1:
            score += CORNER_VALUE
        elif opp >> corner & 1:
            score -= CORNER_VALUE
        elif me >> x & 1:
            score -= X_SQUARE_VALUE
        elif opp >> x & 1:
            score += X_SQUARE_VALUE
    return score


def leaf_value(s: State) -> int:
    """The program's static evaluation of `s`, for the side to move (no search, no mobility)."""
    _check_size(s)
    return _leaf(s.me, s.opp)


def _search(me: int, opp: int, d: int, level: int, passed: bool, alpha: int, beta: int) -> tuple[int, int]:
    """S(d, v, f, _, a, b): the value of the position for the side to move (`me`) and the move it
    keeps. `d` is the ply (0 at the root), `passed` whether the previous ply was a pass, and
    (alpha, beta) the window. Only the root's move is used."""
    if d > level:
        return _leaf(me, opp), PASS
    # j: the C source keeps alpha only above the last two levels, which add a mobility bonus after
    # the search and so can't use a bound taken from outside.
    best_value = alpha if d < level - 1 else -WINDOW
    best = PASS  # g: the C source leaves it unset until a move beats j, which only matters at the root
    count = 0  # c: legal moves, the mobility term
    s = State(me, opp, N)
    moves = legal_moves(s)
    while moves:  # ascending squares, the C loop's order
        bit = moves & -moves
        moves ^= bit
        a = bit.bit_length() - 1
        f = flips(s, a)
        count += 1
        w = -_search(opp & ~f, me | f | bit, d + 1, level, False, -beta, -best_value)[0]
        if w > best_value:  # strict: the first of equal moves stays
            best, best_value = a, w
            if w >= beta or w >= SURE_WIN:
                return w, best  # without the mobility bonus, as in the C source
    if count == 0:
        if passed:  # two passes in a row: the game is over
            diff = me.bit_count() - opp.bit_count()
            return (WIN + diff if diff > 0 else diff - WIN), PASS
        best_value = -_search(opp, me, d + 1, level, True, -beta, -best_value)[0]
    if d >= level - 1:
        return best_value + MOBILITY_VALUE * count, best
    return best_value, best


def search(s: State, level: int) -> tuple[int, int]:
    """(move, value): the move the program plays in `s` at `level`, as our action (PASS when it
    must pass), and the root value it prints alongside ("Value:"), for the side to move.

    Any level ≥ 0 is searched: the program's menu stops at 10, but its endgame deepening takes an
    odd starting level up to 11."""
    _check_size(s)
    if level < 0:
        raise ValueError(f"level must be ≥ 0, got {level}")
    if is_terminal(s):
        raise ValueError("cannot search a finished game")
    value, move = _search(s.me, s.opp, 0, level, False, -WINDOW, WINDOW)
    return move, value


def _check_size(s: State) -> None:
    if s.n != N:
        raise ValueError(f"Lievaart's engine only plays 8×8, got {s.n}×{s.n}")


@dataclass
class LievaartPlayer:
    """The engine at a fixed level, without endgame deepening, as a Player (players.py). It is
    deterministic, so `rng` is unused."""

    level: int
    name: str = ""

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"level must be in 0..10, got {self.level}")
        self.name = self.name or f"lievaart{self.level}"

    def act(self, states: Sequence[State], rng: np.random.Generator) -> list[int]:
        return [search(s, self.level)[0] for s in states]
