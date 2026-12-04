"""Playing against perfect play on 8×8 (spec §4.8, E10).

8×8 Othello is weakly solved: perfect play from the start is a draw (Takizawa, "Othello is Solved",
arXiv 2310.19387v3, 2024). The paper gives one game of perfect play by both sides (its Fig. 1),
`TAKIZAWA_LINE`. It ends 32-32, so every position on it is a draw for the side to move. That gives
the agents a test with known answers:

- along the line, which move each agent picks, and what it thinks the position is worth (the truth
  is 0, a draw, everywhere on it);
- near its end, where `solver.solve_wld` is fast enough, an exact grade for every move, and
  playouts against a perfect opponent (`PerfectPlayer`): from a drawn position, does the agent hold
  the draw?

`PerfectPlayer` plays for the result (win, draw or loss), not the disc margin: among the moves that
keep the best result, it takes the lowest square. So a playout's final disc count is one perfect
game's, not the largest win a perfect player could force.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .engine import (
    State,
    flips,
    initial,
    is_terminal,
    legal_moves,
    pass_action,
    step,
    transform_action,
    transform_state,
)
from .players import Player
from .solver import solve_wld

# Takizawa (2024), Fig. 1: "an optimal game record designated by our study". Standard notation,
# column a-h then row 1-8 from the top, the same as engine.py's squares (square = 8 * row + column).
TAKIZAWA_LINE = (
    "F5D6C3D3C4F4F6F3E6E7D7C5B6D8C6C7D2B5A5A6A7G5E3B4C8G6G4C2"
    "E8D1F7E2G3H4F1E1F2G1B1F8G8B3H3B2H5B7A3A4A1A2C1H2H1G2B8A8G7H8H7H6"
)
N = 8


def square(name: str) -> int:
    """'f5' or 'F5' -> engine square index."""
    return "abcdefgh".index(name[0].lower()) + N * (int(name[1]) - 1)


def square_name(a: int) -> str:
    return "pass" if a == pass_action(N) else "abcdefgh"[a % N] + str(a // N + 1)


def line_moves() -> list[int]:
    """The line's 60 moves as squares (it has no passes)."""
    return [square(TAKIZAWA_LINE[i : i + 2]) for i in range(0, len(TAKIZAWA_LINE), 2)]


def line_states() -> list[State]:
    """The 61 positions of the line: the start, then after each move. Position i (0-59) is where
    move i + 1 is played, with 60 - i empties."""
    states = [initial(N)]
    for a in line_moves():
        states.append(step(states[-1], a)[0])
    return states


def equivalent_moves(s: State, a: int) -> set[int]:
    """`a` and its images under every symmetry of the board that leaves `s` unchanged: moves that are
    exactly as good as `a`, because they lead to the same position seen in a mirror."""
    out = {a}
    for k in range(1, 8):
        t = transform_state(s, k)
        if (t.me, t.opp) == (s.me, s.opp):
            out.add(transform_action(a, s.n, k))
    return out


def _squares(bits: int) -> list[int]:
    out = []
    while bits:
        b = bits & -bits
        out.append(b.bit_length() - 1)
        bits ^= b
    return out


def move_values(s: State, tt: dict | None = None) -> dict[int, int]:
    """Exact win/draw/loss value (1, 0, -1) of each legal action for the side to move in `s`: the
    value of the position after it, from the mover's side. A forced pass is the one action. Pass the
    same `tt` to related calls to share the solver's work. Practical up to ~18 empties (seconds on 8×8
    at 16, ~20 s at 18)."""
    tt = {} if tt is None else tt
    moves = legal_moves(s)
    if not moves:
        child = State(s.opp, s.me, s.n, not s.black_to_move)
        return {pass_action(s.n): -solve_wld(child, tt=tt)}
    out = {}
    for a in _squares(moves):
        f = flips(s, a)
        child = State(s.opp & ~f, s.me | f | (1 << a), s.n, not s.black_to_move)
        out[a] = -solve_wld(child, tt=tt)
    return out


class PerfectPlayer:
    """Plays a move with the best exact result for the side to move (the lowest square among equals)."""

    name = "perfect"

    def __init__(self, tt: dict | None = None):
        self.tt = {} if tt is None else tt

    def act(self, states: Sequence[State], rng: np.random.Generator) -> list[int]:
        out = []
        for s in states:
            values = move_values(s, self.tt)
            best = max(values.values())
            out.append(min(a for a, v in values.items() if v == best))
        return out


@dataclass
class Playout:
    """One game from `start` between an agent and PerfectPlayer."""

    empties: int  # at the start
    agent_first: bool  # the agent was the side to move at the start
    start_value: int  # exact value of the start for the agent (0 on the line: a draw)
    result: int  # for the agent at the end: 1 win, 0 draw, -1 loss
    agent_discs: int
    perfect_discs: int
    agent_moves: int = 0  # the agent's moves with a choice (more than one legal action)
    agent_kept: int = 0  # ... that kept the game's exact value
    first_loss_empties: int | None = None  # empties before the agent's first move that lowered the value
    moves: list[str] = field(default_factory=list)


def playout(
    agent: Player, start: State, agent_first: bool, rng: np.random.Generator, tt: dict | None = None
) -> Playout:
    """Play `start` to the end, the agent against PerfectPlayer, and grade each of the agent's moves
    exactly. The game's value for the agent only changes on its own moves (a perfect player never
    gives anything back), so the result is the start's value minus what the agent's mistakes cost."""
    tt = {} if tt is None else tt
    perfect = PerfectPlayer(tt)
    agent_black = start.black_to_move == agent_first
    s = start
    values = move_values(s, tt)
    value = max(values.values()) if agent_first else -max(values.values())  # for the agent
    p = Playout(
        N * N - (s.me | s.opp).bit_count(), agent_first, value, result=0, agent_discs=0, perfect_discs=0
    )
    while not is_terminal(s):
        agents_turn = s.black_to_move == agent_black
        if agents_turn:
            values = move_values(s, tt)
            a = agent.act([s], rng)[0]
            if len(values) > 1:
                p.agent_moves += 1
                if values[a] == value:
                    p.agent_kept += 1
                elif p.first_loss_empties is None:
                    p.first_loss_empties = N * N - (s.me | s.opp).bit_count()
            value = values[a]
        else:
            a = perfect.act([s], rng)[0]
        p.moves.append(square_name(a))
        s = step(s, a)[0]
    black, white = (s.me, s.opp) if s.black_to_move else (s.opp, s.me)
    mine, theirs = (black, white) if agent_black else (white, black)
    p.agent_discs, p.perfect_discs = mine.bit_count(), theirs.bit_count()
    p.result = (p.agent_discs > p.perfect_discs) - (p.agent_discs < p.perfect_discs)
    if p.result != value:
        raise AssertionError(f"the game ended {p.result} for the agent, but its tracked value was {value}")
    return p
