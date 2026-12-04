"""perfect_play.py (spec §4.8, E10): Takizawa's optimal line, exact move values, and playouts against a
perfect opponent. Positions are taken from the line's last 12 moves, where the solver is fast."""

import numpy as np
import pytest

from othello_rl.engine import is_terminal, legal_moves, step
from othello_rl.perfect_play import (
    PerfectPlayer,
    equivalent_moves,
    line_moves,
    line_states,
    move_values,
    playout,
    square,
    square_name,
)

STATES = line_states()
MOVES = line_moves()


def at(empties: int):
    """The line's position with this many empties, and the line's move there."""
    return STATES[60 - empties], MOVES[60 - empties]


class WorstPlayer:
    """Always a move with the worst exact result for itself."""

    name = "worst"

    def act(self, states, rng):
        out = []
        for s in states:
            values = move_values(s)
            worst = min(values.values())
            out.append(min(a for a, v in values.items() if v == worst))
        return out


def test_the_line_is_a_legal_draw():
    assert len(MOVES) == 60 and [square_name(a) for a in MOVES[:3]] == ["f5", "d6", "c3"]
    for s, a in zip(STATES, MOVES):
        assert legal_moves(s) >> a & 1
    end = STATES[-1]
    assert is_terminal(end) and end.me.bit_count() == end.opp.bit_count() == 32


def test_square_names():
    assert [square_name(square(x)) for x in ("a1", "h1", "d3", "H8")] == ["a1", "h1", "d3", "h8"]
    assert square_name(64) == "pass"


def test_equivalent_moves():
    # The four openings are mirror images of each other; a late position has no symmetry.
    assert {square_name(a) for a in equivalent_moves(STATES[0], square("f5"))} == {"d3", "c4", "f5", "e6"}
    s, a = at(12)
    assert equivalent_moves(s, a) == {a}


def test_move_values_on_the_line():
    for empties in (12, 10, 6):
        s, a = at(empties)
        values = move_values(s)
        assert set(values) == {x for x in range(64) if legal_moves(s) >> x & 1}
        assert values[a] == 0 and max(values.values()) == 0  # the line's move keeps the draw
    assert -1 in move_values(at(12)[0]).values()  # and a losing move exists there


@pytest.mark.parametrize("agent_first", [True, False])
def test_perfect_against_perfect_holds_the_draw(agent_first):
    s, _ = at(12)
    p = playout(PerfectPlayer(), s, agent_first, np.random.default_rng(0))
    assert (p.empties, p.start_value, p.result) == (12, 0, 0)
    assert p.agent_discs == p.perfect_discs == 32
    assert p.agent_kept == p.agent_moves > 0 and p.first_loss_empties is None
    assert len(p.moves) >= 12


@pytest.mark.parametrize("agent_first", [True, False])
def test_mistakes_are_punished_and_found(agent_first):
    s, _ = at(12)
    p = playout(WorstPlayer(), s, agent_first, np.random.default_rng(0))
    assert p.start_value == 0 and p.result == -1 and p.agent_discs < p.perfect_discs
    assert p.first_loss_empties is not None and p.first_loss_empties <= (12 if agent_first else 11)
    assert p.agent_kept < p.agent_moves


def test_perfect_player_keeps_a_win():
    # After a losing move on the line, the perfect player (now to move, and winning) never lets it go,
    # even against perfect defence.
    s, _ = at(10)
    loser = min(a for a, v in move_values(s).items() if v == -1)
    after = step(s, loser)[0]
    p = playout(PerfectPlayer(), after, agent_first=False, rng=np.random.default_rng(0))
    assert p.start_value == -1 and p.result == -1 and p.agent_kept == p.agent_moves
