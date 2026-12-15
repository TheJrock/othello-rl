"""scripts/endgame_grading.py (spec §4.8 E10, added Dec 14): which positions are graded, the grading,
a random move's expectation, and the finals' own-games table. Edax isn't needed: its scores are given."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from othello_rl import edax
from othello_rl.engine import initial, is_terminal, legal_mask, step
from othello_rl.selfplay import Ply, Trajectory

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("endgame_grading", ROOT / "scripts" / "endgame_grading.py")
script = importlib.util.module_from_spec(_spec)
sys.modules["endgame_grading"] = script
_spec.loader.exec_module(script)


def _game(seed: int) -> Trajectory:
    """A random game to the end, recorded as play_games records one."""
    rng = np.random.default_rng(seed)
    s, plies = initial(8), []
    while not is_terminal(s):
        a = int(rng.choice(np.flatnonzero(legal_mask(s))))
        plies.append(Ply(s, a))
        s = step(s, a)[0]
    return Trajectory(plies, s)


def test_positions_are_late_with_a_choice_and_kept_once():
    games = [_game(k) for k in range(6)]
    replays = [{"games": games[:4]}, {"games": games[2:]}]  # games 2 and 3 appear twice
    positions = script.graded_positions(replays)
    assert len(positions) == len(set(positions))
    assert all(1 <= edax.empties(s) <= 20 and script.choices(s) >= 2 for s in positions)
    every = {p.state for g in games for p in g.plies}
    assert {s for s in every if script.gradable(s)} == set(positions)
    assert any(edax.empties(s) <= 20 and script.choices(s) == 1 for s in every)  # some were left out


def _at(empties: int):
    """Any position with that many empty squares (grade only reads the count)."""
    g = _game(0)
    return next(p.state for p in g.plies if edax.empties(p.state) == empties)


def test_a_mistake_is_a_worse_result_and_discs_lost_are_the_score_given_up():
    positions = [_at(3), _at(3), _at(8), _at(12), _at(18)]
    values = [
        {1: 4, 2: 0, 3: -2},  # win: the draw is a mistake
        {1: 4, 2: 0, 3: -2},  # win: the loss is a mistake
        {1: 0, 2: -2},  # draw: the best move
        {1: 6, 2: 2},  # win either way: not a mistake, but 4 discs given up
        {1: -2, 2: -10},  # lost either way: not a mistake
    ]
    g = script.grade(positions, values, [2, 3, 1, 2, 2])
    assert (g["moves"], g["mistakes"], g["mistake_rate"]) == (5, 2, 0.4)
    assert g["discs_lost"] == pytest.approx((4 + 6 + 0 + 4 + 8) / 5)
    assert g["by_empties"]["1-5"] == {"moves": 2, "mistakes": 2, "mistake_rate": 1.0, "discs_lost": 5.0}
    assert g["by_empties"]["6-10"]["mistakes"] == 0 and g["by_empties"]["16-20"]["discs_lost"] == 8.0


def test_a_random_move_is_graded_by_its_expectation():
    positions = [_at(3), _at(15)]
    values = [{1: 4, 2: 0, 3: -2}, {1: 0, 2: 0}]
    g = script.grade_random(positions, values)
    assert g["mistakes"] == pytest.approx(2 / 3, abs=0.01)
    assert g["discs_lost"] == pytest.approx(((0 + 4 + 6) / 3 + 0) / 2, abs=1e-3)
    assert g["by_empties"]["11-15"]["mistake_rate"] == 0


def test_own_games_grade_the_agents_moves_and_compare_20_empties_with_the_end(monkeypatch):
    games = [_game(k) for k in range(4)]
    agent_black = [True, False, True, False]
    positions = script.graded_positions([{"games": games}])
    index = {s: i for i, s in enumerate(positions)}
    values = [{int(a): 0 for a in np.flatnonzero(legal_mask(s)[: edax.PASS])} for s in positions]
    mine = [
        (p.state, p.action)
        for g, black in zip(games, agent_black)
        for p in g.plies
        if p.state.black_to_move == black and p.state in index
    ]
    for s, a in mine[:3]:  # three of the agent's moves lose a drawn position
        values[index[s]] = {b: (0 if b != a else -4) for b in values[index[s]]}

    def first_score(states, jobs=1):  # every game "won by the side to move" at 20 empties
        return [2] * len(states)

    monkeypatch.setattr(script.edax, "exact_scores", first_score)
    r = script.own_games({"agent": "a", "games": games, "agent_black": agent_black}, index, values, jobs=1)
    assert r["graded"]["moves"] == len(mine) and r["graded"]["mistakes"] == 3
    table = r["at_20_to_end"]
    assert sum(sum(row.values()) for row in table.values()) + r["ended_before_20"] == 4
    firsts = [next(p.state for p in g.plies if edax.empties(p.state) <= 20) for g in games]
    for result in ("win", "draw", "loss"):
        expected = sum(
            ("win" if f.black_to_move == b else "loss") == result for f, b in zip(firsts, agent_black)
        )
        assert sum(table[result].values()) == expected
    ends = [g.outcome_for(b) for g, b in zip(games, agent_black)]
    assert [sum(table[r][c] for r in table) for c in ("win", "draw", "loss")] == [
        ends.count(k) for k in (1, 0, -1)
    ]
