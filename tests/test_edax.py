"""The Edax wrapper (spec §4.8, E11). The format and parsing tests need nothing; the rest need the
built program (`make edax`) and are skipped without it, as test_lievaart.py's C checks are."""

from __future__ import annotations

import numpy as np
import pytest

from othello_rl import edax, evaluate
from othello_rl.engine import initial, is_terminal, legal_mask, step

built = pytest.mark.skipif(not edax.binary_path().exists(), reason="Edax isn't built (make edax)")


def _random_positions(count: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        s = initial(8)
        for _ in range(int(rng.integers(1, 50))):
            legal = np.flatnonzero(legal_mask(s))
            if legal.size == 0:
                break
            s = step(s, int(rng.choice(legal)))[0]
        out.append(s)
    return out


def test_the_start_position_reads_as_edax_writes_it():
    # bin/problem/start.obf in the release, Black to move
    assert edax.to_obf(initial(8)) == "---------------------------OX------XO--------------------------- X;"


def test_white_to_move_keeps_black_as_x():
    s = step(initial(8), edax.square_index("d3"))[0]  # Black has played d3
    line = edax.to_obf(s)
    assert line.endswith(" O;")
    black = {i for i, c in enumerate(line[:64]) if c == "X"}
    assert black == {edax.square_index(sq) for sq in ("d3", "d4", "d5", "e4")}
    assert [i for i, c in enumerate(line[:64]) if c == "O"] == [edax.square_index("e5")]


def test_positions_round_trip():
    positions = _random_positions(200)
    assert any(not s.black_to_move for s in positions) and any(s.black_to_move for s in positions)
    assert all(edax.from_obf(edax.to_obf(s)) == s for s in positions)


def test_moves_are_read_from_each_rows_principal_variation():
    output = (
        " # | depth|score|       time   |  nodes (N)  |   N/s    | principal variation\n"
        "---+------+-----+--------------+-------------+----------+---------------------\n"
        "  1|    1   +05        0:00.000            47            f5                  \n"
        "WARNING: missing best score in ----- X;\n"
        "  2|   10   -03        0:00.016        334171   20885688 E6 F4 e3 C5 d3 C3 b5\n"
        "  3| 14@73% +02        0:00.003        134736   44912000 d1 G1 b8\n"
    )
    assert edax.parse_moves(output, 3) == [edax.square_index(sq) for sq in ("f5", "e6", "d1")]
    with pytest.raises(RuntimeError, match="answered 3 of 4"):
        edax.parse_moves(output, 4)


def test_rows_give_score_and_depth():
    output = (
        "  1|   20   -08        0:00.080       4228115   52851438 g8 G3 g2\n"
        "  2| 14@73% +02        0:00.003        134736   44912000 d1 G1 b8\n"
        "  3|    1   +10        0:00.000             5            a4\n"
    )
    rows = edax.parse_rows(output, 3)
    assert [(r.score, r.depth) for r in rows] == [(-8, "20"), (2, "14@73%"), (10, "1")]


def test_a_finished_game_gives_the_empty_squares_to_the_winner():
    s = edax.from_obf("X" * 40 + "O" * 20 + "-" * 4 + " O;")  # White to move has lost 20-40
    assert edax.final_score(s) == -24
    assert edax.final_score(edax.from_obf("X" * 30 + "O" * 30 + "-" * 4 + " X;")) == 0


def _brute_force(s) -> int:
    """Exact score for the side to move by trying every line, in plain Python (few empties only)."""
    moves = np.flatnonzero(legal_mask(s)[: edax.PASS])
    if moves.size:
        return max(-_brute_force(step(s, int(a))[0]) for a in moves)
    passed = edax.State(me=s.opp, opp=s.me, n=8, black_to_move=not s.black_to_move)
    if legal_mask(passed)[: edax.PASS].any():
        return -_brute_force(passed)
    return edax.final_score(s)


def _late_positions(count: int, empties: range, seed: int) -> list:
    """Positions from random games with the given numbers of empty squares, the side to move
    sometimes without a move."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        s = initial(8)
        while not is_terminal(s):
            if 64 - (s.me | s.opp).bit_count() in empties and rng.random() < 0.3:
                out.append(s)
                break
            s = step(s, int(rng.choice(np.flatnonzero(legal_mask(s)))))[0]
    return out


@built
def test_exact_scores_match_a_brute_force_search():
    positions = _late_positions(120, range(1, 5), seed=2)
    positions += [
        p for p in _late_positions(400, range(1, 9), seed=3) if not legal_mask(p)[: edax.PASS].any()
    ][:10]
    assert any(not legal_mask(p)[: edax.PASS].any() for p in positions)  # forced passes are covered
    assert edax.exact_scores(positions, jobs=2, chunk=25) == [_brute_force(p) for p in positions]


@built
def test_move_scores_agree_with_our_solver():
    from othello_rl import perfect_play

    positions = [p for p in _late_positions(40, range(9, 12), seed=4) if legal_mask(p)[: edax.PASS].any()]
    for s, scores in zip(positions, edax.move_scores(positions, jobs=2)):
        assert {a: int(np.sign(v)) for a, v in scores.items()} == perfect_play.move_values(s)


@built
def test_a_search_short_of_the_end_is_refused(monkeypatch):
    s = _late_positions(1, range(18, 19), seed=5)[0]
    monkeypatch.setattr(edax, "EXACT_LEVEL", 5)  # level 5 searches 5 plies at 18 empties
    with pytest.raises(RuntimeError, match="wasn't exact"):
        edax.exact_scores([s])


def test_a_pass_is_played_without_asking_edax(monkeypatch):
    # White's a1 can't be flanked, so Black has no move; White can still play c1.
    s = edax.from_obf("OX" + "-" * 62 + " X;")
    assert not legal_mask(s)[: edax.PASS].any()

    def no_call(*args, **kwargs):
        raise AssertionError("Edax was asked about a pass")

    monkeypatch.setattr(edax, "best_moves", no_call)
    assert edax.EdaxPlayer(5).act([s], np.random.default_rng(0)) == [edax.PASS]


@built
def test_exact_search_finds_a_best_move_in_the_benchmark_positions():
    """Edax's own problems, with their known move scores, through our format and back."""
    lines = [ln for ln in (edax.BIN / "problem" / "fforum-1-19.obf").read_text().splitlines() if ln]
    states = [edax.from_obf(ln) for ln in lines]
    assert sum(not s.black_to_move for s in states) == 5
    for ln, a in zip(lines, edax.best_moves(states, 60)):
        scored = [m.strip().split(":") for m in ln.split(";")[1:] if ":" in m]
        best = max(int(v) for _, v in scored)
        assert a in {edax.square_index(sq) for sq, v in scored if int(v) == best}, ln[:66]


@built
def test_a_positions_move_doesnt_depend_on_the_rest_of_the_batch():
    positions = _random_positions(40, seed=1)
    positions = [s for s in positions if legal_mask(s)[: edax.PASS].any()]
    together = edax.best_moves(positions, 4)
    assert together == edax.best_moves(positions[::-1], 4)[::-1]
    assert together[:5] == [edax.best_moves([s], 4)[0] for s in positions[:5]]


@built
def test_edax_plays_whole_games_and_beats_random():
    from othello_rl.players import RandomPlayer

    bank = evaluate.load_states("data/openings_8x8.json")[:5]
    stats = evaluate.play_match(edax.EdaxPlayer(2), RandomPlayer(), bank, np.random.default_rng(0))
    assert stats.games == 10 and stats.wins >= 8
