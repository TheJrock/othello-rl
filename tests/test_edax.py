"""The Edax wrapper (spec §4.8, E11). The format and parsing tests need nothing; the rest need the
built program (`make edax`) and are skipped without it, as test_lievaart.py's C checks are."""

from __future__ import annotations

import numpy as np
import pytest

from othello_rl import edax, evaluate
from othello_rl.engine import initial, legal_mask, step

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
