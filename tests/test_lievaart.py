"""The port of Lievaart's 1987 engine (spec §4.8, E9): square mapping, evaluation, the C program's
quirks, the player, and move-for-move parity with the compiled original when it has been built
(`make lievaart-check` builds it in data/cache/lievaart/)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from othello_rl import evaluate, lievaart
from othello_rl.engine import State, from_string, initial, is_terminal, legal_mask, step
from othello_rl.players import GreedyPlayer, PositionalPlayer, RandomPlayer

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("lievaart_c", ROOT / "scripts" / "lievaart_c.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["lievaart_c"] = module
    spec.loader.exec_module(module)
    return module


def _sq(name: str) -> int:
    """'b2' → our square index: column letter, then row 1-8 from the top (the C program's layout)."""
    return (int(name[1]) - 1) * 8 + "abcdefgh".index(name[0])


def _bits(squares) -> int:
    return sum(1 << s for s in squares)


def _position(me=(), opp=()) -> State:
    return State(_bits(map(_sq, me)), _bits(map(_sq, opp)), 8)


def _discs(x: int) -> list[int]:
    return [i for i in range(64) if x >> i & 1]


def test_square_mapping():
    assert [lievaart.c_square(_sq(n)) for n in ("a1", "h1", "d4", "a8", "h8")] == [11, 18, 44, 81, 88]
    assert [lievaart.from_c_square(lievaart.c_square(a)) for a in range(64)] == list(range(64))
    # The C squares go up in our order too, which is what makes "first best move" mean the same.
    assert [lievaart.c_square(a) for a in range(64)] == sorted(lievaart.c_square(a) for a in range(64))
    for bad in (-1, 64):
        with pytest.raises(ValueError):
            lievaart.c_square(bad)
    for bad in (0, 10, 19, 20, 89, 90, 99):
        with pytest.raises(ValueError):
            lievaart.from_c_square(bad)
    # The C program starts with its own discs (White) on 44 and 55 and yours (Black) on 45 and 54.
    s = initial(8)  # Black to move, so `me` is Black
    assert {lievaart.c_square(a) for a in _discs(s.opp)} == {44, 55}
    assert {lievaart.c_square(a) for a in _discs(s.me)} == {45, 54}


@pytest.mark.parametrize(
    ("me", "opp", "value"),
    [
        (["a1"], [], 300),  # own corner
        ([], ["h8"], -300),  # opposing corner
        (["b2"], [], -50),  # own X-square next to an empty corner
        ([], ["g7"], 50),  # opposing X-square next to an empty corner
        (["b2"], ["a1"], -300),  # an X-square only counts while its corner is empty
        (["a1", "b2"], [], 300),
        (["a1", "g2", "h8"], ["b7", "a8"], 300 - 50 - 300 + 300),
        (["d4", "e5", "c3"], ["d5", "e4"], 0),  # nothing else counts
    ],
)
def test_leaf_value(me, opp, value):
    assert lievaart.leaf_value(_position(me, opp)) == value
    assert lievaart.leaf_value(_position(opp, me)) == -value  # the same board, other side to move


def _one_move_left(cells: list[str]) -> State:
    """A board with one empty square, from 64 cells of 'X' (side to move), 'O' or '.'."""
    assert len(cells) == 64 and cells.count(".") == 1
    return State(
        _bits(i for i, c in enumerate(cells) if c == "X"),
        _bits(i for i, c in enumerate(cells) if c == "O"),
        8,
    )


def _sole_move_then_full(s: State) -> State:
    """Play the only legal square; the board is then full and the game over."""
    (a,) = np.flatnonzero(legal_mask(s))
    after, _, done = step(s, int(a))
    assert done and (after.me | after.opp).bit_count() == 64
    return after


def test_finished_game_values():
    """Two passes in a row score 8000 + disc difference when ahead, else difference − 8000: a draw
    is worth −8000, the same as losing by nothing. Each position has one move, h8, which fills the
    board."""
    win = ["X"] * 64
    win[62], win[63] = "O", "."  # h8 flips g8: 64-0
    loss = ["O"] * 64
    loss[61], loss[63] = "X", "."  # h8 flips g8 (between f8 and h8): 3-61
    draw = ["X"] * 32 + ["O"] * 32  # rows 1-4 X, rows 5-8 O
    draw[:7] = ["O"] * 7  # a1-g1 to O
    draw[63] = "."  # h8 flips h7-h5 and g7-e5 (6 discs): 32-32
    for cells, diff, value in ((win, 64, 8064), (loss, -58, -8058), (draw, 0, -8000)):
        s = _one_move_left(cells)
        after = _sole_move_then_full(s)
        assert after.opp.bit_count() - after.me.bit_count() == diff  # `opp` is the side that moved
        assert lievaart.search(s, 5) == (_sq("h8"), value)


def test_search_is_level_plus_one_plies():
    """In the 64-0 position above, the game ends 3 plies down: h8, then a pass by each side. Level 2
    (3 plies) sees it. Levels 0 and 1 stop at a leaf: 4 corners (1200) plus 8 for the one legal move.
    Level 11, past the menu's 10, is where the original's deepening can take an odd level."""
    cells = ["X"] * 64
    cells[62], cells[63] = "O", "."
    s = _one_move_left(cells)
    h8 = _sq("h8")
    assert [lievaart.search(s, level) for level in (0, 1, 2, 3, 11)] == [(h8, 1208), (h8, 1208)] + [
        (h8, 8064)
    ] * 3


def _best_final_diff(s: State) -> int:
    """Exact negamax disc difference for the side to move (small endgames only)."""
    if is_terminal(s):
        return s.me.bit_count() - s.opp.bit_count()
    return max(-_best_final_diff(step(s, int(a))[0]) for a in np.flatnonzero(legal_mask(s)))


def test_sure_win_stops_the_search():
    """g8 is tried before h8 and wins by 6. That reaches 8003, so the search stops there, though h8
    wins by 10. Found by searching random endgames (Nov 30).

    This pins the early-out, not its exact threshold. Telling 8003 from 8004 apart needs a win by
    exactly 3, so an odd number of discs, so a game that ends with a square still empty: none turned
    up in 200k random games. The threshold is copied from the C source (w>=8003)."""
    board = """
        XXXXXXXO
        XOOOOXXX
        XOOOOXOX
        XOXOOXOX
        XXOXOOOX
        XOXXOXOX
        XXOOOXOX
        XXXXXX..
    """
    s = from_string(board)
    g8, h8 = _sq("g8"), _sq("h8")
    assert np.flatnonzero(legal_mask(s)).tolist() == [g8, h8]
    assert -_best_final_diff(step(s, g8)[0]) == 6
    assert -_best_final_diff(step(s, h8)[0]) == 10
    assert lievaart.search(s, 3) == (g8, 8006)


# The original's replies, recorded Nov 30 from the compiled lievaart2.c (scripts/lievaart_c.py):
# Black opens d3, then plays the first legal square; (Black's move, White's reply, printed value).
ORIGINAL_REPLIES = {
    0: [(19, 18, 24), (17, 11, 48), (3, 20, 24)],
    1: [(19, 18, -8), (17, 20, 24), (21, 12, 24)],
    2: [(19, 18, -16), (17, 20, 24), (21, 12, 40)],
    3: [(19, 34, -8), (41, 11, 0), (10, 20, 0)],
    4: [(19, 34, 0), (41, 20, 0), (13, 11, 32)],
    5: [(19, 18, 0), (17, 20, 0), (21, 12, 24)],
}


@pytest.mark.parametrize("level", sorted(ORIGINAL_REPLIES))
def test_known_replies_of_the_original(level):
    s = initial(8)
    for black, white, value in ORIGINAL_REPLIES[level]:
        s = step(s, black)[0]
        assert lievaart.search(s, level) == (white, value)
        s = step(s, white)[0]


def test_player():
    p = lievaart.LievaartPlayer(3)
    assert p.name == "lievaart3"
    rng = np.random.default_rng(0)
    start = initial(8)
    move = lievaart.search(start, 3)[0]
    assert legal_mask(start)[move]
    assert p.act([start, start], rng) == [move, move]  # deterministic
    assert p.act([], rng) == []
    # A forced pass: Black's lone disc on b1 can't flank White's corner, but White can play c1.
    forced = _position(me=["b1"], opp=["a1"])
    assert legal_mask(forced)[lievaart.PASS]
    assert p.act([forced], rng) == [lievaart.PASS]
    finished = _position(me=["a1"])
    with pytest.raises(ValueError, match="finished"):
        p.act([finished], rng)
    with pytest.raises(ValueError, match="8×8"):
        p.act([initial(6)], rng)
    for bad in (-1, 11):
        with pytest.raises(ValueError):
            lievaart.LievaartPlayer(bad)
    with pytest.raises(ValueError):
        lievaart.search(start, -1)
    assert lievaart.HEWGILL_LEVELS == {"easy": 1, "medium": 2, "hard": 3}


def test_player_in_a_match():
    openings = evaluate.load_states(ROOT / "data" / "openings_8x8.json")[:2]
    m = evaluate.play_match(lievaart.LievaartPlayer(1), GreedyPlayer(), openings, np.random.default_rng(0))
    assert m.games == 4


_BINARY = _script().binary_path()


@pytest.mark.skipif(not _BINARY.exists(), reason="the original isn't built: run `make lievaart-check`")
@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_matches_the_original(level):
    """Whole games against the compiled original, endgame deepening included."""
    script = _script()
    for black, seed in ((RandomPlayer(), 0), (PositionalPlayer(8), 1)):
        g = script.check_game(_BINARY, level, black, np.random.default_rng(seed))
        assert g.mismatch is None
        assert g.compared > 20 and g.deepened > 0
