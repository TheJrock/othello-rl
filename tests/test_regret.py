"""regret.py: position values, regret matrices, the two reference sets, true regret on 4×4, the 6×6
position sampler, and the summaries (spec §4.7, E5). The 4×4 solve gives exact answers to check
against: with π* on both sides a game from θ ends in V*(θ), and π* never does worse than V*(θ)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from othello_rl import nets, regret, rundir, solver
from othello_rl.config import Config
from othello_rl.engine import State, is_terminal
from othello_rl.players import GreedyPlayer, NetPlayer


@pytest.fixture(scope="module")
def positions(table):
    return solver.eval_positions_4x4(table)[::16]  # ~500 of the 7,912


def _value(table, s):
    return table[(s.me, s.opp)]


def _net(seed):
    """A randomly initialised 4×4 net: a deterministic policy (its Q-values never tie)."""
    torch.manual_seed(seed)
    return NetPlayer(nets.build_net(Config(board=4, channels=4, layers=1)), epsilon=0.0, device="cpu")


def test_both_sides_perfect_ends_in_the_game_value(table, positions, rng):
    perfect = solver.PerfectPlayer(table)
    v = regret.position_values(perfect, perfect, positions, rng)
    assert v.dtype == np.int8 and list(v) == [_value(table, s) for s in positions]


def test_x_plays_the_side_to_move(table, positions, rng):
    """π* as X can only do at least as well as V*, and as T it holds X to at most V*. If the sides
    were swapped, both would fail wherever greedy blunders, which it does somewhere."""
    perfect, greedy = solver.PerfectPlayer(table), GreedyPlayer()
    v_star = np.array([_value(table, s) for s in positions])
    x_perfect = regret.position_values(perfect, greedy, positions, rng)
    t_perfect = regret.position_values(greedy, perfect, positions, rng)
    assert (x_perfect >= v_star).all() and (x_perfect > v_star).any()
    assert (t_perfect <= v_star).all() and (t_perfect < v_star).any()
    # Colour doesn't matter, only who is to move: the same positions with White to move agree.
    # (Two nets, so both sides are deterministic; π* breaks ties between optimal moves at random.)
    x, t = _net(1), _net(0)
    white = [replace(s, black_to_move=False) for s in positions]
    by_white = regret.position_values(x, t, white, rng)
    np.testing.assert_array_equal(by_white, regret.position_values(x, t, positions, rng))
    assert len(set(by_white.tolist())) == 3  # wins, draws and losses, so a flipped sign would show


def test_regret_matrix_and_true_regret(table, positions, rng):
    target, other = _net(0), _net(1)
    v_tt = regret.position_values(target, target, positions, rng)
    names, R = regret.regret_matrix(target, {"same": target, "other": other}, positions, rng)
    assert names == ["same", "other"] and R.dtype == np.int8 and R.shape == (2, len(positions))
    assert (R[0] == 0).all()  # T against itself is V(T, T) exactly
    np.testing.assert_array_equal(R[1], regret.position_values(other, target, positions, rng) - v_tt)
    assert (np.abs(R) <= 2).all() and (R[1] != 0).any()
    _, again = regret.regret_matrix(target, {"same": target, "other": other}, positions, rng, v_tt=v_tt)
    np.testing.assert_array_equal(again, R)  # a passed-in V(T, T) gives the same matrix

    true = regret.true_regret_4x4(target, positions, table, rng, v_tt=v_tt)
    v_star = np.array([_value(table, s) for s in positions])
    assert true.dtype == np.int8 and (true >= v_star - v_tt).all()  # π* keeps at least V*
    assert (true > 0).mean() > 0.2  # a random net throws away plenty


def _make_run(root, target, sampling, last=12):
    cfg = Config(
        exp="t", board=4, channels=4, layers=1, games=last, eval_every=1, pool_groups=1, target=target,
        sampling=sampling, openings="data/openings_4x4.json", solver_table=None, runs_root=str(root),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    for g in range(last + 1):
        torch.manual_seed(g)
        nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
    return run


def test_reference_sets(tmp_path, rng):
    runs = [_make_run(tmp_path, t, s) for t, s in (("env", "naive"), ("env", "pool"), ("negamax", "naive"))]
    every = regret.self_history_references(runs[0])
    assert list(every) == [f"self@g{g}" for g in range(1, 12)]  # trained, before the final one
    assert list(regret.self_history_references(runs[0], every=5)) == ["self@g1", "self@g6", "self@g11"]

    held = regret.heldout_references(runs[0], runs, n=4)
    from_runs = [f"{c}/seed0@g{g}" for c in ("env-pool", "negamax-naive") for g in (2, 7, 12)]
    assert list(held) == ["random", "greedy", "positional", *from_runs]  # finals in, own run out
    s = solver.eval_positions_4x4(solver.solve_4x4())[0]
    for player in [*every.values(), *held.values()]:
        (a,) = player.act([s], rng)
        assert s.n * s.n >= a >= 0


def test_sample_positions_spread_over_empties():
    picked = regret.sample_positions(n=6, count=63, min_empties=8, max_empties=13, seed=0)
    counts = [sum(regret.empties(s) == e for s in picked) for e in range(8, 14)]
    assert counts == [11, 11, 11, 10, 10, 10]  # 63 over 6 levels, the first ones one more
    assert len(set(picked)) == 63 and not any(is_terminal(s) for s in picked)
    assert picked == regret.sample_positions(n=6, count=63, min_empties=8, max_empties=13, seed=0)
    assert picked != regret.sample_positions(n=6, count=63, min_empties=8, max_empties=13, seed=1)
    with pytest.raises(ValueError, match="too few positions"):
        regret.sample_positions(n=4, count=200, min_empties=11, max_empties=11, seed=0)  # only a few exist


def test_summarize():
    R = np.array([[1, -1, 0], [0, 0, -2]], dtype=np.int8)
    out = regret.summarize(R, ["a", "b"])
    assert out["frac_positive"] == pytest.approx(1 / 3) and out["mean_max"] == pytest.approx(1 / 3)
    assert out["by_reference"] == pytest.approx({"a": 0.0, "b": -2 / 3})
    with pytest.raises(ValueError):
        regret.summarize(R, ["a"])


def test_regret_grid():
    # 4×4 positions by (empties, disc differential): 13 empties, −1; 13, +1; 12, 0 (twice).
    positions = [State(0b1, 0b110, 4), State(0b11, 0b100, 4), State(0b11, 0b1100, 4), State(0b101, 0b1010, 4)]
    assert [(regret.empties(s), regret.disc_differential(s)) for s in positions] == [
        (13, -1),
        (13, 1),
        (12, 0),
        (12, 0),
    ]
    e = [regret.empties(s) for s in positions]
    d = [regret.disc_differential(s) for s in positions]
    bins = np.array([11.5, 12.5, 13.5]), np.array([-1.5, -0.5, 0.5, 1.5])
    grid, counts = regret.regret_grid(e, d, np.array([2, 0, 1, 0]), *bins)
    assert grid.shape == counts.shape == (2, 3)
    np.testing.assert_array_equal(grid, [[np.nan, 0.5, np.nan], [2.0, np.nan, 0.0]])  # rows: 12, 13 empties
    np.testing.assert_array_equal(counts, [[0, 2, 0], [1, 0, 1]])
    grid, _ = regret.regret_grid(e, d, np.array([2, 0, 1, 0]), *bins, min_count=2)
    np.testing.assert_array_equal(grid, [[np.nan, 0.5, np.nan], [np.nan, np.nan, np.nan]])


def test_recovery():
    # 3 references, 4 positions; position 3 isn't lost. Position 0 is found by 1 reference,
    # position 1 by 2, position 2 by none.
    R = np.array([[1, 1, 0, 2], [0, 2, -1, 0], [-1, 0, 0, 0]], dtype=np.int8)
    lost = np.array([True, True, True, False])
    found = regret.recovery(R, lost, [1, 2, 3])
    # k=1: (1/3 + 2/3 + 0) / 3; k=2: (1 - 1/3 + 1 + 0) / 3 (C(2,2)/C(3,2) = 1/3 miss position 0); k=3: 2/3.
    np.testing.assert_allclose(found, [1 / 3, 5 / 9, 2 / 3])
    # Matches brute force over every subset.
    from itertools import combinations

    brute = [
        np.mean([(R[list(c)][:, lost] > 0).any(0).mean() for c in combinations(range(3), k)]) for k in (1, 2)
    ]
    np.testing.assert_allclose(found[:2], brute)
    with pytest.raises(ValueError):
        regret.recovery(R, lost, [4])
    assert np.isnan(regret.recovery(R, np.zeros(4, bool), [1])).all()


def test_regret_file_round_trip(tmp_path):
    path = tmp_path / "regret.npz"
    R = np.array([[1, -2], [0, 2]], dtype=np.int8)
    meta = {"format": 1, "target": {"games": 6, "sha1": None}, "summary": {"x": 0.5}}
    regret.save_regret_file(
        path, {"self_names": [], "heldout_names": ["random", "a/seed0@g5"], "heldout_R": R}, meta
    )
    arrays, back = regret.load_regret_file(path)  # no pickle needed for any of it
    assert back == meta and arrays["self_names"] == [] and arrays["heldout_names"] == ["random", "a/seed0@g5"]
    np.testing.assert_array_equal(arrays["heldout_R"], R)
    assert arrays["heldout_R"].dtype == np.int8
    assert [p.name for p in tmp_path.iterdir()] == ["regret.npz"]  # no temporary file left behind
