"""Eval harness: Wilson intervals, opening banks, matches, 4×4 solver metrics (spec §4.7, D4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from othello_rl import engine as E
from othello_rl import evaluate, solver
from othello_rl.evaluate import (
    EvalContext,
    MatchStats,
    crossplay_matrix,
    endgame_accuracy,
    endgame_values,
    evaluate_checkpoint,
    load_endgame_set,
    load_states,
    opening_bank,
    optimal_move_accuracy,
    permutation_test,
    play_match,
    q_solver_corr,
    q_solver_mse,
    reference_players,
    save_states,
    solver_values,
    summarize_run,
    wilson_interval,
)
from othello_rl.nets import QNet
from othello_rl.players import NetPlayer, RandomPlayer


class Lowest:
    """Deterministic: always the lowest legal action (pass included when forced)."""

    def __init__(self, name="lowest"):
        self.name = name
        self.batches: list[list[E.State]] = []

    def act(self, states, rng):
        self.batches.append(list(states))
        return [int(np.flatnonzero(E.legal_mask(s))[0]) for s in states]


class Highest(Lowest):
    def act(self, states, rng):
        return [int(np.flatnonzero(E.legal_mask(s))[-1]) for s in states]


# --- Wilson interval ----------------------------------------------------------------------------


def test_wilson_known_values():
    lo, hi = wilson_interval(0.5, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    assert wilson_interval(0.0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_interval(1.0, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)


@pytest.mark.parametrize("score", [0.0, 0.1, 0.37, 0.5, 0.9, 1.0])
def test_wilson_properties(score):
    lo, hi = wilson_interval(score, 50)
    assert 0.0 <= lo <= score <= hi <= 1.0
    lo2, hi2 = wilson_interval(1 - score, 50)
    assert (lo2, hi2) == pytest.approx((1 - hi, 1 - lo))  # symmetric under swapping the players
    lo3, hi3 = wilson_interval(score, 500)
    assert hi3 - lo3 < hi - lo  # more games, narrower interval


def test_wilson_rejects_bad_input():
    for score, n in [(0.5, 0), (1.2, 10), (-0.1, 10)]:
        with pytest.raises(ValueError):
            wilson_interval(score, n)


def test_match_stats_ci_uses_draws_as_half():
    m = MatchStats(wins=3, draws=2, losses=5)
    assert m.games == 10 and m.score == 0.4
    assert m.ci() == wilson_interval(0.4, 10)


# --- opening banks ------------------------------------------------------------------------------


def test_enumerated_4x4_bank():
    bank = opening_bank(4, plies=2, count=None, seed=0)
    assert len(bank) == 12  # 4 first moves × 3 replies; two different plies can't transpose this early
    assert len(set(bank)) == 12
    for s in bank:
        assert s.black_to_move and (s.me | s.opp).bit_count() == 6 and not E.is_terminal(s)
    assert bank == opening_bank(4, plies=2, count=None, seed=99)  # enumeration ignores the seed


def test_sampled_bank_is_distinct_reproducible_and_reachable():
    bank = opening_bank(6, plies=4, count=100, seed=0)
    assert len(bank) == len(set(bank)) == 100
    for s in bank:
        assert s.black_to_move and (s.me | s.opp).bit_count() == 8 and not E.is_terminal(s)
    assert bank == opening_bank(6, plies=4, count=100, seed=0)
    assert bank != opening_bank(6, plies=4, count=100, seed=1)
    every = opening_bank(6, plies=4, count=None, seed=0)
    assert len(every) == 236  # regression number (Nov 23); 60 up to symmetry
    assert set(bank) <= set(every)


def test_bank_refuses_impossible_counts():
    with pytest.raises(ValueError, match="found only 12"):
        opening_bank(4, plies=2, count=13, seed=0)


def test_bank_file_round_trip(tmp_path):
    bank = opening_bank(6, plies=4, count=20, seed=0)
    save_states(bank, tmp_path / "openings.json")
    assert load_states(tmp_path / "openings.json") == bank


# --- matches ------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", E.SIZES)
def test_player_vs_clone_scores_exactly_half(n, rng):
    """Each opening is played once with each side moving first, so against an identical
    deterministic player the two games mirror each other and wins cancel losses exactly."""
    openings = opening_bank(n, plies=2, count=None, seed=0)
    for p1, p2 in [(Lowest(), Lowest()), (Highest(), Highest())]:
        m = play_match(p1, p2, openings, rng)
        assert m.games == 2 * len(openings)
        assert m.wins == m.losses and m.score == 0.5
    same = Lowest()
    assert play_match(same, same, openings, rng).score == 0.5  # one object on both sides


def test_p1_moves_first_in_exactly_one_game_per_opening(rng):
    openings = opening_bank(6, plies=4, count=30, seed=0)
    p1 = Lowest("p1")
    play_match(p1, Highest("p2"), openings, rng)
    assert p1.batches[0] == openings  # one batched call, every opening once, in order


def test_swapping_players_mirrors_the_result(rng):
    openings = opening_bank(6, plies=4, count=30, seed=0)
    a = play_match(Lowest(), Highest(), openings, rng)
    b = play_match(Highest(), Lowest(), openings, rng)
    assert (b.wins, b.draws, b.losses) == (a.losses, a.draws, a.wins)


def test_margins_come_from_the_same_games_and_agree_with_the_results():
    openings = opening_bank(6, plies=4, count=30, seed=0)
    stats, margins = evaluate.play_match_margins(Lowest(), Highest(), openings, np.random.default_rng(3))
    assert stats == play_match(Lowest(), Highest(), openings, np.random.default_rng(3))
    assert len(margins) == stats.games and any(m < 0 for m in margins) and any(m > 0 for m in margins)
    signs = (sum(m > 0 for m in margins), sum(m == 0 for m in margins), sum(m < 0 for m in margins))
    assert signs == (stats.wins, stats.draws, stats.losses)
    # Swapped, game 2k is the old game 2k + 1 from the other side, and the other way round.
    _, swapped = evaluate.play_match_margins(Highest(), Lowest(), openings, np.random.default_rng(3))
    assert swapped == [-margins[i ^ 1] for i in range(len(margins))]


def test_disc_margin_is_by_colour_whoever_is_to_move():
    black, white = 0b111, 0b1000  # 3 black discs, 1 white
    for black_to_move in (True, False):
        me, opp = (black, white) if black_to_move else (white, black)
        s = E.State(me=me, opp=opp, n=4, black_to_move=black_to_move)
        assert evaluate.disc_margin(s, black=True) == 2 and evaluate.disc_margin(s, black=False) == -2


def test_play_match_needs_openings(rng):
    with pytest.raises(ValueError):
        play_match(Lowest(), Highest(), [], rng)


def test_reference_strengths_on_6x6_bank(rng):
    """Spec §4.3 sanity check: positional ≫ random and greedy > random on 6×6 (the data/ bank's recipe)."""
    refs = reference_players(6)
    openings = opening_bank(6, plies=6, count=100, seed=0)
    assert play_match(refs["positional"], refs["random"], openings, rng).score > 0.75
    assert play_match(refs["greedy"], refs["random"], openings, rng).score > 0.5
    assert play_match(refs["positional"], refs["greedy"], openings, rng).score > 0.5


# --- 4×4 solver metrics -------------------------------------------------------------------------


class SolverQNet(torch.nn.Module):
    """A perfect Q for 4×4: decodes the input planes back into a position and returns the solver's
    exact value for every legal move (−1 for illegal ones, which play is masked from anyway)."""

    def __init__(self, table, scale=1.0, offset=0.0):
        super().__init__()
        self.table, self.scale, self.offset = table, scale, offset

    def forward(self, x):
        rows = []
        for planes in x.cpu().numpy().round().astype(np.uint8):
            me, opp = (int(np.packbits(p.ravel(), bitorder="little")[:2].view("<u2")[0]) for p in planes[:2])
            rows.append(np.nan_to_num(solver.child_values(self.table, E.State(me, opp, 4)), nan=-1.0))
        return torch.tensor(np.stack(rows) * self.scale + self.offset, dtype=torch.float32)


@pytest.fixture(scope="module")
def positions(table):
    return solver.eval_positions_4x4(table)[::10]  # every 10th: ~790 positions, enough and quick


@pytest.fixture(scope="module")
def values(table, positions):
    return solver_values(table, positions)


def test_solver_qnet_decodes_planes(table, positions):
    """The test double itself: Q from the planes equals child_values of the original position."""
    q = NetPlayer(SolverQNet(table)).q_values(positions[:20])
    for s, row in zip(positions[:20], q):
        legal = E.legal_mask(s)
        np.testing.assert_array_equal(row[legal], solver.child_values(table, s)[legal])


def test_perfect_q_scores_perfectly(table, positions, values, rng):
    player = NetPlayer(SolverQNet(table))
    assert optimal_move_accuracy(player, positions, values, rng) == 1.0
    assert q_solver_mse(player, positions, values) == 0.0
    assert q_solver_corr(player, positions, values) == pytest.approx(1.0)


def test_corr_ignores_scale_and_offset_but_mse_does_not(table, positions, values, rng):
    """A Q that ranks every move correctly but is shrunk toward 0.2 still plays perfectly: the
    correlation stays 1 while the MSE shows the magnitudes are off."""
    player = NetPlayer(SolverQNet(table, scale=0.3, offset=0.2))
    assert optimal_move_accuracy(player, positions, values, rng) == 1.0
    assert q_solver_corr(player, positions, values) == pytest.approx(1.0)
    assert q_solver_mse(player, positions, values) > 0.1


def test_random_accuracy_matches_chance(table, positions, values, rng):
    chance = solver.chance_accuracy(table, positions)
    acc = np.mean([optimal_move_accuracy(RandomPlayer(), positions, values, rng) for _ in range(20)])
    assert acc == pytest.approx(chance, abs=0.02)


def test_illegal_moves_are_never_optimal(positions, values, rng):
    class PlaysPass:
        name = "pass"

        def act(self, states, rng):
            return [16] * len(states)  # pass is illegal in every eval position (≥ 2 legal moves)

    assert optimal_move_accuracy(PlaysPass(), positions, values, rng) == 0.0


def test_evaluate_checkpoint_fields(table, positions, values, rng):
    from othello_rl.config import Config
    from othello_rl.nets import build_net

    cfg = Config(board=4, channels=8, layers=1)
    ctx = EvalContext(
        openings=opening_bank(4, 4, None, 0)[:5],
        references=reference_players(4),
        table=table,
        positions_4x4=positions,
        values_4x4=values,
    )
    net = build_net(cfg)
    first = evaluate_checkpoint(net, None, cfg, ctx, rng)
    assert "score_selfplay" not in first  # no previous checkpoint at game 0
    row = evaluate_checkpoint(net, net, cfg, ctx, rng)
    for name in ("random", "greedy", "positional", "selfplay"):
        assert 0.0 <= row[f"score_{name}"] <= 1.0
        lo, hi = row[f"ci_{name}"]
        assert lo <= row[f"score_{name}"] <= hi
    assert row["score_selfplay"] == 0.5  # a greedy net against itself, each opening from both sides
    assert {"accuracy_4x4", "q_mse_4x4", "q_corr_4x4"} <= row.keys()


# --- endgame accuracy (the 6×6 metric, checked on 4×4 records against the full table) -------------


@pytest.fixture(scope="module")
def endgame_records(table, tmp_path_factory):
    """A 4×4 endgame set written to and read back from the data/ file format (null ↔ NaN)."""
    import json

    records = solver.build_endgame_set(count=60, min_empties=5, max_empties=9, seed=0, workers=1, n=4)
    path = tmp_path_factory.mktemp("endgame") / "endgame4.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return load_endgame_set(path)


def test_endgame_values_match_solver_values(table, endgame_records):
    positions, values = endgame_values(endgame_records)
    np.testing.assert_array_equal(values, solver_values(table, positions))


def test_endgame_accuracy_perfect_random_and_illegal(table, endgame_records, rng):
    assert endgame_accuracy(solver.PerfectPlayer(table), endgame_records, rng) == 1.0
    positions, _ = endgame_values(endgame_records)
    chance = solver.chance_accuracy(table, positions)
    acc = np.mean([endgame_accuracy(RandomPlayer(), endgame_records, rng) for _ in range(200)])
    assert acc == pytest.approx(chance, abs=0.02)

    class PlaysPass:
        name = "pass"

        def act(self, states, rng):
            return [16] * len(states)

    assert endgame_accuracy(PlaysPass(), endgame_records, rng) == 0.0


def test_evaluate_checkpoint_logs_endgame_accuracy(endgame_records, rng):
    from othello_rl.config import Config
    from othello_rl.nets import build_net

    cfg = Config(board=4, channels=8, layers=1)
    ctx = EvalContext(
        openings=opening_bank(4, 4, None, 0)[:5], references=reference_players(4), endgame_set=endgame_records
    )
    row = evaluate_checkpoint(build_net(cfg), None, cfg, ctx, rng)
    assert 0.0 <= row["endgame_accuracy"] <= 1.0
    assert "accuracy_4x4" not in row


# --- cross-play (spec §4.7, E3) ----------------------------------------------------------------


class Middle(Lowest):
    def act(self, states, rng):
        return [int((legal := np.flatnonzero(E.legal_mask(s)))[len(legal) // 2]) for s in states]


def test_crossplay_matrix_is_play_match_for_every_pair(rng):
    openings = opening_bank(6, plies=4, count=30, seed=0)
    players = [Lowest("a"), Highest("b"), Middle("c")]  # deterministic, so every match is reproducible
    m = crossplay_matrix(players, openings, rng)
    assert m.shape == (3, 3) and np.isnan(np.diag(m)).all()
    for i in range(3):
        for j in range(3):
            if i != j:
                assert m[i, j] == play_match(players[i], players[j], openings, rng).score
    assert len({m[0, 1], m[0, 2], m[1, 2]}) > 1  # the three players really differ


def test_crossplay_matrix_plays_each_pair_once_and_mirrors_it(monkeypatch, rng):
    """One match per unordered pair; the other cell is the same games from the other side, so the
    two add to 1 even with a random player (whose rematch would differ)."""
    openings = opening_bank(6, plies=4, count=30, seed=0)
    calls = []
    real = evaluate.play_match

    def spy(p1, p2, ops, r):
        calls.append((p1.name, p2.name))
        return real(p1, p2, ops, r)

    monkeypatch.setattr(evaluate, "play_match", spy)
    players = [Lowest("a"), Highest("b"), RandomPlayer(), Middle("c")]
    m = crossplay_matrix(players, openings, rng)
    assert calls == [("a", "b"), ("a", "random"), ("a", "c"), ("b", "random"), ("b", "c"), ("random", "c")]
    off = ~np.eye(4, dtype=bool)
    assert (m + m.T)[off] == pytest.approx(1.0, abs=1e-12)
    assert m[2, 0] == pytest.approx(1 - m[0, 2]) and 0 < m[0, 2] < 1


def test_crossplay_matrix_with_fewer_than_two_players(rng):
    openings = opening_bank(4, plies=2, count=None, seed=0)
    assert crossplay_matrix([], openings, rng).shape == (0, 0)
    assert np.isnan(crossplay_matrix([Lowest()], openings, rng)).all()


# --- per-run summary (spec §4.7, T1) --------------------------------------------------------------


def _rows(values, selfplay=None):
    rows = []
    for i, v in enumerate(values):
        row = {"games": 1000 * i, "score_positional": v}
        if i and selfplay is not None:
            row["score_selfplay"] = selfplay[i]
        rows.append(row)
    return rows


def test_summarize_run_numbers():
    #        running max: 0.2  0.5  0.8  0.8  0.85 0.85 0.85
    values = [0.2, 0.5, 0.8, 0.6, 0.85, 0.7, 0.72]
    s = summarize_run(_rows(values))
    assert s["final"] == pytest.approx(np.mean(values))  # fewer than 10 points: all of them
    assert (s["peak"], s["peak_games"]) == (0.85, 4000)
    assert s["max_drawdown"] == pytest.approx(0.15)  # 0.85 → 0.7, after the peak only
    assert s["forgetting_events"] == 2  # 0.6 (< 0.8 − 0.1), then 0.7 and 0.72 (< 0.85 − 0.1) as one event
    assert np.isnan(s["spearman"])  # no self-play scores in these rows


def test_summarize_run_final_is_the_mean_of_the_last_ten_points():
    # Spec §4.7 (decided Nov 27): 10, pinned here rather than read from FINAL_POINTS, so changing
    # the window takes a deliberate edit to this test too. The two zeros catch a window of 11 or 12,
    # and the 0.9 and 0.7 at the end catch a window of 9.
    values = [0.0, 0.0] + [0.5] * 8 + [0.9, 0.7]
    assert summarize_run(_rows(values))["final"] == pytest.approx((0.5 * 8 + 0.9 + 0.7) / 10)


def test_summarize_run_forgetting_threshold_is_strict():
    assert summarize_run(_rows([0.5, 0.9, 0.8]))["forgetting_events"] == 0  # exactly 10 points: not a drop
    assert summarize_run(_rows([0.5, 0.9, 0.79]))["forgetting_events"] == 1


def test_summarize_run_spearman_skips_the_first_selfplay_point_and_flags_constants():
    def rho(values, selfplay):
        return summarize_run(_rows(values, selfplay=[None, *selfplay]))["spearman"]

    values = [0.1, 0.3, 0.5, 0.4, 0.7, 0.6]
    # The first self-play point (the first checkpoint vs the untrained net) is ~0.99 while the
    # metric is at its lowest. Counted, it would pull ρ below 1; it's dropped, so ρ = 1 exactly.
    assert rho(values, [0.99, 0.6, 0.55, 0.7, 0.65]) == pytest.approx(1.0)
    assert rho(values, [0.99, 0.7, 0.75, 0.6, 0.65]) == pytest.approx(-1.0)
    assert np.isnan(rho(values, [0.99, 0.5, 0.5, 0.5, 0.5]))  # constant once the first is dropped
    assert np.isnan(rho(values[:4], [0.99, 0.6, 0.55]))  # only 2 points left


def test_summarize_run_other_keys_and_missing_rows():
    rows = [{"games": 0, "accuracy_4x4": 0.5}, {"games": 1000}, {"games": 2000, "accuracy_4x4": 0.8}]
    assert summarize_run(rows, key="accuracy_4x4")["peak"] == 0.8
    with pytest.raises(ValueError):
        summarize_run(rows, key="endgame_accuracy")


def test_permutation_test_counts_every_split():
    # 8 units split 4/4: C(8, 4) = 70 relabellings.
    labels = np.array([True] * 4 + [False] * 4)
    values = np.arange(8.0)[::-1]  # the first group holds the 4 largest
    gap = lambda mask: values[mask].mean() - values[~mask].mean()
    assert permutation_test(gap, labels) == (4.0, 1, 70)  # only the true split is that extreme
    assert permutation_test(lambda mask: -gap(mask), labels) == (-4.0, 70, 70)  # the wrong direction
    assert permutation_test(lambda mask: 0.5, labels) == (0.5, 70, 70)  # ties count as extreme
    # In floats 0.1 + 0.2 > 0.3 + 0.0, but the split {2, 3} ties with the observed {0, 1}, so it
    # counts, along with {0, 2} (0.4) and {1, 2} (0.5): 4 of the 6.
    tiny = np.array([0.1, 0.2, 0.3, 0.0])
    assert permutation_test(lambda m: tiny[m].sum(), [1, 1, 0, 0])[1:] == (4, 6)


@pytest.mark.parametrize("seed", range(5))
def test_permutation_test_matches_scipy(seed):
    """scipy's exact permutation test (n_resamples=inf enumerates every partition) as an independent
    check, for both of E8's statistics: a difference of group means, and a block mean of a matrix."""
    from scipy import stats

    gen = np.random.default_rng(seed)
    labels = gen.permutation([True] * 4 + [False] * 4)
    values = gen.normal(size=8) + 0.8 * labels
    _, count, total = permutation_test(lambda m: values[m].mean() - values[~m].mean(), labels)
    want = stats.permutation_test(
        (values[labels], values[~labels]), lambda x, y: x.mean() - y.mean(),
        permutation_type="independent", alternative="greater", n_resamples=np.inf, vectorized=False,
    )  # fmt: skip
    assert count / total == pytest.approx(want.pvalue)

    m = gen.random((8, 8))
    m = np.where(np.eye(8, dtype=bool), np.nan, (m + 1 - m.T) / 2)  # cells of a pair add to 1
    m[np.ix_(labels, ~labels)] += 0.1 * seed
    _, count, total = permutation_test(lambda k: m[np.ix_(k, ~k)].mean(), labels)
    idx = np.arange(8)
    want = stats.permutation_test(
        (idx[labels], idx[~labels]), lambda x, y: m[np.ix_(x, y)].mean(),
        permutation_type="independent", alternative="greater", n_resamples=np.inf, vectorized=False,
    )  # fmt: skip
    assert count / total == pytest.approx(want.pvalue)


# --- value calibration (spec §5.3) ---


class ConstantQ(torch.nn.Module):
    """Every action gets the same Q, so greedy play takes the lowest legal square."""

    def __init__(self, n, value):
        super().__init__()
        self.n, self.value = n, value

    def forward(self, x):
        return torch.full((x.shape[0], self.n * self.n + 1), self.value)


def _calibration_one_game_at_a_time(net, n, openings, first, last):
    """The plain version of value_calibration, one game and one forward pass at a time, as the
    exploratory script of Nov 30 did it: (Black's estimate, White's, Black's score, all plies)."""
    black_est, white_est, scores, every = [], [], [], []
    for opening in openings:
        s = E.initial(n)
        for a in opening:
            s, _, _ = E.step(s, a)
        ply, done, est = len(opening), False, {True: [], False: []}
        while not done:
            legal = np.flatnonzero(E.legal_mask(s))
            if legal[0] == n * n:
                a = n * n
            else:
                with torch.no_grad():
                    q = net(torch.from_numpy(E.to_planes(s)[None]))[0].numpy()
                a = int(legal[np.argmax(q[legal])])
                v = (float(q[a]) + 1) / 2
                every.append(v)
                if first <= ply <= last:
                    est[s.black_to_move].append(v)
            s, _, done = E.step(s, a)
            ply += 1
        black = E.outcome(s) if s.black_to_move else -E.outcome(s)
        scores.append((black + 1) / 2)
        if est[True]:
            black_est.append(np.mean(est[True]))
        if est[False]:
            white_est.append(np.mean(est[False]))
    return np.mean(black_est), np.mean(white_est), np.mean(scores), np.mean(every)


def test_random_openings():
    openings = evaluate.random_openings(6, 50, 4, np.random.default_rng(0))
    assert len(openings) == 50 and all(len(o) == 4 for o in openings)
    assert openings == evaluate.random_openings(
        6, 50, 4, np.random.default_rng(0)
    )  # same seed, same openings
    assert len({tuple(o) for o in openings}) > 25  # random, not one line repeated
    for o in openings:
        s, done = E.initial(6), False
        for a in o:
            assert E.legal_mask(s)[a]
            s, _, done = E.step(s, a)
        assert not done
    # 4×4 games are short, so some 11-ply openings end the game (3 of the first 33 with this seed);
    # those are drawn again.
    for o in evaluate.random_openings(4, 30, 11, np.random.default_rng(1)):
        s, done = E.initial(4), False
        for a in o:
            s, _, done = E.step(s, a)
        assert not done


def test_value_calibration_constant_net():
    openings = evaluate.random_openings(6, 20, 4, np.random.default_rng(0))
    c = evaluate.value_calibration(ConstantQ(6, 0.4), 6, openings)
    assert c.black_estimate == pytest.approx(0.7) and c.white_estimate == pytest.approx(0.7)
    assert c.estimate_all_plies == pytest.approx(0.7) and c.games == 20
    want = _calibration_one_game_at_a_time(ConstantQ(6, 0.4), 6, openings, *evaluate.CALIBRATION_PLIES)
    assert c.black_score == pytest.approx(want[2])
    assert 0 < c.black_score < 1 and c.black_score_se > 0


def test_value_calibration_matches_one_game_at_a_time():
    """Batching every game into one forward pass a ply must not change a single choice: a random net
    has a different Q in every position, so a mixed-up row would show."""
    torch.manual_seed(0)
    net = QNet(6, channels=8, layers=1).eval()
    openings = evaluate.random_openings(6, 40, 4, np.random.default_rng(2))
    for plies in (evaluate.CALIBRATION_PLIES, (6, 9)):
        c = evaluate.value_calibration(net, 6, openings, plies)
        want = _calibration_one_game_at_a_time(net, 6, openings, *plies)
        got = (c.black_estimate, c.white_estimate, c.black_score, c.estimate_all_plies)
        assert got == pytest.approx(want, abs=1e-6)
