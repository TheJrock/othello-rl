"""scripts/analyze.py on synthetic logs: curves, figures, and the T1 table (spec §4.9)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from othello_rl.evaluate import block_means

_spec = importlib.util.spec_from_file_location(
    "analyze", Path(__file__).resolve().parents[1] / "scripts" / "analyze.py"
)
analyze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyze)


def _log(points, level, seed, endgame=True):
    """A run whose metrics rise to `level`, with a little seed-specific noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(points):
        x = level * (1 - np.exp(-i / 3)) + 0.01 * rng.standard_normal()
        row = {
            "games": 1000 * i,
            "accuracy_4x4": x,
            "score_positional": x,
            "score_random": x,
            "score_greedy": x,
        }
        if endgame:
            row["endgame_accuracy"] = x
        if i:
            row["score_selfplay"] = 0.5 + 0.01 * rng.standard_normal()
        rows.append(row)
    return rows


@pytest.fixture
def logs():
    """Pool better than naive by 0.10 under env and by 0.02 under negamax; one env-pool seed is
    still running (5 of 8 eval points)."""
    level = {
        ("env", "naive"): 0.6,
        ("env", "pool"): 0.7,
        ("negamax", "naive"): 0.7,
        ("negamax", "pool"): 0.72,
    }
    out = {cond: [_log(8, lv, seed) for seed in range(3)] for cond, lv in level.items()}
    out[("env", "pool")][2] = out[("env", "pool")][2][:5]
    return out


def test_curve_uses_points_every_seed_has(logs):
    games, y = analyze.curve(logs[("env", "pool")], "score_positional")
    assert list(games) == [0, 1000, 2000, 3000, 4000]  # the running seed shortens the curve
    assert y.shape == (3, 5)
    games, _ = analyze.curve(logs[("env", "pool")], "score_selfplay")
    assert games[0] == 1000  # no self-play score at game 0


def test_figures_are_written(logs, tmp_path):
    analyze.fig_accuracy_4x4(logs, tmp_path)
    analyze.fig_scores_6x6(logs, tmp_path)
    analyze.fig_selfplay_vs_external(logs, tmp_path, 6)
    analyze.fig_endgame_6x6(logs, tmp_path)
    for name in ("f1_accuracy", "f2_scores", "f2_scores_appendix", "f3_selfplay_vs_external", "f5_endgame"):
        assert (tmp_path / f"{name}.pdf").stat().st_size > 1000


def test_redrawing_the_same_data_gives_the_same_bytes(logs, tmp_path):
    # Committed figures must only show up in `git status` when their content changes (no timestamp).
    first = tmp_path / "f5_endgame.pdf"
    analyze.fig_endgame_6x6(logs, tmp_path)
    before = first.read_bytes()
    analyze.fig_endgame_6x6(logs, tmp_path)
    assert first.read_bytes() == before
    assert b"/CreationDate" not in before  # the timestamp would differ on any later redraw


def test_missing_metric_is_a_skip_not_a_crash(tmp_path):
    no_endgame = {("env", "naive"): [_log(4, 0.5, 0, endgame=False)]}
    with pytest.raises(analyze.Skip):
        analyze.fig_endgame_6x6(no_endgame, tmp_path)


def test_t1_gaps_and_h4(logs, tmp_path):
    rows = {label: cells for _, label, cells in analyze.t1_rows(analyze.summaries(logs, "score_positional"))}
    final = [c for c, _, _ in analyze.T1_COLUMNS].index("final")
    env_gap, se = rows["pool - naive (env)"][final]
    neg_gap, _ = rows["pool - naive (negamax)"][final]
    # Every run is cut at 4,000 games (the running seed), so "final" is eval points 0-4 everywhere
    # (all of them, since that's fewer than 10). Without the cut, the finished seeds would use 0-7.
    rise = np.mean([1 - np.exp(-i / 3) for i in range(5)])
    assert env_gap == pytest.approx(0.10 * rise, abs=0.015) and se > 0
    assert neg_gap == pytest.approx(0.02 * rise, abs=0.015)
    assert rows["H4: env gap - negamax gap"][final][0] == pytest.approx(env_gap - neg_gap)
    # The target effect: negamax − env under each sampler (levels 0.7 − 0.6 naive, 0.72 − 0.7 pool).
    naive_gap, naive_se = rows["negamax - env (naive)"][final]
    pool_gap, _ = rows["negamax - env (pool)"][final]
    assert naive_gap == pytest.approx(0.10 * rise, abs=0.015) and naive_se > 0
    assert pool_gap == pytest.approx(0.02 * rise, abs=0.015)
    # The same interaction from either factor's gaps (H4 is written with the sampler's).
    assert pool_gap - naive_gap == pytest.approx(neg_gap - env_gap)
    labels = list(rows)
    assert (
        labels.index("pool - naive (negamax)")
        < labels.index("negamax - env (naive)")
        < labels.index("H4: env gap - negamax gap")
    )


def _header(tex):
    """A generated table's column headers."""
    line = next(line for line in tex.splitlines() if line.startswith(" & "))
    return [h.strip() for h in line.removesuffix(r"\\").split("&")[1:]]


def test_t1_files(logs, tmp_path):
    analyze.table_summary(logs, tmp_path / "t1", "score_positional")
    main = (tmp_path / "t1" / "t1_summary.tex").read_text()
    stability = (tmp_path / "t1" / "t1_stability.tex").read_text()
    for tex in (main, stability):
        assert tex.startswith(r"\begin{threeparttable}") and tex.rstrip().endswith(r"\end{threeparttable}")
        assert r"\end{tabular}" in tex and r"\begin{tablenotes}" in tex  # notes below, wrapping
        assert r"\envT{}-\poolS{}" in tex and r"H4: \envT{} gap" in tex
        assert tex.count(r"\\") == 1 + 4 + 5  # header, 4 conditions, 2 sampler gaps, 2 target gaps, H4
        assert r"\negT{}$-$\envT{}, \naiveS{}" in tex
        assert "cut at 4,000 games" in tex  # says so when a running seed shortens every run
    # The report's main table and its appendix table: between them, every T1 column once.
    assert _header(main) == ["Final", r"Spearman $\rho$"] and r"\begin{tabular}{lcc}" in main
    assert _header(stability) == ["Peak", "Max drawdown", "Forgetting events"]
    assert "Max drawdown: the peak minus" in stability and "Final: mean of the last 10" in main
    assert sorted(_header(main) + _header(stability)) == sorted(h for _, h, _ in analyze.T1_COLUMNS)
    assert (tmp_path / "t1" / "t1_summary.txt").exists()


def _start(values):
    """crossplay_start_scores' shape: start-position scores by condition, 5 checkpoints a run."""
    return {cond: np.array(v) for cond, v in values.items()}, 5


START_VALUES = {
    ("env", "naive"): [0.40, 0.45, 0.35],
    ("env", "pool"): [0.42, 0.38, 0.40],
    ("negamax", "naive"): [0.55, 0.50, 0.60],
    ("negamax", "pool"): [0.70, 0.60, 0.65],
}


def _txt_row(path, label):
    return next(line for line in path.read_text().splitlines() if line.startswith(label + " "))


def test_t1_from_start_column(logs, tmp_path, capsys):
    analyze.table_summary(logs, tmp_path, "score_positional", _start(START_VALUES))
    txt, tex = tmp_path / "t1_summary.txt", (tmp_path / "t1_summary.tex").read_text()
    assert txt.read_text().splitlines()[1].rstrip().endswith("From start")
    assert _header(tex) == ["Final", r"Spearman $\rho$", "From start"] and r"\begin{tabular}{lccc}" in tex
    assert "From start" not in (tmp_path / "t1_stability.tex").read_text()  # main-text table only
    row = next(line for line in tex.splitlines() if line.startswith(r"\envT{}-\naiveS{} &"))
    mean, sd = np.mean(START_VALUES[("env", "naive")]), np.std(START_VALUES[("env", "naive")], ddof=1)
    assert row.endswith(rf"& ${mean:.3f} \pm {sd:.3f}$ \\")  # the start value, under its header
    assert txt.read_text().splitlines()[1].split()[-2:] == ["From", "start"]  # the txt keeps every column
    assert "each run's last 5 checkpoints" in txt.read_text() and r"\emph{From start}" in tex
    # Its own numbers in the last column: mean ± sd over seeds, pool − naive ± SE, H4.
    env_naive, env_pool = np.array(START_VALUES[("env", "naive")]), np.array(START_VALUES[("env", "pool")])
    assert _txt_row(txt, "env-naive").endswith(f"{env_naive.mean():.3f} ± {env_naive.std(ddof=1):.3f}")
    gap, se = analyze._gap(env_pool, env_naive)
    assert _txt_row(txt, "pool - naive (env)").endswith(f"{gap:+.3f} ± {se:.3f}")
    neg_gap, neg_se = analyze._gap(*(np.array(START_VALUES[("negamax", s)]) for s in ("pool", "naive")))
    h4 = f"{gap - neg_gap:+.3f} ± {np.hypot(se, neg_se):.3f}"
    assert _txt_row(txt, "H4: env gap - negamax gap").endswith(h4)
    # The other columns are untouched.
    analyze.table_summary(logs, tmp_path / "plain", "score_positional")
    plain = (tmp_path / "plain" / "t1_summary.txt").read_text().splitlines()
    with_start = txt.read_text().splitlines()
    for a, b in zip(plain[2:], with_start[2:], strict=True):
        assert b.startswith(a)

    # A cross-play file that doesn't cover these runs (a seed short): the column is left out.
    short = {**START_VALUES, ("env", "pool"): [0.42, 0.38]}
    analyze.table_summary(logs, tmp_path / "short", "score_positional", _start(short))
    assert "From start" not in (tmp_path / "short" / "t1_summary.txt").read_text()
    assert "From start left out" in capsys.readouterr().out


def test_crossplay_start_scores(crossplay_runs, tmp_path):
    root, *_ = crossplay_runs
    scores, levels = analyze.crossplay_start_scores("t", root)
    result = json.loads((root / "t" / "crossplay_finals.json").read_text())
    vs_others = analyze.finals_measures(result)[1]["vs_others"]
    runs = [p["run"] for p in result["players"]]
    assert levels == 3 and sorted(scores) == sorted(START_VALUES)
    for (target, sampling), values in scores.items():
        expected = [vs_others[runs.index(f"{target}-{sampling}/seed{k}")] for k in (0, 1)]  # seed order
        np.testing.assert_array_equal(values, expected)
    assert analyze.crossplay_start_scores("t", tmp_path) is None  # no file
    del result["start"]
    (root / "t" / "crossplay_finals.json").write_text(json.dumps(result))
    assert analyze.crossplay_start_scores("t", root) is None  # a file from before the start matrix


def test_one_seed_has_no_spread(tmp_path):
    one = {("env", "naive"): [_log(6, 0.5, 0)], ("env", "pool"): [_log(6, 0.6, 1)]}
    rows = analyze.t1_rows(analyze.summaries(one, "score_positional"))
    for kind, _, cells in rows:
        assert all(np.isnan(spread) for _, spread in cells)  # no std or SE from a single seed


# --- F4: cross-play (scripts/crossplay.py's files) ------------------------------------------------


def _crossplay_file(path, players, score, kind="within", **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "config.yaml").touch()  # rundir.find_runs only needs it to exist
    path.write_text(json.dumps({"kind": kind, "players": players, "score": score, **extra}))


def _antisymmetric(k, rng):
    m = rng.uniform(0.3, 0.7, (k, k))
    m = np.triu(m, 1) + np.tril(1 - m.T, -1)
    np.fill_diagonal(m, np.nan)
    return m


def _json(m):
    return [[None if np.isnan(x) else float(x) for x in row] for row in m]


@pytest.fixture
def crossplay_runs(tmp_path):
    """Two seeds of each condition, 4 checkpoints each, plus an across-run file of all 8 finals with
    a start-position matrix over each run's last 3 checkpoints."""
    rng = np.random.default_rng(0)
    root = tmp_path / "runs"
    games = [1000, 2000, 3000, 4000]
    within = {}
    for target in ("env", "negamax"):
        for sampling in ("naive", "pool"):
            for seed in (0, 1):
                m = _antisymmetric(4, rng)
                run = f"{target}-{sampling}/seed{seed}"
                players = [{"run": run, "games": g} for g in games]
                _crossplay_file(root / "t" / run / "crossplay.json", players, _json(m))
                within[(target, sampling, seed)] = m
    runs = [f"{t}-{s}/seed{k}" for t in ("env", "negamax") for s in ("naive", "pool") for k in (0, 1)]
    finals = _antisymmetric(len(runs), rng)
    start = np.round(_antisymmetric(len(runs), rng) * 6) / 6  # 6 games a pair
    _crossplay_file(
        root / "t" / "crossplay_finals.json",
        [{"run": r, "games": 4000} for r in runs],
        _json(finals),
        "across",
        games_per_pair=24,
        start={
            "players": [[{"run": r, "games": g} for r in runs] for g in (2000, 3000, 4000)],
            "score": _json(start),
            "games_per_pair": 6,
        },
    )
    return root, games, within, finals, start


def test_crossplay_mean_and_final_rows(crossplay_runs):
    root, games, within, *_ = crossplay_runs
    results = analyze.load_crossplay("t", root)
    assert sorted(results) == [("env", "naive"), ("env", "pool"), ("negamax", "naive"), ("negamax", "pool")]
    g, stack = analyze.crossplay_mean(results[("env", "pool")])
    assert list(g) == games and stack.shape == (2, 4, 4)
    np.testing.assert_array_equal(
        stack.mean(axis=0), (within[("env", "pool", 0)] + within[("env", "pool", 1)]) / 2
    )
    rows = analyze.final_vs_earlier(g, stack)  # the final checkpoint's score, not the earlier one's
    assert [r["games"] for r in rows[1]] == games[:-1]
    assert [r["final_vs"] for r in rows[1]] == list(within[("env", "pool", 1)][-1, :-1])


def test_crossplay_mean_refuses_mismatched_checkpoints():
    a = {"players": [{"games": 1}, {"games": 2}], "score": [[None, 0.5], [0.5, None]]}
    b = {"players": [{"games": 1}, {"games": 3}], "score": [[None, 0.5], [0.5, None]]}
    with pytest.raises(ValueError, match="different checkpoints"):
        analyze.crossplay_mean([a, b])


def test_crossplay_figures_are_written(crossplay_runs, tmp_path):
    root, *_ = crossplay_runs
    analyze.fig_crossplay("t", root, tmp_path)
    analyze.fig_crossplay_finals("t", root, tmp_path)
    for name in ("f4_crossplay", "f4_final_vs_earlier", "f4_finals"):
        pdf = (tmp_path / f"{name}.pdf").read_bytes()
        assert len(pdf) > 1000 and b"/CreationDate" not in pdf


def test_finals_measures_bank_then_start(crossplay_runs):
    root, _, _, finals, start = crossplay_runs
    result = json.loads((root / "t" / "crossplay_finals.json").read_text())
    bank, from_start = analyze.finals_measures(result)
    assert bank["title"] == "From the opening bank: final checkpoints, 24 games a pair"
    assert from_start["title"] == "From the starting position: each run's last 3 checkpoints, 6 games a pair"
    groups = [r.split("/")[0] for r in (p["run"] for p in result["players"])]
    for measure, m in ((bank, finals), (from_start, start)):
        np.testing.assert_array_equal(measure["m"], m)
        names, blocks = block_means(m, groups)
        assert measure["names"] == names and measure["groups"] == groups
        np.testing.assert_array_equal(measure["blocks"], blocks)
        # each run against every run of the other three conditions: 6 of the other 7 runs here
        i = 5
        others = [j for j in range(8) if groups[j] != groups[i]]
        assert measure["vs_others"][i] == pytest.approx(np.mean(m[i, others]))

    lo, hi = analyze._dots_ylim([bank, from_start])  # one range for every row's dots, and even
    every = np.concatenate([bank["vs_others"], from_start["vs_others"], [0.5]])
    assert lo < every.min() and hi > every.max() and hi - lo < 1.2 * (every.max() - every.min())
    assert analyze._dots_ylim([{"vs_others": np.array([0.6, 0.7])}])[0] < 0.5  # even stays in view

    del result["start"]  # a file from before the start matrix: the bank row alone
    assert [m["title"] for m in analyze.finals_measures(result)] == [bank["title"]]


def test_crossplay_figures_skip_without_files(tmp_path):
    with pytest.raises(analyze.Skip, match="make crossplay"):
        analyze.fig_crossplay("t", tmp_path, tmp_path)
    with pytest.raises(analyze.Skip, match="make crossplay"):
        analyze.fig_crossplay_finals("t", tmp_path, tmp_path)


def test_colour_scale_is_symmetric_and_rounded_up():
    assert analyze._vlim(np.array([[np.nan, 0.81], [0.19, np.nan]])) == pytest.approx(0.35)  # 0.31 up
    assert analyze._vlim(np.array([[0.5, 0.5]])) == pytest.approx(0.05)  # never narrower than ±0.05
    assert analyze._vlim(np.array([[0.2, 0.6]])) == pytest.approx(0.30)  # exactly on a step stays there
    assert analyze._cond_name(("negamax", "pool")) == analyze._cond_name("negamax-pool") == "N-pool"


# --- checkpoint regret (F7, F8) ------------------------------------------------------------------

P = 240  # positions in the fake regret files: empties 2..7 (40 each), disc differential -5..4 (4 each)


def _regret_file(root, cond, seed, rng, board=4, true=True):
    from othello_rl import regret
    from othello_rl.config import Config

    run = root / "t" / cond / f"seed{seed}"
    run.mkdir(parents=True)
    Config(board=board).save(run / "config.yaml")
    arrays = {
        "v_tt": rng.integers(-1, 2, P).astype(np.int8),
        "self_names": [f"self@g{g}" for g in (1000, 2000, 3000)],
        "self_R": rng.integers(-2, 3, (3, P)).astype(np.int8),
        "heldout_names": ["random", "greedy", "positional", "x-y/seed0@g3000", "x-y/seed1@g3000"],
        "heldout_R": rng.integers(-2, 3, (5, P)).astype(np.int8),
        "empties": np.repeat(np.arange(2, 8), 40).astype(np.int8),
        "disc_diff": np.tile(np.arange(-5, 5), 24).astype(np.int8),
    }
    if true:
        arrays["true"] = rng.integers(-1, 3, P).astype(np.int8)
    regret.save_regret_file(run / "regret.npz", arrays, {"format": 1})
    return arrays


@pytest.fixture
def regret_runs(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "runs"
    files = {
        (t, s, k): _regret_file(root, f"{t}-{s}", k, rng)
        for t in ("env", "negamax")
        for s in ("naive", "pool")
        for k in (0, 1)
    }
    return root, files


def test_self_regret_rows(regret_runs):
    root, files = regret_runs
    results = analyze.load_regret("t", root)
    assert sorted(results) == [("env", "naive"), ("env", "pool"), ("negamax", "naive"), ("negamax", "pool")]
    rows = analyze.self_regret_rows(results[("negamax", "pool")])
    assert [r["games"] for r in rows[1]] == [1000, 2000, 3000]
    expected = (files[("negamax", "pool", 1)]["self_R"] > 0).mean(axis=1)
    assert [r["self_positive"] for r in rows[1]] == pytest.approx(list(expected))


def test_pooled_grid(regret_runs):
    from othello_rl import regret

    root, files = regret_runs
    results = [r for runs in analyze.load_regret("t", root).values() for r in runs]
    grid, e_edges, d_edges = analyze.pooled_grid(results, board=4)
    assert list(e_edges) == [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]  # one row per empties count on 4×4
    assert list(d_edges) == [-6.5, -4.5, -2.5, -0.5, 1.5, 3.5, 5.5]  # 2 wide: one of each parity per bin
    a = next(iter(files.values()))
    best = np.mean([f["heldout_R"].max(axis=0) for f in files.values()], axis=0)
    expected, counts = regret.regret_grid(a["empties"], a["disc_diff"], best, e_edges, d_edges)
    expected[counts < analyze.GRID_MIN_POSITIONS] = np.nan  # the edge bins hold one value, 4 positions
    np.testing.assert_array_equal(grid, expected)
    assert np.isnan(grid[:, 0]).all() and not np.isnan(grid[:, 1:-1]).any()

    other = {**results[1][0], "empties": results[1][0]["empties"][::-1]}
    with pytest.raises(ValueError, match="different positions"):
        analyze.pooled_grid([results[0], (other, {})], board=4)


def test_recovery_curves(regret_runs):
    from othello_rl import regret

    root, _ = regret_runs
    results = [r for runs in analyze.load_regret("t", root).values() for r in runs]
    curves = analyze.recovery_curves(results)
    assert list(curves) == ["self-history", "held-out checkpoints", "heuristics"]
    assert [list(curves[n][0]) for n in curves] == [[1, 2, 3], [1, 2], [3]]
    arrays = results[0][0]
    lost = arrays["true"] > 0
    np.testing.assert_allclose(
        curves["self-history"][1][0], regret.recovery(arrays["self_R"], lost, [1, 2, 3])
    )
    np.testing.assert_allclose(
        curves["held-out checkpoints"][1][0], regret.recovery(arrays["heldout_R"][3:], lost, [1, 2])
    )
    np.testing.assert_allclose(
        curves["heuristics"][1][0], regret.recovery(arrays["heldout_R"][:3], lost, [3])
    )


def test_regret_figures(regret_runs, tmp_path):
    root, _ = regret_runs
    analyze.fig_regret("t", root, tmp_path)
    analyze.fig_true_vs_checkpoint_regret("t", root, tmp_path)
    for name in ("f7_regret", "f8_true_vs_checkpoint_regret"):
        pdf = (tmp_path / f"{name}.pdf").read_bytes()
        assert len(pdf) > 1000 and b"/CreationDate" not in pdf


def test_regret_figures_skip_without_files(tmp_path):
    with pytest.raises(analyze.Skip, match="make regret"):
        analyze.fig_regret("t", tmp_path, tmp_path)
    rng = np.random.default_rng(0)
    _regret_file(tmp_path / "runs", "env-naive", 0, rng, board=6, true=False)  # 6×6: no true regret
    with pytest.raises(analyze.Skip, match="4×4 only"):
        analyze.fig_true_vs_checkpoint_regret("t", tmp_path / "runs", tmp_path)


def test_regret_figure_with_a_blank_grid(regret_runs, tmp_path, monkeypatch):
    root, _ = regret_runs
    monkeypatch.setattr(analyze, "GRID_MIN_POSITIONS", 10**6)  # every cell too sparse to show
    analyze.fig_regret("t", root, tmp_path)
    assert (tmp_path / "f7_regret.pdf").exists()


def _perfect_play_json(path):
    """A small tables/<exp>/perfect_play.json: two seeds of each condition, three checkpoints each."""
    rng = np.random.default_rng(0)
    runs = {}
    for cond in ("env-naive", "env-pool", "negamax-naive", "negamax-pool"):
        for seed in ("seed0", "seed1"):
            positions = [{"move": m, "max_q": float(rng.uniform(-1, 1))} for m in range(1, 61)]
            curve = [{"games": g, "matches": int(rng.integers(10, 30))} for g in (0, 500_000, 1_000_000)]
            runs[f"{cond}/{seed}"] = {"curve": curve, "final": {"positions": positions}}
    path.mkdir(parents=True, exist_ok=True)
    (path / "perfect_play.json").write_text(json.dumps({"runs": runs, "random_baseline": {"matches": 11.6}}))


def test_perfect_play_figures(tmp_path):
    tables, figs = tmp_path / "tables", tmp_path / "figs"
    figs.mkdir()
    with pytest.raises(analyze.Skip):  # before `make perfect-play`
        analyze.fig_perfect_line(tables, figs)
    _perfect_play_json(tables)
    analyze.fig_perfect_line(tables, figs)
    analyze.fig_perfect_agreement(tables, figs)
    for name in ("f11_perfect_line", "f12_perfect_agreement"):
        assert (figs / f"{name}.pdf").stat().st_size > 1000
    logs = analyze._by_condition(
        json.loads((tables / "perfect_play.json").read_text()), lambda run: run["curve"]
    )
    assert sorted(logs) == [("env", "naive"), ("env", "pool"), ("negamax", "naive"), ("negamax", "pool")]
    assert all(len(seeds) == 2 for seeds in logs.values())


def test_lievaart_curve_figure(tmp_path):
    """F13 (added Dec 14): skipped before `make lievaart-curve`; one panel per agent otherwise, and a
    copy's line starts from the final checkpoint's score."""
    tables, figs = tmp_path / "tables", tmp_path / "figs"
    figs.mkdir()
    with pytest.raises(analyze.Skip):
        analyze.fig_lievaart_curve(tables, figs)
    tables.mkdir()

    def bank(score: float) -> dict:
        return {"score": score, "ci95": [score - 0.05, score + 0.05]}

    agents = ("August (A: env-pool/seed0)", "Nash (N: negamax-naive/seed1)")
    checkpoints = [
        {"agent": a, "games_trained": g, "bank": bank(0.1 + g / 2e6)}
        for a in agents
        for g in (0, 500_000, 1_000_000)
    ]
    nightly = [
        {"agent": a, "arm": arm, "night": n, "games_trained": 1_000_000 + 100_000 * n, "bank": bank(0.6)}
        for a in agents
        for arm in ("visitor", "control")
        for n in (2, 1)  # out of order on purpose
    ]
    (tables / "lievaart_curve.json").write_text(
        json.dumps({"level": 3, "checkpoints": checkpoints, "nightly": nightly})
    )
    drawn = []
    real_plot = analyze.plt.Axes.plot

    def spy(ax, x, y, *args, **kwargs):
        drawn.append((id(ax), kwargs.get("label"), list(x), list(y)))
        return real_plot(ax, x, y, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(analyze.plt.Axes, "plot", spy)
        analyze.fig_lievaart_curve(tables, figs)
    assert (figs / "f13_lievaart_curve.pdf").stat().st_size > 1000
    assert len({panel for panel, *_ in drawn}) == 2 and len(drawn) == 6
    for _, label, x, y in drawn:
        if label and label.startswith("nightly"):
            assert x == [1.0, 1.1, 1.2] and y == [0.6, 0.6, 0.6]  # from the 1M checkpoint, nights in order


def test_endgame_grading_figure(tmp_path):
    """F14 (added Dec 14): skipped before `make endgame-grading`; F13's panels with the mistake rate,
    and the two references drawn as labelled lines."""
    tables, figs = tmp_path / "tables", tmp_path / "figs"
    figs.mkdir()
    with pytest.raises(analyze.Skip):
        analyze.fig_endgame_grading(tables, figs)
    tables.mkdir()
    agents = ("August (A: env-pool/seed0)", "Nash (N: negamax-naive/seed1)")
    checkpoints = [
        {"agent": a, "games_trained": g, "graded": {"mistake_rate": 0.3 - g / 1e7}}
        for a in agents
        for g in (0, 500_000, 1_000_000)
    ]
    nightly = [
        {"agent": a, "arm": arm, "night": 1, "games_trained": 1_100_000, "graded": {"mistake_rate": 0.18}}
        for a in agents
        for arm in ("visitor", "control")
    ]
    refs = {"random": {"mistake_rate": 0.31}, "lievaart": {"mistake_rate": 0.12, "level": 3}}
    data = {"checkpoints": checkpoints, "nightly": nightly, "references": refs}
    (tables / "endgame_grading.json").write_text(json.dumps(data))
    lines, texts = [], []
    real_axhline, real_text = analyze.plt.Axes.axhline, analyze.plt.Axes.text

    def axhline(ax, y=0, *args, **kwargs):
        lines.append(y)
        return real_axhline(ax, y, *args, **kwargs)

    def text(ax, x, y, s, *args, **kwargs):
        texts.append(s)
        return real_text(ax, x, y, s, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(analyze.plt.Axes, "axhline", axhline)
        mp.setattr(analyze.plt.Axes, "text", text)
        analyze.fig_endgame_grading(tables, figs)
    assert (figs / "f14_endgame_grading.pdf").stat().st_size > 1000
    assert sorted(set(lines)) == [0.12, 0.31] and len(lines) == 4  # both references, both panels
    assert texts.count("random legal move") == 2 and texts.count("Lievaart level 3") == 2
