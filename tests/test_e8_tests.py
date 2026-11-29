"""scripts/e8_tests.py: E8's pre-registered tests (spec §4.8). Fake runs with E8's schedule (1M games,
an eval point every 20k), made-up greedy scores and cross-play matrices whose answers are known, and
the refusals that keep it from running on a partial experiment."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_rl import nets, rundir
from othello_rl.config import Config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e8_tests", ROOT / "scripts" / "e8_tests.py")
script = importlib.util.module_from_spec(_spec)
sys.modules["e8_tests"] = script
_spec.loader.exec_module(script)

GAMES = 1_000_000
EVERY = 20_000
# The pre-registered windows, written out here rather than taken from the script, so a change
# there fails these tests instead of moving the made-up data along with it.
EARLY = (40_000, 60_000, 80_000, 100_000)
LATE = (820_000, 840_000, 860_000, 880_000, 900_000, 920_000, 940_000, 960_000, 980_000, 1_000_000)
CONDS = [(t, s, seed) for t in ("env", "negamax") for s in ("naive", "pool") for seed in (0, 1)]


def _scores(early: float, late: float) -> dict[int, float]:
    """A log's score_greedy: early + 0, .01, .02, .03 at 40k-100k (mean early + .015), late + 0 ...
    .09 over the last 10 (mean late + .045), and 0.5 everywhere else, which would show in the means
    if a window took in a wrong eval point."""
    scores = {g: 0.5 for g in range(0, GAMES + 1, EVERY)}
    scores.update({g: early + 0.01 * i for i, g in enumerate(EARLY)})
    scores.update({g: late + 0.01 * i for i, g in enumerate(LATE)})
    return scores


def _make_run(root, target, sampling, seed, early=0.9, late=0.7, last=GAMES):
    cfg = Config(
        exp="e8", board=4, channels=4, layers=1, games=GAMES, eval_every=EVERY, target=target,
        sampling=sampling, seed=seed, openings="data/openings_4x4.json", solver_table=None,
        runs_root=str(root),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    for g in [0, *range(last - 4 * EVERY, last + 1, EVERY)]:  # the untrained net and the last five
        torch.manual_seed(1000 * CONDS.index((target, sampling, seed)) + g // EVERY)
        nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
    with rundir.JsonlLogger(run / rundir.LOG_FILE) as log:
        for g, s in _scores(early, late).items():
            if g <= last:
                log.log({"games": g, "score_greedy": s})
    return run


def _write_finals(root, start, bank):
    """crossplay_finals.json as scripts/crossplay.py writes it (so it counts as up to date), with
    made-up matrices instead of played games."""
    crossplay = script._crossplay_module()
    [job], _ = crossplay.plan(root, "e8", ["across"], crossplay.CHECKPOINTS, force=False)
    result = {
        "format": crossplay.FORMAT, "kind": "across", "players": job.players, "score": bank.tolist(),
        "openings": job.openings(), "start": {"players": job.start_players, "score": start.tolist()},
    }  # fmt: skip
    job.out.write_text(json.dumps(result))


def _pair_matrix(gen, n_beats_a=0.0):
    """8×8, NaN diagonal, the two cells of each pair adding to 1; N's cells against A raised by
    n_beats_a (and A's against N lowered to match). Runs in find_runs order: env first."""
    m = gen.random((8, 8))
    m = (m + 1 - m.T) / 2
    is_n = np.arange(8) >= 4
    m[np.ix_(is_n, ~is_n)] += n_beats_a
    m[np.ix_(~is_n, is_n)] -= n_beats_a
    return np.where(np.eye(8, dtype=bool), np.nan, m)


@pytest.fixture
def exp(tmp_path):
    """E8's 8 finished runs. The A runs drop by ~0.25 vs greedy, the N runs by ~0.05."""
    root = tmp_path / "runs"
    drops = {"env": 0.25, "negamax": 0.05}
    runs = []
    for i, (t, s, seed) in enumerate(CONDS):
        early = 0.85 + 0.01 * i
        runs.append(_make_run(root, t, s, seed, early=early, late=early - drops[t] - 0.001 * i))
    return root, runs


def _main(root, tmp_path):
    script.main(["--exp", "e8", "--runs-root", str(root), "--tables", str(tmp_path / "tables")])


def test_the_tests_on_a_known_answer(exp, tmp_path, capsys):
    root, _ = exp
    gen = np.random.default_rng(0)
    start = _pair_matrix(gen, n_beats_a=0.3)  # N's cells vs A raised far beyond any other split's
    bank = np.where(np.eye(8, dtype=bool), np.nan, 0.5)  # all even
    _write_finals(root, start, bank)
    _main(root, tmp_path)
    out = capsys.readouterr().out
    result = json.loads((tmp_path / "tables" / "e8" / "e8_tests.json").read_text())

    # Q1: the 16 N-vs-A cells' mean; only the true split puts every raised cell on N's side.
    q1 = result["q1_start"]
    assert q1["statistic"] == pytest.approx(start[4:, :4].mean())
    assert (q1["count"], q1["splits"], q1["passes"]) == (1, 70, True)
    assert result["q1_bank"] == {"statistic": 0.5, "count": 70, "splits": 70, "p": 1.0, "passes": False}

    # Q2: drops from exactly the pre-registered windows (the made-up offsets average .015 and .045).
    per_run = {r["run"]: r for r in result["per_run"]}
    for i, (t, s, seed) in enumerate(CONDS):
        early = 0.85 + 0.01 * i
        late = early - {"env": 0.25, "negamax": 0.05}[t] - 0.001 * i
        r = per_run[f"{t}-{s}/seed{seed}"]
        assert r["early"] == pytest.approx(early + 0.015) and r["late"] == pytest.approx(late + 0.045)
        assert r["drop"] == pytest.approx(r["early"] - r["late"])
        others = slice(4, 8) if t == "env" else slice(0, 4)
        assert r["start_vs_other"] == pytest.approx(np.mean(start[i, others]))
        assert r["bank_vs_other"] == 0.5
    drops = np.array([per_run[f"{t}-{s}/seed{seed}"]["drop"] for t, s, seed in CONDS])
    q2 = result["q2_drop"]
    assert q2["statistic"] == pytest.approx(drops[:4].mean() - drops[4:].mean())
    assert (q2["count"], q2["passes"]) == (1, True)  # every A run drops more than every N run
    assert result["greedy"]["N"]["drop"] == pytest.approx(drops[4:].mean())
    assert result["start_checkpoints"] == 5 and "commit" in result

    text = (tmp_path / "tables" / "e8" / "e8_tests.txt").read_text()
    assert text in out
    assert "Q1 (primary)    from the start: N's mean score vs A = " in text
    assert "p = 1/70 = 0.014, meets the bar (p <= 3/70)" in text
    assert "p = 70/70 = 1.000, does not meet the bar" in text
    assert len([line for line in text.splitlines() if "/seed" in line]) == 8


def test_the_predicted_direction_only(exp, tmp_path):
    """One-sided: N far behind A from the start is as extreme as possible the wrong way, p = 1."""
    root, _ = exp
    gen = np.random.default_rng(1)
    _write_finals(root, _pair_matrix(gen, n_beats_a=-0.3), _pair_matrix(gen))
    _main(root, tmp_path)
    result = json.loads((tmp_path / "tables" / "e8" / "e8_tests.json").read_text())
    assert (result["q1_start"]["count"], result["q1_start"]["passes"]) == (70, False)


def test_refuses_before_every_run_has_finished(tmp_path):
    """And it says so before reading any score: here every log is unreadable."""
    root = tmp_path / "runs"
    runs = [_make_run(root, t, s, seed, last=500_000 if (t, s, seed) == ("negamax", "pool", 1) else GAMES)
            for t, s, seed in CONDS]  # fmt: skip
    for run in runs:
        (run / rundir.LOG_FILE).write_text("not json\n")
    with pytest.raises(SystemExit, match=r"not ready: 1 of 8 runs unfinished \(negamax-pool/seed1\)"):
        _main(root, tmp_path)
    assert not (tmp_path / "tables").exists()


def test_refuses_without_a_current_across_matrix(exp, tmp_path):
    root, runs = exp
    with pytest.raises(SystemExit, match="crossplay_finals.json is missing or out of date: make crossplay"):
        _main(root, tmp_path)
    gen = np.random.default_rng(2)
    _write_finals(root, _pair_matrix(gen), _pair_matrix(gen))
    _main(root, tmp_path)  # current now

    cfg = rundir.load_run_config(runs[5])  # a retrained final checkpoint makes it stale again
    nets.save_checkpoint(rundir.checkpoint_path(runs[5], GAMES), nets.build_net(cfg))
    with pytest.raises(SystemExit, match="out of date"):
        _main(root, tmp_path)


def test_refuses_without_four_runs_of_each_target(tmp_path):
    root = tmp_path / "runs"
    for t, s, seed in CONDS[:-1]:
        _make_run(root, t, s, seed)
    with pytest.raises(SystemExit, match="needs 4 env and 4 negamax runs, found 4 env, 3 negamax"):
        _main(root, tmp_path)


def test_greedy_levels_uses_exactly_the_pre_registered_points():
    rows = [{"games": g, "score_greedy": s} for g, s in _scores(0.9, 0.6).items()]
    assert script.greedy_levels(rows) == pytest.approx((0.915, 0.645))
    assert script.greedy_levels([*rows, {"games": 500, "loss": 0.1}]) == pytest.approx((0.915, 0.645))
    with pytest.raises(ValueError, match=r"no score_greedy at games \[60000\]"):
        script.greedy_levels([r for r in rows if r["games"] != 60_000])
    with pytest.raises(ValueError, match="not 820k-1M as pre-registered"):
        script.greedy_levels([*rows, {"games": GAMES + EVERY, "score_greedy": 0.5}])


def test_the_statistics():
    m = np.arange(16.0).reshape(4, 4)
    mask = np.array([True, False, True, False])
    assert script.cross_target_mean(m)(mask) == np.mean([1, 3, 9, 11])  # rows 0, 2 against columns 1, 3
    drops = np.array([0.1, 0.3, 0.0, 0.2])
    assert script.drop_gap(drops)(mask) == pytest.approx(0.25 - 0.05)  # A (unmasked) minus N (masked)
