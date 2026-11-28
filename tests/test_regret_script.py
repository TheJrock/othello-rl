"""scripts/regret.py: the E5 runner (spec §4.7). Fake 4×4 runs of randomly initialised nets, a few
dozen positions from the 4×4 eval set, and every number checked against othello_rl.regret run
directly on the same checkpoints."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_rl import evaluate, nets, regret, rundir, solver
from othello_rl.config import Config
from othello_rl.players import NetPlayer

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("regret_script", ROOT / "scripts" / "regret.py")
script = importlib.util.module_from_spec(_spec)
sys.modules["regret_script"] = script
_spec.loader.exec_module(script)

GAMES = 6  # checkpoints at 0..6: self-history g1..g5; every 5th from the end is g6 and g1


def _save(cfg, run, games, seed):
    torch.manual_seed(seed)
    nets.save_checkpoint(rundir.checkpoint_path(run, games), nets.build_net(cfg))


def _make_run(root, target, sampling, salt, last=GAMES, board=4, exp="t"):
    cfg = Config(
        exp=exp, board=board, channels=4, layers=1, games=GAMES, eval_every=1, pool_groups=1,
        target=target, sampling=sampling, openings=f"data/openings_{board}x{board}.json", solver_table=None,
        runs_root=str(root),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    for g in range(last + 1):
        _save(cfg, run, g, 100 * salt + g)
    return run


@pytest.fixture
def exp(tmp_path, table):
    """Three finished 4×4 runs and a file of 40 positions."""
    root = tmp_path / "runs"
    conds = [("env", "naive"), ("env", "pool"), ("negamax", "naive")]
    runs = [_make_run(root, t, s, salt) for salt, (t, s) in enumerate(conds)]
    positions = tmp_path / "positions.json"
    evaluate.save_states(solver.eval_positions_4x4(table)[::200], positions)
    return root, runs, positions


def _main(root, positions, *extra):
    script.main(
        ["--exp", "t", "--runs-root", str(root), "--positions", str(positions), "--jobs", "1", *extra]
    )


def _player(run, games):
    net = nets.load_net(rundir.checkpoint_path(run, games), rundir.load_run_config(run))
    return NetPlayer(net, epsilon=0.0, device="cpu")


def _gen(part):
    return np.random.default_rng([script.RNG_SEED, script.PARTS.index(part)])


def test_writes_the_regret_matrices(exp, table, capsys):
    root, runs, positions_file = exp
    _main(root, positions_file)
    out = capsys.readouterr().out
    assert "3 targets" in out and out.count("self-history (5 refs)") == 3 and "held-out (7 refs)" in out

    arrays, meta = regret.load_regret_file(runs[0] / rundir.REGRET_FILE)
    assert arrays["self_names"] == [f"self@g{g}" for g in range(1, GAMES)]
    others = [f"{c}/seed0@g{g}" for c in ("env-pool", "negamax-naive") for g in (1, GAMES)]
    assert arrays["heldout_names"] == ["random", "greedy", "positional", *others]  # own run left out

    # Every number is what othello_rl.regret gives directly, with the same per-part generators.
    positions = evaluate.load_states(positions_file)
    target = _player(runs[0], GAMES)
    v_tt = regret.position_values(target, target, positions, _gen("tt"))
    np.testing.assert_array_equal(arrays["v_tt"], v_tt)
    for g, row in zip(range(1, GAMES), arrays["self_R"], strict=True):
        v = regret.position_values(_player(runs[0], g), target, positions, _gen("self"))
        np.testing.assert_array_equal(row, v - v_tt)
    heldout = regret.heldout_references(runs[0], runs, 4, every=5)
    _, expected = regret.regret_matrix(target, heldout, positions, _gen("heldout"), v_tt=v_tt)
    np.testing.assert_array_equal(arrays["heldout_R"], expected)
    true = regret.true_regret_4x4(target, positions, table, _gen("true"), v_tt=v_tt)
    np.testing.assert_array_equal(arrays["true"], true)
    assert arrays["self_R"].dtype == arrays["heldout_R"].dtype == arrays["true"].dtype == np.int8
    assert arrays["self_R"].shape == (GAMES - 1, len(positions)) and (arrays["self_R"] != 0).any()
    assert list(arrays["empties"]) == [regret.empties(s) for s in positions]
    assert list(arrays["disc_diff"]) == [regret.disc_differential(s) for s in positions]

    final = rundir.checkpoint_path(runs[0], GAMES)
    assert meta["format"] == script.FORMAT and meta["positions_source"] == str(positions_file)
    assert meta["target"] == {
        "run": "env-naive/seed0", "games": GAMES, "sha1": hashlib.sha1(final.read_bytes()).hexdigest()[:16],
    }  # fmt: skip
    assert [r["name"] for r in meta["references"]["heldout"]] == arrays["heldout_names"]
    assert meta["references"]["heldout"][0] == {"name": "random", "sha1": None}
    assert meta["positions"] == {"count": len(positions), "sha1": script.positions_sha1(positions)}
    assert "commit" in meta and meta["summary"]["self"]["references"] == GAMES - 1

    # The summary: true regret's share, and how much of it the references find.
    lost = true > 0
    best = np.concatenate([arrays["self_R"], arrays["heldout_R"]]).max(axis=0)
    assert meta["summary"]["true"]["frac_positive"] == pytest.approx(lost.mean())
    assert meta["summary"]["true"]["found"] == pytest.approx((best[lost] > 0).mean())
    assert meta["summary"]["heldout"]["mean_max"] == pytest.approx(arrays["heldout_R"].max(axis=0).mean())


def test_skips_what_is_up_to_date_and_recomputes_what_changed(exp, tmp_path, capsys, monkeypatch):
    root, runs, positions = exp
    _main(root, positions)
    before = [(r / rundir.REGRET_FILE).read_bytes() for r in runs]
    capsys.readouterr()

    def recomputed(*extra):
        _main(root, positions, *extra)
        out = capsys.readouterr().out
        return [r for r in runs if f"\n{r / rundir.REGRET_FILE}: self-history" in out]

    assert recomputed() == [] and [(r / rundir.REGRET_FILE).read_bytes() for r in runs] == before

    # A retrained checkpoint is recognised by its hash. g3 is only in its own run's self-history;
    # the final one is also every other target's held-out reference.
    cfg = rundir.load_run_config(runs[1])
    _save(cfg, runs[1], 3, 999)
    assert recomputed() == [runs[1]]
    _save(cfg, runs[1], GAMES, 998)
    assert recomputed() == runs

    other = tmp_path / "other.json"
    evaluate.save_states(evaluate.load_states(positions)[:-1], other)
    _main(root, other)
    assert capsys.readouterr().out.count("held-out (7 refs)") == 3  # new positions: all recomputed
    _main(root, other)
    assert capsys.readouterr().out.count("up to date") == 3

    # The same positions under another path are the same positions.
    copy = tmp_path / "copy.json"
    copy.write_bytes(other.read_bytes())
    _main(root, copy)
    assert capsys.readouterr().out.count("up to date") == 3

    monkeypatch.setattr(script, "FORMAT", script.FORMAT + 1)
    _main(root, other)
    assert "3 targets" in capsys.readouterr().out
    _main(root, other, "--force")
    assert "3 targets" in capsys.readouterr().out


def test_skips_unfinished_experiments_and_boards_without_positions(exp, capsys):
    root, runs, positions = exp
    unfinished = _make_run(root, "negamax", "pool", salt=3, last=3)
    _main(root, positions)
    assert "skip t: 1 of 4 runs unfinished (negamax-pool/seed0)" in capsys.readouterr().out
    assert not any((r / rundir.REGRET_FILE).exists() for r in [*runs, unfinished])

    big = _make_run(root, "env", "naive", salt=4, board=8, exp="big")
    script.main(["--exp", "big", "--runs-root", str(root), "--jobs", "1"])
    assert "skip big: no regret positions for 8×8" in capsys.readouterr().out
    assert not (big / rundir.REGRET_FILE).exists()


def test_each_board_uses_its_own_positions(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "env", "naive", salt=0)
    jobs, _ = script.plan(root, "t", force=False)
    assert jobs[0].source == script.EVAL_SET_4X4 and jobs[0].meta["positions"]["count"] == 7912
    _make_run(root, "env", "naive", salt=0, board=6, exp="six")
    jobs, _ = script.plan(root, "six", force=False)
    assert jobs[0].source == "data/regret_positions_6x6.json" and jobs[0].meta["positions"]["count"] == 2000


def test_overwriting_a_run_deletes_its_regret(exp):
    root, runs, positions = exp
    _main(root, positions)
    (runs[0] / rundir.LOG_FILE).write_text("")  # prepare_run_dir only refuses runs with a log
    rundir.prepare_run_dir(rundir.load_run_config(runs[0]), overwrite=True)
    assert not (runs[0] / rundir.REGRET_FILE).exists()


def test_worker_processes(exp):
    """--jobs > 1 runs each target in its own process, from the command line as `make` does."""
    root, runs, positions = exp
    cmd = [sys.executable, str(ROOT / "scripts" / "regret.py"), "--exp", "t", "--runs-root", str(root)]
    done = subprocess.run(
        [*cmd, "--positions", str(positions), "--jobs", "2"], check=False, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert all((r / rundir.REGRET_FILE).exists() for r in runs)


def test_describe():
    summary = {
        "self": {"references": 29, "frac_positive": 0.25, "mean_max": 0.4},
        "heldout": {"references": 0},
        "true": {"frac_positive": 0.5, "found": 0.75},
    }
    assert script.describe(summary) == (
        "self-history (29 refs) any > 0 at 25.0%, mean max 0.400; held-out: no references; "
        "true regret > 0 at 50.0%, 75% of them found by a reference"
    )


def test_summarize():
    # 4 positions. True regret at 0, 1, 2; self-history finds 0, held-out finds 1, nobody finds 2.
    arrays = {
        "self_names": ["self@g1"],
        "self_R": np.array([[2, 0, -1, 1]], dtype=np.int8),
        "heldout_names": ["random", "x@g5"],
        "heldout_R": np.array([[0, 1, 0, 0], [-2, 0, 0, 0]], dtype=np.int8),
        "true": np.array([1, 2, 1, 0], dtype=np.int8),
    }
    s = script.summarize(arrays)
    assert s["self"] == {"references": 1, "frac_positive": 0.5, "mean_max": 0.5}
    assert s["heldout"] == {"references": 2, "frac_positive": 0.25, "mean_max": 0.25}
    assert s["true"] == {"frac_positive": 0.75, "found": pytest.approx(2 / 3)}
    no_true = script.summarize({**arrays, "true": np.zeros(4, dtype=np.int8), "self_names": []})
    assert no_true["true"]["found"] is None and no_true["self"] == {"references": 0}
