"""scripts/q_calibration.py end to end on made-up runs (the measurement itself is tested in
tests/test_evaluate.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_rl import evaluate, nets, rundir
from othello_rl.config import Config

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("q_calibration", ROOT / "scripts" / "q_calibration.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["q_calibration"] = module
    spec.loader.exec_module(module)
    return module


def _run(root, target, seed, last=20):
    cfg = Config(
        exp="cal", board=6, channels=4, layers=1, games=20, eval_every=10, target=target, sampling="naive", pool_groups=1,
        seed=seed, openings="data/openings_6x6.json", solver_table=None, runs_root=str(root),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    with rundir.JsonlLogger(run / rundir.LOG_FILE) as log:
        for g in range(0, last + 1, 10):
            torch.manual_seed(100 * seed + g)
            nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
            log.log({"games": g})
    return cfg, run


def test_q_calibration_script(tmp_path, capsys):
    runs, tables = tmp_path / "runs", tmp_path / "tables"
    _run(runs, "env", 0)
    cfg, n_run = _run(runs, "negamax", 1)
    _run(runs, "negamax", 2, last=10)  # unfinished: skipped
    _script().main(["--exp", "cal", "--games", "12", "--runs-root", str(runs), "--tables", str(tables)])

    text = (tables / "cal" / "q_calibration.txt").read_text()
    assert text in capsys.readouterr().out
    rows = [line.split() for line in text.splitlines() if line.startswith(("env-", "negamax-"))]
    assert [r[0] for r in rows] == ["env-naive/seed0", "negamax-naive/seed1"]

    # Each row is value_calibration on the run's final net, from openings drawn with seed 0.
    openings = evaluate.random_openings(6, 12, evaluate.CALIBRATION_RANDOM_PLIES, np.random.default_rng(0))
    want = evaluate.value_calibration(nets.load_net(rundir.checkpoint_path(n_run, 20), cfg), 6, openings)
    black, white, total, score = (float(x) for x in rows[1][1:5])
    assert (black, white, score) == pytest.approx(
        (want.black_estimate, want.white_estimate, want.black_score), abs=5e-4
    )
    assert total == pytest.approx(black + white, abs=0.01)


def test_q_calibration_needs_a_finished_run(tmp_path):
    _run(tmp_path / "runs", "env", 0, last=10)
    with pytest.raises(SystemExit, match="no finished runs"):
        _script().main(
            ["--exp", "cal", "--runs-root", str(tmp_path / "runs"), "--tables", str(tmp_path / "t")]
        )
