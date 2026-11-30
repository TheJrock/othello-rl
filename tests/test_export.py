"""ONNX export, demo data and parity fixtures (spec §5). The web side repeats the parity checks in
web/tests/engine.parity.test.ts and web/tests/model.parity.test.ts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from othello_rl import engine, export, nets, rundir
from othello_rl.config import Config
from othello_rl.export import export_onnx, select_snapshots
from othello_rl.nets import QNet

ROOT = Path(__file__).resolve().parents[1]


def test_onnx_matches_torch(tmp_path, rng):
    torch.manual_seed(0)
    net = QNet(6, channels=16, layers=2).eval()
    path = tmp_path / "net.onnx"
    export_onnx(net, 6, path)

    x = rng.random((8, 3, 6, 6), dtype=np.float32)
    with torch.no_grad():
        want = net(torch.from_numpy(x)).numpy()
    session = ort.InferenceSession(str(path))
    got = session.run(["q"], {"planes": x})[0]
    assert got.shape == (8, 37)
    np.testing.assert_allclose(got, want, atol=1e-5)
    assert session.run(["q"], {"planes": x[:1]})[0].shape == (1, 37)  # any batch size
    assert [p.name for p in tmp_path.iterdir()] == ["net.onnx"]  # weights inline: one file to fetch


def test_qnet_output_range():
    net = QNet(4, channels=8, layers=2).eval()
    with torch.no_grad():
        q = net(torch.randn(5, 3, 4, 4) * 10)
    assert q.shape == (5, 17)
    assert (q.abs() <= 1).all()


def _rows(*points):
    return [{"games": g, "score_random": r, "score_positional": p} for g, r, p in points]


def test_select_snapshots():
    # E6's A-naive seed 0 (8×8), every eval point to 200k then the final one: random saturates at
    # once, positional keeps climbing.
    e6 = _rows(
        (0, 0.64, 0.15), (20_000, 0.983, 0.445), (40_000, 0.99, 0.565), (60_000, 1, 0.595),
        (80_000, 1, 0.615), (100_000, 0.99, 0.6), (120_000, 1, 0.703), (140_000, 0.995, 0.748),
        (160_000, 1, 0.845), (180_000, 1, 0.823), (200_000, 1, 0.912), (1_000_000, 0.995, 0.88),
    )  # fmt: skip
    assert select_snapshots(e6) == {"untrained": 0, "early": 40_000, "mid": 160_000, "final": 1_000_000}
    assert select_snapshots(e6[::-1]) == select_snapshots(e6)  # order doesn't matter

    # Exactly on a bar counts; the score vs random plays no part.
    rows = _rows(
        (0, 0.1, 0.1), (10, 0.1, 0.4), (20, 0.1, 0.5), (30, 0.1, 0.79), (40, 0.1, 0.8), (50, 0.1, 0.9)
    )
    assert select_snapshots(rows) == {"untrained": 0, "early": 20, "mid": 40, "final": 50}

    # An untrained net that clears the early bar is skipped, and when the first trained checkpoint
    # clears both bars, Midway is the next one that clears its bar.
    fast = _rows((0, 0.64, 0.55), (10, 0.95, 0.85), (20, 0.96, 0.7), (30, 0.98, 0.82), (40, 0.98, 0.9))
    assert select_snapshots(fast) == {"untrained": 0, "early": 10, "mid": 30, "final": 40}

    with pytest.raises(ValueError, match="≥ 0.5 vs positional"):
        select_snapshots(_rows((0, 0.3, 0.6), (10, 0.9, 0.45), (20, 0.95, 0.9)))  # only untrained, final
    with pytest.raises(ValueError, match="≥ 0.8 vs positional"):
        select_snapshots(_rows((0, 0.3, 0.1), (10, 0.7, 0.6), (20, 0.8, 0.75), (30, 0.9, 0.9)))  # only final
    with pytest.raises(ValueError, match="game 0"):
        select_snapshots(_rows((10, 0.7, 0.6)))


def test_engine_fixtures(tmp_path):
    """Every recorded ply replays through engine.py, games end at a terminal state, and passes show up."""
    path = tmp_path / "engine.json"
    export.write_engine_fixtures(path, sizes=(4, 6, 8), games=6, seed=1)
    games = json.loads(path.read_text())
    assert [g["n"] for g in games] == [4] * 6 + [6] * 6 + [8] * 6
    passes = 0
    for game in games:
        n = game["n"]
        for i, ply in enumerate(game["plies"]):
            s = engine.from_string(ply["board"], ply["black_to_move"])
            assert (
                ply["legal"] == np.flatnonzero(engine.legal_mask(s)).tolist()
                and ply["action"] in ply["legal"]
            )
            s2, r, done = engine.step(s, ply["action"])
            assert (engine.to_string(s2), s2.black_to_move) == (ply["next_board"], ply["next_black_to_move"])
            assert (r, done) == (ply["reward"], ply["done"])
            assert done == (i == len(game["plies"]) - 1)
            passes += ply["action"] == engine.pass_action(n)
        assert game["plies"][0]["board"] == engine.to_string(engine.initial(n))
    assert passes > 0
    again = tmp_path / "again.json"
    export.write_engine_fixtures(again, sizes=(4, 6, 8), games=6, seed=1)
    assert again.read_bytes() == path.read_bytes()  # seeded


def test_model_fixtures(tmp_path):
    torch.manual_seed(0)
    net = QNet(6, channels=8, layers=2).eval()
    path = tmp_path / "model.json"
    export.write_model_fixtures(net, path, n=6, count=12)
    fixture = json.loads(path.read_text())
    assert fixture["n"] == 6 and fixture["model"] == "models/final.onnx" and len(fixture["cases"]) == 12
    for case in fixture["cases"]:
        s = engine.from_string(case["board"], case["black_to_move"])
        planes = engine.to_planes(s)
        assert case["planes"] == planes.ravel().tolist()
        with torch.no_grad():
            want = net(torch.from_numpy(planes[None]))[0].numpy()
        np.testing.assert_allclose(case["q"], want, rtol=0, atol=1e-7)


def _fake_run(root, board=6, eval_every=10, last=40, positional=(0.1, 0.3, 0.6, 0.85, 0.9)):
    cfg = Config(
        exp="demo", board=board, channels=4, layers=1, games=last, eval_every=eval_every,
        target="env", sampling="pool", seed=1, pool_groups=1, openings=f"data/openings_{board}x{board}.json",
        solver_table=None, runs_root=str(root),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    with rundir.JsonlLogger(run / rundir.LOG_FILE) as log:
        for i, g in enumerate(range(0, last + 1, eval_every)):
            torch.manual_seed(g)
            nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
            log.log({"games": g, "score_random": 0.3 + 0.2 * i, "score_greedy": 0.5, "score_positional": positional[i],
                     **({"score_selfplay": 0.5} if g else {})})  # fmt: skip
    return cfg, run


def test_manifest_curves_and_heatmaps(tmp_path):
    cfg, run = _fake_run(tmp_path / "runs")
    rows = rundir.read_log(run)
    snapshots = select_snapshots(rows)
    assert snapshots == {"untrained": 0, "early": 20, "mid": 30, "final": 40}  # positional: .6, .85

    export.write_manifest(tmp_path / "manifest.json", cfg, run, snapshots, rows, ["a"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["board_size"] == 6 and manifest["condition"] == "env-pool" and manifest["seed"] == 1
    assert manifest["run"] == "demo/env-pool/seed1" and manifest["teaching_positions"] == ["a"]
    assert [s["id"] for s in manifest["snapshots"]] == ["untrained", "early", "mid", "final"]
    assert manifest["snapshots"][2] == {
        "id": "mid", "label": "Midway", "games": 30, "model": "models/mid.onnx",
        "score_vs_random": pytest.approx(0.9), "score_vs_positional": 0.85,
    }  # fmt: skip

    export.write_curves(tmp_path / "curves.json", rows)
    curves = json.loads((tmp_path / "curves.json").read_text())
    assert curves["games"] == [0, 10, 20, 30, 40] and curves["score_positional"] == [0.1, 0.3, 0.6, 0.85, 0.9]
    assert curves["score_selfplay"] == [None, 0.5, 0.5, 0.5, 0.5]

    s = engine.initial(6)
    s2, _, _ = engine.step(s, int(np.flatnonzero(engine.legal_mask(s))[0]))
    teaching = [{"id": "a", "board": engine.to_string(s2), "black_to_move": False, "note": "n"}]
    export.write_heatmaps(tmp_path / "heatmaps.json", run, cfg, teaching)
    heat = json.loads((tmp_path / "heatmaps.json").read_text())
    assert heat["checkpoints"] == [0, 10, 20, 30, 40]
    [pos] = heat["positions"]
    legal = np.flatnonzero(engine.legal_mask(s2))
    assert pos["legal"] == legal.tolist() and len(pos["q"]) == 5
    with torch.no_grad():
        q = nets.load_net(rundir.checkpoint_path(run, 30), cfg)(torch.from_numpy(engine.to_planes(s2)[None]))[
            0
        ]
    np.testing.assert_allclose(pos["q"][3], q.numpy()[legal], atol=5e-5)  # rounded to 4 decimals

    export.write_heatmaps(tmp_path / "empty.json", run, cfg, [])
    assert json.loads((tmp_path / "empty.json").read_text())["positions"] == []
    with pytest.raises(ValueError, match="6×6"):
        export.write_heatmaps(
            tmp_path / "x.json", run, cfg, [{**teaching[0], "board": engine.to_string(engine.initial(4))}]
        )


def test_export_demo_script(tmp_path):
    """scripts/export_demo.py end to end: the four snapshots run in onnxruntime as their checkpoints
    do in torch, and the fixtures and data files are there."""
    cfg, run = _fake_run(tmp_path / "runs")
    spec = importlib.util.spec_from_file_location("export_demo", ROOT / "scripts" / "export_demo.py")
    script = importlib.util.module_from_spec(spec)
    sys.modules["export_demo"] = script
    spec.loader.exec_module(script)
    web = tmp_path / "web"
    script.main(["--run", str(run), "--web", str(web), "--teaching", str(tmp_path / "none.json")])

    x = np.stack([engine.to_planes(engine.initial(6))])
    manifest = json.loads((web / "public" / "data" / "manifest.json").read_text())
    assert [(s["id"], s["games"]) for s in manifest["snapshots"]] == [
        ("untrained", 0), ("early", 20), ("mid", 30), ("final", 40)
    ]  # fmt: skip
    for snap in manifest["snapshots"]:
        got = ort.InferenceSession(str(web / "public" / snap["model"])).run(["q"], {"planes": x})[0]
        with torch.no_grad():
            want = nets.load_net(rundir.checkpoint_path(run, snap["games"]), cfg)(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(got, want, atol=1e-5)
    for name in ("manifest.json", "curves.json", "heatmaps.json"):
        assert (web / "public" / "data" / name).exists()
    model_fixture = json.loads((web / "tests" / "fixtures" / "model.json").read_text())
    assert model_fixture["n"] == 6 and len(model_fixture["cases"]) == 100
    assert {g["n"] for g in json.loads((web / "tests" / "fixtures" / "engine.json").read_text())} == {4, 6, 8}
