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

from othello_rl import engine, evaluate, export, nets, rundir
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
    export.write_model_fixtures(net, path, n=6, model="models/a/final.onnx", count=12)
    fixture = json.loads(path.read_text())
    assert fixture["n"] == 6 and fixture["model"] == "models/a/final.onnx" and len(fixture["cases"]) == 12
    for case in fixture["cases"]:
        s = engine.from_string(case["board"], case["black_to_move"])
        planes = engine.to_planes(s)
        assert case["planes"] == planes.ravel().tolist()
        with torch.no_grad():
            want = net(torch.from_numpy(planes[None]))[0].numpy()
        np.testing.assert_allclose(case["q"], want, rtol=0, atol=1e-7)


def _fake_run(root, board=6, eval_every=10, last=40, positional=(0.1, 0.3, 0.6, 0.85, 0.9), target="env",
              sampling="pool", seed=1):  # fmt: skip
    cfg = Config(
        exp="demo", board=board, channels=4, layers=1, games=last, eval_every=eval_every,
        target=target, sampling=sampling, seed=seed, pool_groups=1, openings=f"data/openings_{board}x{board}.json",
        solver_table=None, runs_root=str(root),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    with rundir.JsonlLogger(run / rundir.LOG_FILE) as log:
        for i, g in enumerate(range(0, last + 1, eval_every)):
            torch.manual_seed(1000 * seed + g + (500 if target == "negamax" else 0))
            nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
            log.log({"games": g, "score_random": 0.3 + 0.2 * i, "score_greedy": 0.5, "score_positional": positional[i],
                     **({"score_selfplay": 0.5} if g else {})})  # fmt: skip
    return cfg, run


def test_manifest_curves_and_heatmaps(tmp_path):
    cfg, run = _fake_run(tmp_path / "runs")
    rows = rundir.read_log(run)
    snapshots = select_snapshots(rows)
    assert snapshots == {"untrained": 0, "early": 20, "mid": 30, "final": 40}  # positional: .6, .85

    calibration = evaluate.Calibration(0.81234567, 0.79, 0.5, 0.03, 0.7, 200)
    a = export.agent_entry(cfg, run, snapshots, rows, calibration)
    assert (
        a["id"] == "a"
        and a["label"] == export.AGENT_LABELS["a"]
        and a["condition"] == "env-pool"
        and a["seed"] == 1
    )
    assert a["run"] == "demo/env-pool/seed1" and a["games"] == 40
    assert a["learning"] is None  # filled in by make publish
    assert a["curves"] == "data/a/curves.json" and a["heatmaps"] == "data/a/heatmaps.json"
    assert a["calibration"] == {
        "black_estimate": 0.8123,
        "white_estimate": 0.79,
        "black_score": 0.5,
        "games": 200,
    }
    assert [s["id"] for s in a["snapshots"]] == ["untrained", "early", "mid", "final"]
    assert a["snapshots"][2] == {
        "id": "mid", "label": export.SNAPSHOT_LABELS["mid"], "games": 30, "model": "models/a/mid.onnx",
        "score_vs_random": pytest.approx(0.9), "score_vs_positional": 0.85,
    }  # fmt: skip
    n_cfg, n_run = _fake_run(tmp_path / "runs", target="negamax", sampling="naive", seed=2)
    n = export.agent_entry(n_cfg, n_run, snapshots, rows, calibration)
    assert (
        n["id"] == "n"
        and n["label"] == export.AGENT_LABELS["n"]
        and n["snapshots"][0]["model"] == "models/n/untrained.onnx"
    )

    export.write_manifest(tmp_path / "manifest.json", [n, a], ["t1"], "a")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert (
        manifest["board_size"] == 6
        and manifest["default_agent"] == "a"
        and manifest["teaching_positions"] == ["t1"]
    )
    assert [x["id"] for x in manifest["agents"]] == ["n", "a"]  # the order given
    assert "board_size" not in manifest["agents"][0]
    with pytest.raises(ValueError, match="different targets"):
        export.write_manifest(tmp_path / "m.json", [a, a], [], "a")
    with pytest.raises(ValueError, match="default agent"):
        export.write_manifest(tmp_path / "m.json", [a, n], [], "x")
    with pytest.raises(ValueError, match="different boards"):
        export.write_manifest(tmp_path / "m.json", [a, {**n, "board_size": 8}], [], "a")
    with pytest.raises(ValueError, match="one or more"):
        export.write_manifest(tmp_path / "m.json", [], [], "a")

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


def _export_demo():
    spec = importlib.util.spec_from_file_location("export_demo", ROOT / "scripts" / "export_demo.py")
    script = importlib.util.module_from_spec(spec)
    sys.modules["export_demo"] = script
    spec.loader.exec_module(script)
    return script


def test_export_demo_script(tmp_path):
    """scripts/export_demo.py end to end with an A and an N run: every snapshot runs in onnxruntime as
    its checkpoint does in torch, each agent's data, calibration and fixture are there, and files
    from an earlier export are gone."""
    a_cfg, a_run = _fake_run(tmp_path / "runs")
    n_cfg, n_run = _fake_run(tmp_path / "runs", target="negamax", sampling="naive", seed=2,
                             positional=(0.2, 0.55, 0.6, 0.82, 0.9))  # fmt: skip
    web = tmp_path / "web"
    stale = [web / "public" / "models" / "final.onnx", web / "public" / "data" / "curves.json",
             web / "tests" / "fixtures" / "model.json"]  # fmt: skip
    for f in stale:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("old")
    keep = [web / "public" / "models" / ".gitkeep", web / "public" / "data" / ".gitkeep"]
    for f in keep:
        f.write_text("")
    args = ["--web", str(web), "--teaching", str(tmp_path / "none.json")]
    _export_demo().main(["--run", str(a_run), "--run", str(n_run), "--default", "n", *args])

    manifest = json.loads((web / "public" / "data" / "manifest.json").read_text())
    assert manifest["board_size"] == 6 and manifest["default_agent"] == "n"
    assert [a["id"] for a in manifest["agents"]] == ["a", "n"]  # --run order
    ladders = {a["id"]: [(s["id"], s["games"]) for s in a["snapshots"]] for a in manifest["agents"]}
    assert ladders == {
        "a": [("untrained", 0), ("early", 20), ("mid", 30), ("final", 40)],  # positional .6 at 20, .85 at 30
        "n": [("untrained", 0), ("early", 10), ("mid", 30), ("final", 40)],  # .55 at 10, .82 at 30
    }
    x = np.stack([engine.to_planes(engine.initial(6))])
    openings = evaluate.random_openings(6, evaluate.CALIBRATION_GAMES, evaluate.CALIBRATION_RANDOM_PLIES,
                                        np.random.default_rng(0))  # fmt: skip
    for agent, cfg, run in zip(manifest["agents"], (a_cfg, n_cfg), (a_run, n_run), strict=True):
        for snap in agent["snapshots"]:
            got = ort.InferenceSession(str(web / "public" / snap["model"])).run(["q"], {"planes": x})[0]
            with torch.no_grad():
                want = nets.load_net(rundir.checkpoint_path(run, snap["games"]), cfg)(
                    torch.from_numpy(x)
                ).numpy()
            np.testing.assert_allclose(got, want, atol=1e-5)
        for key in ("curves", "heatmaps"):
            assert (web / "public" / agent[key]).exists()
        cal = evaluate.value_calibration(nets.load_net(rundir.checkpoint_path(run, 40), cfg), 6, openings)
        assert agent["calibration"]["black_estimate"] == pytest.approx(cal.black_estimate, abs=1e-4)
        fixture = json.loads((web / "tests" / "fixtures" / f"model-{agent['id']}.json").read_text())
        assert fixture["n"] == 6 and fixture["model"] == f"models/{agent['id']}/final.onnx"
        assert len(fixture["cases"]) == 100
    assert not any(f.exists() for f in stale)
    assert all(f.exists() for f in keep)  # git's placeholders stay
    assert {g["n"] for g in json.loads((web / "tests" / "fixtures" / "engine.json").read_text())} == {4, 6, 8}


def test_export_demo_refuses_bad_runs(tmp_path, capsys):
    _, a_run = _fake_run(tmp_path / "runs")
    _, a_run2 = _fake_run(tmp_path / "runs", seed=3)
    _, n8_run = _fake_run(tmp_path / "runs", board=8, target="negamax", sampling="naive", seed=4)
    args = ["--web", str(tmp_path / "web"), "--teaching", str(tmp_path / "none.json")]
    for runs, message in (
        ([a_run, a_run2], "one run per target"),
        ([a_run, n8_run], "same board size"),
        ([a_run], "--default 'n'"),
    ):
        flags = [f for r in runs for f in ("--run", str(r))]
        extra = ["--default", "n"] if message.startswith("--default") else []
        with pytest.raises(SystemExit):
            _export_demo().main([*flags, *extra, *args])
        assert message in capsys.readouterr().err
    assert not (tmp_path / "web").exists()  # nothing written

    # A run that never reaches Midway fails before the previous export is touched.
    _, flat = _fake_run(
        tmp_path / "runs", target="negamax", sampling="naive", seed=5, positional=(0.1, 0.6, 0.6, 0.6, 0.9)
    )
    old = tmp_path / "web" / "public" / "models" / "a" / "final.onnx"
    old.parent.mkdir(parents=True)
    old.write_text("previous export")
    with pytest.raises(ValueError, match="vs positional"):
        _export_demo().main(["--run", str(a_run), "--run", str(flat), *args])
    assert old.read_text() == "previous export"
