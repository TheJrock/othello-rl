"""`make publish` (spec §5.6): the newest night that passed the gate against the live version goes on
the site as the agent's Learning version; nothing else does. Nights are built by hand on a tiny 4×4
net, so these run in seconds."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from othello_rl import engine, export, finetune, nets, publish, rundir
from othello_rl.config import Config

ENDED = "2026-12-03T12:00:00+00:00"


def _source(runs: Path, target: str, sampling: str, seed: int) -> Path:
    cfg = Config(
        exp="demo", board=4, channels=4, layers=1, games=40, eval_every=10, target=target, sampling=sampling,
        seed=seed, pool_groups=1, openings="data/openings_4x4.json", solver_table=None, runs_root=str(runs),
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    for g in (0, 40):
        torch.manual_seed(g + seed)
        nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
    return run


@pytest.fixture
def site(tmp_path):
    """A source run for August, its visitor copy (no nights yet), and a demo manifest for both agents."""
    runs, root, web = tmp_path / "runs", tmp_path / "ft", tmp_path / "web"
    source = _source(runs, "env", "pool", 1)
    copy = root / "a-visitor"
    copy.mkdir(parents=True)
    (copy / "copy.json").write_text(
        json.dumps({"name": "a-visitor", "agent": "a", "arm": "visitor", "source": str(source)})
    )
    for agent in ("a", "n"):
        (web / "public" / "models" / agent).mkdir(parents=True)
        (web / "public" / "models" / agent / "final.onnx").write_bytes(b"original")
    manifest = {
        "board_size": 4,
        "default_agent": "n",
        "agents": [
            {"id": "a", "label": "August", "games": 40, "snapshots": []},
            {"id": "n", "label": "Nash", "games": 40, "snapshots": []},
        ],
    }
    (web / "public" / "data").mkdir(parents=True)
    (web / "public" / "data" / "manifest.json").write_text(json.dumps(manifest))
    initial = rundir.list_checkpoints(source)[-1][1]
    return root, web, source, initial


def _night(
    site, number: int, *, passed: bool, against: Path, h2h: float = 0.6, confirm: float | None = None
) -> Path:
    """A complete night of a-visitor whose gate (passed or not) was against the checkpoint `against`.
    A night that passed has a second check (0.57 unless given); one that didn't, none unless given."""
    root, _, source, _ = site
    d = root / "a-visitor" / "nights" / f"{number:04d}"
    d.mkdir(parents=True)
    cfg = rundir.load_run_config(source)
    torch.manual_seed(100 + number)
    nets.save_checkpoint(d / "ckpt.pt", nets.build_net(cfg))
    shutil.copy(source / "config.yaml", d / "config.yaml")
    (d / "meta.json").write_text(json.dumps({"night": number, "ended": ENDED, "total_games": 1000 * number}))
    if confirm is None and passed:
        confirm = 0.57
    gate = {
        "passed": passed, "h2h": h2h, "confirm": confirm, "h2h_bar": 0.55, "positional": 0.9,
        "positional_floor": 0.85,
    }  # fmt: skip
    ev = {
        "published": str(against),
        "vs_initial": {"score": 0.58},
        "vs_positional": {"score": 0.91},
        "gate": gate,
    }
    (d / "eval.json").write_text(json.dumps(ev))
    return d


def _manifest(web: Path) -> dict:
    return {a["id"]: a for a in json.loads((web / "public" / "data" / "manifest.json").read_text())["agents"]}


def _agrees_with_torch(onnx_path: Path, ckpt: Path, cfg: Config) -> bool:
    net = nets.load_net(ckpt, cfg)
    states = [s for game in export.random_games(4, 3, np.random.default_rng(1)) for s, _ in game]
    planes = np.stack([engine.to_planes(s) for s in states]).astype(np.float32)
    with torch.no_grad():
        expected = net(torch.from_numpy(planes)).numpy()
    got = ort.InferenceSession(str(onnx_path)).run(["q"], {"planes": planes})[0]
    return np.allclose(got, expected, atol=1e-4)


def test_nothing_passed_leaves_learning_empty(site):
    root, web, _, initial = site
    _night(site, 1, passed=False, against=initial, h2h=0.444)
    lines = publish.run(root, web)
    agents = _manifest(web)
    assert agents["a"]["learning"] is None and agents["n"]["learning"] is None
    assert any("August: nothing to publish" in line and "0.444" in line for line in lines)
    assert any("Nash: nothing to publish; no nights yet" in line for line in lines)
    assert not (root / finetune.PUBLISHED_FILE).exists()
    assert not list((web / "public" / "models" / "a").glob("ft-*"))
    assert publish.run(root, web)[-1] == "The site is unchanged."  # the format is there now


def test_publishes_the_newest_night_that_passed_against_the_live_version(site):
    root, web, source, initial = site
    _night(site, 1, passed=True, against=initial)
    two = _night(site, 2, passed=True, against=initial)
    _night(site, 3, passed=False, against=initial)
    publish.run(root, web)

    learning = _manifest(web)["a"]["learning"]
    assert learning == {
        "model": "models/a/ft-0002.onnx",
        "night": 2,
        "updated": datetime.fromisoformat(ENDED).astimezone().date().isoformat(),
        "games": 40 + 2000,
        "score_vs_original": 0.58,
        "score_vs_positional": 0.91,
    }
    assert _manifest(web)["n"]["learning"] is None
    model = web / "public" / learning["model"]
    assert _agrees_with_torch(model, two / "ckpt.pt", rundir.load_run_config(source))
    record = json.loads((root / finetune.PUBLISHED_FILE).read_text())
    assert Path(record["a"]["checkpoint"]) == two / "ckpt.pt"
    # The next night's gate is against it.
    assert finetune.published_checkpoint(root, "a", initial) == two / "ckpt.pt"


def test_only_a_night_that_passed_both_checks_is_published(site):
    root, web, _, initial = site
    _night(site, 1, passed=True, against=initial)
    _night(site, 2, passed=True, against=initial, confirm=0.54)  # second check under the bar
    old = _night(site, 3, passed=True, against=initial)
    gate_file = old / "eval.json"
    ev = json.loads(gate_file.read_text())
    del ev["gate"]["confirm"]  # a one-check night, from before Dec 5
    gate_file.write_text(json.dumps(ev))
    lines = publish.run(root, web)
    assert _manifest(web)["a"]["learning"]["night"] == 1
    assert any("published night 1" in line and "0.570" in line for line in lines)  # both scores shown


def test_a_night_that_passed_against_an_older_version_does_not_count(site):
    root, web, _, initial = site
    two = _night(site, 2, passed=True, against=initial)
    publish.run(root, web)
    _night(site, 3, passed=True, against=initial)  # ran before night 2 went live: never met it
    lines = publish.run(root, web)
    assert _manifest(web)["a"]["learning"]["night"] == 2
    assert any("night 2 stays the latest" in line and "older version" in line for line in lines)

    four = _night(site, 4, passed=True, against=two / "ckpt.pt")
    publish.run(root, web)
    assert _manifest(web)["a"]["learning"]["model"] == "models/a/ft-0004.onnx"
    names = sorted(f.name for f in (web / "public" / "models" / "a").iterdir())
    assert names == ["final.onnx", "ft-0004.onnx"]  # only the original and the latest
    assert finetune.published_checkpoint(root, "a", initial) == four / "ckpt.pt"


def test_rerun_puts_a_published_version_back_after_make_demo(site):
    root, web, source, initial = site
    two = _night(site, 2, passed=True, against=initial)
    publish.run(root, web)
    published = _manifest(web)["a"]["learning"]
    # `make demo` rewrites the manifest with learning: null and empties web/public/models.
    manifest_path = web / "public" / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["agents"][0]["learning"] = None
    manifest_path.write_text(json.dumps(manifest))
    (web / "public" / published["model"]).unlink()

    lines = publish.run(root, web)
    assert _manifest(web)["a"]["learning"] == published
    assert _agrees_with_torch(
        web / "public" / published["model"], two / "ckpt.pt", rundir.load_run_config(source)
    )
    assert any("put back" in line for line in lines)


def test_an_export_that_disagrees_with_torch_is_refused(site, monkeypatch):
    root, web, source, initial = site
    _night(site, 1, passed=True, against=initial)
    real = export.export_onnx

    def wrong_weights(net, n, path):
        torch.manual_seed(999)
        real(nets.build_net(rundir.load_run_config(source)), n, path)

    monkeypatch.setattr(publish.export, "export_onnx", wrong_weights)
    with pytest.raises(RuntimeError, match="differs from torch"):
        publish.run(root, web)
    assert not list((web / "public" / "models" / "a").glob("ft-*"))
    assert "learning" not in _manifest(web)["a"]  # nothing written
    assert not (root / finetune.PUBLISHED_FILE).exists()


def _control_nights(site, *numbers: int) -> None:
    root = site[0]
    for number in numbers:
        d = root / "a-control" / "nights" / f"{number:04d}"
        d.mkdir(parents=True)
        (d / "ckpt.pt").write_bytes(b"control")


def test_a_publish_saves_the_controls_matching_checkpoint_for_a_rollback(site):
    root, web, _, initial = site
    control = root / "a-control" / "nights"
    # No control night yet: a rollback would take the control to the original.
    _night(site, 1, passed=True, against=initial)
    publish.run(root, web)
    assert finetune.published_control_checkpoint(root, "a", initial) == initial
    # The control's checkpoint after the same night, even when it has run further since.
    _control_nights(site, 1, 2, 3)
    _night(site, 2, passed=True, against=root / "a-visitor" / "nights" / "0001" / "ckpt.pt")
    publish.run(root, web)
    assert finetune.published_control_checkpoint(root, "a", initial) == control / "0002" / "ckpt.pt"
    # A control that hasn't completed that night yet: its newest before it.
    _night(site, 5, passed=True, against=root / "a-visitor" / "nights" / "0002" / "ckpt.pt")
    lines = publish.run(root, web)
    assert finetune.published_control_checkpoint(root, "a", initial) == control / "0003" / "ckpt.pt"
    assert any("night 3" in line and "night 5" in line for line in lines)  # says it's behind
