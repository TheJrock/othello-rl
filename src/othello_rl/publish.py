"""Put the nightly fine-tuned versions on the demo as its "Learning" agents (spec §5.6): `make publish`.

For each agent on the site, the newest night of its visitor copy that passed the gate's two checks
against the version the site serves now (eval.json's `gate` and `published`) becomes the agent's
Learning version:
  - its checkpoint is exported to web/public/models/<agent>/ft-<night>.onnx and checked against torch,
    and the agent's older ft- files are removed (the site keeps only the original and the latest);
  - the manifest's `learning` entry for the agent points at it (web/src/types.ts: Learning);
  - runs/ft-8x8/published.json records it, so the next night's gate is against this version, along
    with the control's checkpoint after the same night: if the visitor copy later rolls back to this
    version, the control rolls back to that, so the pair restart level (the rollback rule).

A night that passed against an older version doesn't count: it was never compared with what's live.
An agent with nothing new keeps what it has, and one that has never passed gets `learning: null`
(the site's Learning version then plays the original). Re-running is safe: a published version
missing from the manifest or web/public/models (after `make demo` re-exported the originals) is put
back. Putting it online is a separate step: commit web/public and push.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import engine, export, finetune, nets, rundir

WEB = Path("web")
CHECK_GAMES = 4  # random games whose positions the exported model must agree with torch on
CHECK_ATOL = 1e-4


def _read(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _write(path: Path, obj: Any) -> None:
    """Replace a JSON file atomically, formatted as export writes the manifest."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    export._write_json(tmp, obj)
    tmp.replace(path)


def visitor_copy(root: Path, agent: str) -> Path:
    return root / f"{agent}-visitor"


def matching_control(root: Path, agent: str, night: int) -> Path | None:
    """The control's counterpart of the visitor copy's night: its checkpoint after the same number of
    nights (so the same seeds), or its newest before that if it hasn't completed that night. None if
    it has no night yet; a rollback then takes it to the initial snapshot."""
    nights = [d for d in finetune.night_dirs(root / f"{agent}-control") if int(d.name) <= night]
    return nights[-1] / "ckpt.pt" if nights else None


def published(root: Path) -> dict[str, Any]:
    path = root / finetune.PUBLISHED_FILE
    return _read(path) if path.exists() else {}


def live_checkpoint(root: Path, agent: str) -> Path | None:
    """The checkpoint the site serves now as the agent's Learning version: the published one, or the
    original's final net. None if the agent has no visitor copy yet."""
    copy_json = visitor_copy(root, agent) / "copy.json"
    if not copy_json.exists():
        return None
    initial = rundir.list_checkpoints(_read(copy_json)["source"])[-1][1]
    return finetune.published_checkpoint(root, agent, initial)


def candidate(root: Path, agent: str) -> Path | None:
    """The newest night of the agent's visitor copy whose gate passed, both checks, against the live
    version."""
    live = live_checkpoint(root, agent)
    if live is None:
        return None
    for night in reversed(finetune.night_dirs(visitor_copy(root, agent))):
        ev = _read(night / "eval.json")
        gate = ev.get("gate") or {}
        # A night from before the second check (Dec 5) has no `confirm`, so it doesn't count.
        both = gate.get("passed") and gate.get("confirm") is not None and gate["confirm"] >= gate["h2h_bar"]
        if both and Path(ev["published"]).resolve() == live.resolve():
            return night
    return None


def last_gate(root: Path, agent: str) -> str:
    """The newest night's gate result, for the "nothing to publish" line."""
    nights = finetune.night_dirs(visitor_copy(root, agent))
    if not nights:
        return "no nights yet"
    gate = _read(nights[-1] / "eval.json").get("gate")
    if not gate:
        return f"night {int(nights[-1].name)} has no gate result"
    verdict = "passed against an older version" if gate["passed"] else "didn't pass"
    second = "" if gate.get("confirm") is None else f", second check {gate['confirm']:.3f}"
    return (
        f"night {int(nights[-1].name)} {verdict} ({gate['h2h']:.3f} head to head{second}, bar "
        f"{gate['h2h_bar']}; positional {gate['positional']:.3f}, floor {gate['positional_floor']:.3f})"
    )


def export_checked(ckpt: Path, cfg: Any, path: Path) -> None:
    """Export the checkpoint to ONNX and check onnxruntime agrees with torch on every position of a few
    random games; a mismatch removes the file and raises."""
    import onnxruntime as ort

    net = nets.load_net(ckpt, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    export.export_onnx(net, cfg.board, path)
    games = export.random_games(cfg.board, CHECK_GAMES, np.random.default_rng(0))
    planes = np.stack([engine.to_planes(s) for game in games for s, _ in game]).astype(np.float32)
    with torch.no_grad():
        expected = net(torch.from_numpy(planes)).numpy()
    got = ort.InferenceSession(str(path)).run(["q"], {"planes": planes})[0]
    if not np.allclose(got, expected, atol=CHECK_ATOL):
        path.unlink()
        worst = float(np.abs(got - expected).max())
        raise RuntimeError(f"{path}: onnxruntime differs from torch by up to {worst:.2e}")


def learning_entry(night: Path, model: str, original_games: int) -> dict[str, Any]:
    """The manifest's `learning` entry for a night (types.ts: Learning)."""
    meta = _read(night / "meta.json")
    ev = _read(night / "eval.json")
    return {
        "model": model,
        "night": meta["night"],
        "updated": datetime.fromisoformat(meta["ended"]).astimezone().date().isoformat(),
        "games": original_games + meta["total_games"],
        "score_vs_original": round(ev["vs_initial"]["score"], export.DECIMALS),
        "score_vs_positional": round(ev["vs_positional"]["score"], export.DECIMALS),
    }


def prune(models: Path, keep: str | None) -> list[str]:
    """Remove the agent's ft- files other than `keep` (a model path relative to web/public)."""
    removed = []
    for f in sorted(models.glob("ft-*.onnx")):
        if keep is None or f.name != Path(keep).name:
            f.unlink()
            removed.append(f.name)
    return removed


def run(root: Path = finetune.ROOT, web: Path = WEB) -> list[str]:
    """Publish what passed; return the lines to print."""
    public = web / "public"
    manifest_path = public / "data" / "manifest.json"
    manifest = _read(manifest_path)
    record = published(root)
    lines: list[str] = []
    site_changed = False
    for agent in manifest["agents"]:
        ident, label = agent["id"], agent["label"]
        night = candidate(root, ident)
        if night is not None:
            number = int(night.name)
            model = f"models/{ident}/ft-{number:04d}.onnx"
            export_checked(night / "ckpt.pt", rundir.load_run_config(night), public / model)
            entry = learning_entry(night, model, agent["games"])
            gate = _read(night / "eval.json")["gate"]
            control = matching_control(root, ident, number)
            record[ident] = {
                "checkpoint": str(night / "ckpt.pt"),
                "control_checkpoint": str(control) if control else None,
                "entry": entry,
                "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            lines.append(
                f"{label}: published night {number} as {model} ({gate['h2h']:.3f} and {gate['confirm']:.3f} head"
                f" to head against the "
                f"version it replaces; {entry['score_vs_positional']:.3f} vs positional)"
            )
            if control is None:
                lines.append(
                    f"  {ident}-control has no night yet; on a rollback it restarts from the original"
                )
            else:
                behind = (
                    "" if int(control.parent.name) == number else f" (it hasn't completed night {number})"
                )
                lines.append(
                    f"  saved {ident}-control's night {int(control.parent.name)} as its counterpart, "
                    f"for a rollback{behind}"
                )
        elif ident in record:
            entry = record[ident]["entry"]
            ckpt = Path(record[ident]["checkpoint"])
            if not (public / entry["model"]).exists():  # e.g. `make demo` emptied web/public/models
                export_checked(ckpt, rundir.load_run_config(ckpt.parent), public / entry["model"])
                site_changed = True
                lines.append(f"{label}: night {entry['night']} put back as {entry['model']}")
            lines.append(f"{label}: night {entry['night']} stays the latest; {last_gate(root, ident)}")
        else:
            entry = None
            lines.append(f"{label}: nothing to publish; {last_gate(root, ident)}")
        removed = prune(public / "models" / ident, entry["model"] if entry else None)
        if removed:
            site_changed = True
            lines.append(f"  removed the older {', '.join(removed)}")
        if "learning" not in agent or agent["learning"] != entry:
            agent["learning"] = entry
            site_changed = True
    if record != published(root):
        _write(root / finetune.PUBLISHED_FILE, record)
    if site_changed:
        _write(manifest_path, manifest)
        lines.append("The site changes once web/public is committed and pushed.")
    else:
        lines.append("The site is unchanged.")
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--root", type=Path, default=finetune.ROOT, help="the fine-tuning runs (default runs/ft-8x8)"
    )
    p.add_argument("--web", type=Path, default=WEB, help="the demo (default web)")
    args = p.parse_args(argv)
    print("\n".join(run(args.root, args.web)))


if __name__ == "__main__":
    main()
