"""Export runs for the web demo (spec §5): one agent per run, each with its ONNX snapshot ladder,
curves and heatmaps, plus the manifest and the Python→TypeScript parity fixtures.

    python scripts/export_demo.py --run runs/e6-8x8/env-pool/seed0 --run runs/e6-8x8/negamax-naive/seed1 --default n
    make demo RUNS="runs/e6-8x8/env-pool/seed0 runs/e6-8x8/negamax-naive/seed1" DEFAULT=n

The agents appear in the picker in --run order, and --default (an agent id, "a" or "n"; the first
run's when omitted) is the one selected on load. One run per target, all on one board size. The
generated folders web/public/models/ and web/public/data/ are emptied first (except their .gitkeep),
and the old web/tests/fixtures/model*.json removed, so no file from an earlier export is left behind.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from othello_rl import evaluate, export, nets, rundir

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SEED = 0  # the openings of the About text's calibration numbers (as scripts/q_calibration.py)


def clear(folder: Path) -> None:
    """Empty a generated folder, keeping its .gitkeep (the placeholder git tracks)."""
    folder.mkdir(parents=True, exist_ok=True)
    for child in folder.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, action="append", required=True, help="repeat for each agent")
    p.add_argument("--default", help="the agent selected on load: a or n (default: the first run's)")
    p.add_argument("--web", type=Path, default=ROOT / "web")
    p.add_argument("--teaching", type=Path, default=ROOT / "data" / "teaching_positions.json")
    args = p.parse_args(argv)

    configs = [rundir.load_run_config(run) for run in args.run]
    ids = [export.agent_id(cfg) for cfg in configs]
    if len(set(ids)) != len(ids):
        p.error(f"one run per target: got agents {ids}")
    if len({cfg.board for cfg in configs}) != 1:
        p.error("the runs must all be on the same board size")
    default = args.default or ids[0]
    if default not in ids:
        p.error(f"--default {default!r} is not one of the exported agents {ids}")

    # Everything that can fail on a bad run (a missing milestone) happens before any file is touched.
    logs = [rundir.read_log(run) for run in args.run]
    ladders = [export.select_snapshots(rows) for rows in logs]

    models = args.web / "public" / "models"
    data = args.web / "public" / "data"
    fixtures = args.web / "tests" / "fixtures"
    for d in (models, data):
        clear(d)
    fixtures.mkdir(parents=True, exist_ok=True)
    for old in fixtures.glob("model*.json"):
        old.unlink()

    n = configs[0].board
    teaching = export.load_teaching_positions(args.teaching) if args.teaching.exists() else []
    openings = evaluate.random_openings(
        n,
        evaluate.CALIBRATION_GAMES,
        evaluate.CALIBRATION_RANDOM_PLIES,
        np.random.default_rng(CALIBRATION_SEED),
    )
    agents = []
    for run, cfg, ident, rows, snapshots in zip(args.run, configs, ids, logs, ladders, strict=True):
        (models / ident).mkdir(parents=True)
        (data / ident).mkdir(parents=True)
        for snap_id, games in snapshots.items():
            net = nets.load_net(rundir.checkpoint_path(run, games), cfg)
            export.export_onnx(net, n, models / ident / f"{snap_id}.onnx")
            print(f"{ident} {snap_id:>9}: games {games:,} -> {models / ident / f'{snap_id}.onnx'}")
        export.write_curves(data / ident / "curves.json", rows)
        export.write_heatmaps(data / ident / "heatmaps.json", run, cfg, teaching)
        final = nets.load_net(rundir.checkpoint_path(run, snapshots["final"]), cfg)
        calibration = evaluate.value_calibration(final, n, openings)
        agents.append(export.agent_entry(cfg, run, snapshots, rows, calibration))
        export.write_model_fixtures(
            final, fixtures / f"model-{ident}.json", n=n, model=f"models/{ident}/final.onnx"
        )

    export.write_manifest(data / "manifest.json", agents, [t["id"] for t in teaching], default)
    export.write_engine_fixtures(fixtures / "engine.json")  # every board size, not just this export's
    print(f"demo data -> {data}; fixtures -> {fixtures}")


if __name__ == "__main__":
    main()
