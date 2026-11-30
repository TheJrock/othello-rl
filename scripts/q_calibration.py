"""Value-estimate calibration of every finished run's final net (spec §5.3, the overlay finding).

    python scripts/q_calibration.py --exp e6-8x8       # -> tables/e6-8x8/q_calibration.txt
    make calibration EXPS=e6-8x8

Each net plays itself greedily from the same CALIBRATION_GAMES openings of CALIBRATION_RANDOM_PLIES
random plies (default_rng(RNG_SEED), so every net and every rerun gets the same ones). The table gives
the mean (Q + 1) / 2 of the moves it chose for Black and for White over CALIBRATION_PLIES, their sum
(~1 when the net is calibrated against itself, since the two sides' expected scores sum to 1), and
Black's actual score. See othello_rl.evaluate.value_calibration. CPU only, ~2 s a net on 8×8.
Unfinished runs are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from othello_rl import evaluate, nets, rundir

ROOT = Path(__file__).resolve().parents[1]
RNG_SEED = 0


def calibrate_experiment(runs_root: Path, exp: str, games: int) -> list[tuple[str, evaluate.Calibration]]:
    runs = [r for r in sorted((runs_root / exp).glob("*/seed*")) if rundir.is_finished(r)]
    if not runs:
        raise SystemExit(f"no finished runs in {runs_root / exp}")
    n = rundir.load_run_config(runs[0]).board
    openings = evaluate.random_openings(
        n, games, evaluate.CALIBRATION_RANDOM_PLIES, np.random.default_rng(RNG_SEED)
    )
    out = []
    for run in runs:
        cfg = rundir.load_run_config(run)
        final = rundir.read_log(run)[-1]["games"]
        net = nets.load_net(rundir.checkpoint_path(run, final), cfg)
        out.append((f"{run.parent.name}/{run.name}", evaluate.value_calibration(net, n, openings)))
    return out


def describe(exp: str, results: list[tuple[str, evaluate.Calibration]]) -> str:
    first, last = evaluate.CALIBRATION_PLIES
    lines = [
        (
            f"Value-estimate calibration (spec §5.3), runs/{exp}: each final net plays itself greedily "
            f"from {results[0][1].games} openings of {evaluate.CALIBRATION_RANDOM_PLIES} random plies. "
            f"Estimates are the mean (Q + 1) / 2 of the chosen moves over plies {first}-{last}; "
            "a calibrated net's Black and White estimates sum to ~1."
        ),
        "",
        f"{'run':<22} {'Black est':>9} {'White est':>9} {'sum':>6} {'Black actual':>14} {'all plies':>9}",
    ]
    for name, c in results:
        lines.append(
            f"{name:<22} {c.black_estimate:>9.3f} {c.white_estimate:>9.3f} "
            f"{c.black_estimate + c.white_estimate:>6.2f} {c.black_score:>6.3f} ± {c.black_score_se:.3f} "
            f"{c.estimate_all_plies:>9.3f}"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", nargs="+", required=True)
    p.add_argument("--games", type=int, default=evaluate.CALIBRATION_GAMES)
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    p.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = p.parse_args(argv)
    for exp in args.exp:
        text = describe(exp, calibrate_experiment(args.runs_root, exp, args.games))
        out = args.tables / exp / "q_calibration.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(text + f"-> {out}\n")


if __name__ == "__main__":
    main()
