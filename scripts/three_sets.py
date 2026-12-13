"""Every nightly copy's every night on the gate's three opening sets (spec §5.6, added Dec 12).

The gate has used all three sets since Dec 12. Nights before that played the original on the gate's
set only, and the published version on the second set only when they passed a first check. This
fills in the rest, for the record. It changes nothing a night decided: eval.json files are only read,
and the results go to tables/ft-8x8/three_sets.{json,txt}.

For each copy and night:
  - its score against the original on each set, and their mean and median;
  - for a visitor copy whose gate played a published night, the same against that night;
  - for a visitor copy, the gate's result as it was decided, and what the three-set gate says.

A match a night already played (eval.json) is reused as it was; the rest are played here, greedy,
on CPU, one seeded generator per match. A night evaluated since Dec 12 has everything already.
Re-running reuses the JSON, so only new nights cost anything.

    .venv/bin/python scripts/three_sets.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from othello_rl import finetune, nets, rundir
from othello_rl.players import NetPlayer

LABELS = {"a": "August", "n": "Nash"}
OUT = Path("tables/ft-8x8")


def _match_fields(m: dict[str, Any]) -> dict[str, Any]:
    return {k: m[k] for k in ("score", "games", "wins", "draws", "losses", "ci")}


class Players:
    """Nets by checkpoint path, loaded once."""

    def __init__(self) -> None:
        self.cache: dict[str, NetPlayer] = {}

    def get(self, ckpt: Path, cfg: Any) -> NetPlayer:
        key = str(Path(ckpt).resolve())
        if key not in self.cache:
            self.cache[key] = NetPlayer(nets.load_net(ckpt, cfg).eval(), epsilon=0.0)
        return self.cache[key]


def sets_against(me, opp, sets, stored: dict[str, dict | None]) -> dict[str, dict[str, Any]]:
    """The three sets' matches, reusing what eval.json already has."""
    return {
        name: _match_fields(stored[name])
        if stored.get(name)
        else finetune.match(me, opp, sets[name], np.random.default_rng(0))
        for name in finetune.GATE_SETS
    }


def summary(by_set: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scores = [by_set[n]["score"] for n in finetune.GATE_SETS]
    return {
        "sets": by_set,
        "mean": finetune.pooled(list(by_set.values())),
        "median": statistics.median(scores),
    }


def night_row(night: Path, copy: str, initial: Path, sets, players: Players) -> dict[str, Any]:
    ev = json.loads((night / "eval.json").read_text())
    cfg = rundir.load_run_config(night)
    me = players.get(night / "ckpt.pt", cfg)
    have = ev.get("vs_initial_sets") or {"gate": ev["vs_initial"]}
    row: dict[str, Any] = {
        "copy": copy,
        "night": int(night.name),
        "vs_original": summary(sets_against(me, players.get(initial, cfg), sets, have)),
    }
    if gate := ev.get("gate"):
        published = Path(ev["published"])
        same = published.resolve() == initial.resolve()
        if same:
            row["vs_published"] = row["vs_original"]
        else:
            have = ev.get("vs_published_sets") or {"gate": ev["vs_published"], "second": ev.get("confirm")}
            row["vs_published"] = summary(sets_against(me, players.get(published, cfg), sets, have))
        row["against"] = "the original" if same else f"night {int(published.parent.name)}"
        row["gate_as_decided"] = {
            "passed": gate["passed"],
            "rule": "three sets" if "vs_original" in gate else "two checks",
        }
        row["three_set_gate"] = finetune.gate_decision(
            row["vs_published"]["mean"]["score"],
            row["vs_original"]["mean"]["score"],
            gate["positional"],
            gate["positional_published"],
            ev["vs_positional"]["games"],
        )
    return row


def render(rows: list[dict[str, Any]]) -> str:
    def f(x: float | None) -> str:
        return "–" if x is None else f"{x:.3f}"

    out = [
        "Every night on the gate's three opening sets (spec §5.6): the gate's 200 openings (6 plies) and two",
        "sets of 200 that no game from them reaches (8 plies, seeds 1 and 2); 400 games a set, 1,200 in all.",
        "mean: the score over all 1,200 games. Nights before Dec 12 were gated by two checks against the",
        "published version alone; 'three-set gate' is what the gate used since then says about them.",
        "",
    ]
    for copy in finetune.COPIES:
        mine = sorted((r for r in rows if r["copy"] == copy), key=lambda r: r["night"])
        if not mine:
            continue
        agent, arm = copy.split("-")
        out.append(f"{LABELS[agent]} {'+ visitors' if arm == 'visitor' else 'control'}")
        header = ["night", "gate", "second", "third", "mean", "median"]
        if arm == "visitor":
            header += ["against", "gate", "second", "third", "mean", "as decided", "three-set gate"]
        lines = [header]
        for r in mine:
            o = r["vs_original"]
            cells = [str(r["night"]), *(f(o["sets"][n]["score"]) for n in finetune.GATE_SETS)]
            cells += [f(o["mean"]["score"]), f(o["median"])]
            if arm == "visitor":
                p = r["vs_published"]
                cells += [
                    r["against"],
                    *(f(p["sets"][n]["score"]) for n in finetune.GATE_SETS),
                    f(p["mean"]["score"]),
                ]
                decided = r["gate_as_decided"]
                cells += [
                    ("passed" if decided["passed"] else "–")
                    + ("" if decided["rule"] == "three sets" else " (2 checks)"),
                    "passed" if r["three_set_gate"]["passed"] else "–",
                ]
            lines.append(cells)
        widths = [max(len(row[i]) for row in lines) for i in range(len(header))]
        out.append("  vs the original" + (" " * 40 + "vs the gate's opponent" if arm == "visitor" else ""))
        out += ["  " + "   ".join(c.rjust(w) for c, w in zip(row, widths)) for row in lines]
        means = [r["vs_original"]["mean"]["score"] for r in mine]
        out += [
            f"  all {len(mine)} nights against the original: {np.mean(means):.3f} (the mean of the nights' means)",
            "",
        ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=finetune.ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "three_sets.json"
    done = {(r["copy"], r["night"]): r for r in json.loads(path.read_text())} if path.exists() else {}
    sets = finetune.gate_sets(8)
    players = Players()
    for copy in finetune.COPIES:
        copy_dir = args.root / copy
        if not (copy_dir / "copy.json").exists():
            continue
        source = json.loads((copy_dir / "copy.json").read_text())["source"]
        initial = Path(rundir.list_checkpoints(source)[-1][1])
        for night in finetune.night_dirs(copy_dir):
            if (copy, int(night.name)) in done:
                continue
            done[(copy, int(night.name))] = night_row(night, copy, initial, sets, players)
            o = done[(copy, int(night.name))]["vs_original"]
            print(
                f"{copy} night {int(night.name)}: {o['mean']['score']:.3f} against the original", flush=True
            )
            rows = sorted(done.values(), key=lambda r: (r["copy"], r["night"]))
            path.write_text(json.dumps(rows, indent=1) + "\n")  # after every night: re-running resumes
    rows = sorted(done.values(), key=lambda r: (r["copy"], r["night"]))
    path.write_text(json.dumps(rows, indent=1) + "\n")
    (args.out / "three_sets.txt").write_text(render(rows))
    print((args.out / "three_sets.txt").read_text())


if __name__ == "__main__":
    main()
