"""ONNX export, web demo data, and Python→TypeScript parity fixtures (spec §5).

Formats (mirrored by web/src/types.ts):
    web/tests/fixtures/engine.json   [{"n": 6, "plies": [{"board", "black_to_move", "legal": [int], "action",
                                       "next_board", "next_black_to_move", "reward", "done"}, ...]}, ...]
    web/tests/fixtures/model-<agent>.json
                                     {"n": 6, "model": "models/<agent>/final.onnx",
                                      "cases": [{"board", "black_to_move", "planes": [float], "q": [float]}, ...]}
    web/public/data/manifest.json    Manifest: board size, the agents (one per exported run: its run,
                                     snapshots, data paths and value calibration), the default agent,
                                     teaching position ids
    web/public/data/<agent>/curves.json     Curves: {"games": [...], "score_random": [...], ...}, null where missing
    web/public/data/<agent>/heatmaps.json   Heatmaps: every checkpoint's Q on every teaching position's legal moves
    web/public/models/<agent>/<snapshot>.onnx

An agent's id comes from its run's target: "a" for env (the A target), "n" for negamax (N), so a demo
shows at most one run per target (spec §5.1 item 4). Board strings are engine.to_string's (X = side to
move). Q-values are rounded to 4 decimals in the demo data, but not in the model fixture, which the web
side compares to 1e-4.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import engine, evaluate, nets, rundir
from .config import Config

SNAPSHOT_LABELS = {"untrained": "Untrained", "early": "Early", "mid": "Midway", "final": "Final"}
AGENT_IDS = {"env": "a", "negamax": "n"}  # by target (spec §5.1 item 4)
# Display names (spec §5.1 item 4, Dec 1): August after Cournot's best response (A's target), Nash after
# the equilibrium (N's). Only the labels changed; the ids stay "a"/"n", which every stored game uses.
AGENT_LABELS = {"a": "August", "n": "Nash"}
EARLY_POSITIONAL = 0.50  # spec §5.3: Early = first trained checkpoint with this score vs positional
MID_POSITIONAL = 0.80  # Midway = first checkpoint after Early with this score vs positional
CURVE_KEYS = ("score_random", "score_greedy", "score_positional", "score_selfplay")
DECIMALS = 4


def export_onnx(net: torch.nn.Module, n: int, path: str | Path) -> None:
    """The net in eval mode as one self-contained .onnx file (weights inline, so the browser fetches
    one file): input "planes" (B, 3, n, n) float32, output "q" (B, n² + 1), dynamic batch axis.
    Uses the torch.export-based exporter; the TorchScript one is deprecated. tests/test_export.py
    checks onnxruntime against torch."""
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)  # "torchvision is not installed" notes
    net = net.eval()
    torch.onnx.export(
        net,
        (torch.zeros(1, 3, n, n),),
        str(path),
        input_names=["planes"],
        output_names=["q"],
        dynamic_shapes=({0: torch.export.Dim("b")},),
        external_data=False,
        dynamo=True,
        verbose=False,
    )


def select_snapshots(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Demo snapshots chosen by skill milestone (spec §5.3), as {id: games}:

    untrained  game 0
    early      the first trained checkpoint (games > 0) scoring ≥ 0.50 vs positional
    mid        the first checkpoint after `early` scoring ≥ 0.80 vs positional. After, because on
               6×6 the first trained checkpoint can clear both bars, and the demo needs four
               different players
    final      the last checkpoint

    Both bars are on the positional score because the score vs random saturates at once: on 8×8
    the first trained checkpoint (20k) already scores 0.98, so no bar on it spreads the ladder
    (decided Nov 29, before any N curve at 8×8 was looked at).

    ValueError if a milestone is never reached (or no checkpoint is left between early and final)."""
    rows = sorted(rows, key=lambda r: r["games"])
    if not rows or rows[0]["games"] != 0:
        raise ValueError("the log has no eval point at game 0")
    final = rows[-1]["games"]
    early = next(
        (r["games"] for r in rows if r["games"] > 0 and r["score_positional"] >= EARLY_POSITIONAL), None
    )
    if early is None or early >= final:
        raise ValueError(
            f"no trained checkpoint before the final one scores ≥ {EARLY_POSITIONAL} vs positional"
        )
    mid = next(
        (r["games"] for r in rows if early < r["games"] < final and r["score_positional"] >= MID_POSITIONAL),
        None,
    )
    if mid is None:
        raise ValueError(
            f"no checkpoint between early ({early}) and final scores ≥ {MID_POSITIONAL} vs positional"
        )
    return {"untrained": 0, "early": early, "mid": mid, "final": final}


def random_games(n: int, games: int, rng: np.random.Generator) -> list[list[tuple[engine.State, int]]]:
    """Uniformly random legal games: each a list of (state, action) for every ply, passes included,
    up to the terminal state."""
    out = []
    for _ in range(games):
        s, plies, done = engine.initial(n), [], False
        while not done:
            a = int(rng.choice(np.flatnonzero(engine.legal_mask(s))))
            plies.append((s, a))
            s, _, done = engine.step(s, a)
        out.append(plies)
    return out


def write_engine_fixtures(
    path: str | Path, sizes: Sequence[int] = (4, 6, 8), games: int = 100, seed: int = 0
) -> None:
    """Random games on every board size with every ply recorded (format above), for
    web/tests/engine.parity.test.ts. The web engine is size-generic, so it is checked on all three.
    100 games a size: ~2.8 MB (most of it 8×8), with hundreds of passes (4×4 games pass often)."""
    rng = np.random.default_rng(seed)
    fixture = []
    for n in sizes:
        for plies in random_games(n, games, rng):
            records = []
            for s, a in plies:
                s2, r, done = engine.step(s, a)
                records.append(
                    {
                        "board": engine.to_string(s),
                        "black_to_move": s.black_to_move,
                        "legal": np.flatnonzero(engine.legal_mask(s)).tolist(),
                        "action": a,
                        "next_board": engine.to_string(s2),
                        "next_black_to_move": s2.black_to_move,
                        "reward": r,
                        "done": done,
                    }
                )
            fixture.append({"n": n, "plies": records})
    _write_json(path, fixture, indent=None)


def write_model_fixtures(
    net: torch.nn.Module,
    path: str | Path,
    n: int,
    model: str,
    count: int = 100,
    seed: int = 0,
) -> None:
    """`count` positions from random games, at random plies, with the planes engine.to_planes builds
    and the net's Q-vectors (format above), for web/tests/model.parity.test.ts. `model` is the
    exported file the web side runs, relative to web/public."""
    rng = np.random.default_rng(seed)
    states = [plies[int(rng.integers(len(plies)))][0] for plies in random_games(n, count, rng)]
    planes = np.stack([engine.to_planes(s) for s in states])
    with torch.no_grad():
        q = net.eval()(torch.from_numpy(planes)).numpy()
    cases = [
        {
            "board": engine.to_string(s),
            "black_to_move": s.black_to_move,
            "planes": p.ravel().tolist(),
            "q": [float(x) for x in qs],
        }
        for s, p, qs in zip(states, planes, q, strict=True)
    ]
    _write_json(path, {"n": n, "model": model, "cases": cases}, indent=None)


def load_teaching_positions(path: str | Path) -> list[dict[str, Any]]:
    """Hand-picked demo positions (data/README.md format)."""
    return json.loads(Path(path).read_text())


def agent_id(cfg: Config) -> str:
    """The demo's id for a run's agent: "a" or "n", from its target."""
    return AGENT_IDS[cfg.target]


def agent_entry(
    cfg: Config,
    run_dir: str | Path,
    snapshots: dict[str, int],
    rows: Sequence[dict[str, Any]],
    calibration: evaluate.Calibration,
) -> dict[str, Any]:
    """One agent of the manifest (types.ts: AgentInfo): its run, its snapshot ladder (each with its
    logged scores vs random and positional, for the opponent picker), where its data files are, and
    its final net's value calibration (evaluate.value_calibration), which the About text quotes. Its
    `learning` entry starts empty; `make publish` (publish.py) fills it once a nightly version passes."""
    by_games = {r["games"]: r for r in rows}
    run_dir = Path(run_dir)
    ident = agent_id(cfg)
    return {
        "id": ident,
        "label": AGENT_LABELS[ident],
        "target": cfg.target,
        "sampling": cfg.sampling,
        "condition": f"{cfg.target}-{cfg.sampling}",
        "seed": cfg.seed,
        "run": f"{run_dir.parent.parent.name}/{run_dir.parent.name}/{run_dir.name}",
        "games": cfg.games,
        "board_size": cfg.board,
        "snapshots": [
            {
                "id": snap_id,
                "label": SNAPSHOT_LABELS[snap_id],
                "games": games,
                "model": f"models/{ident}/{snap_id}.onnx",
                "score_vs_random": by_games[games]["score_random"],
                "score_vs_positional": by_games[games]["score_positional"],
            }
            for snap_id, games in snapshots.items()
        ],
        "curves": f"data/{ident}/curves.json",
        "heatmaps": f"data/{ident}/heatmaps.json",
        "calibration": {
            "black_estimate": round(calibration.black_estimate, DECIMALS),
            "white_estimate": round(calibration.white_estimate, DECIMALS),
            "black_score": round(calibration.black_score, DECIMALS),
            "games": calibration.games,
        },
        "learning": None,  # the nightly fine-tuned version (spec §5.6), filled in by `make publish`
    }


def write_manifest(
    path: str | Path, agents: Sequence[dict[str, Any]], teaching_ids: Sequence[str], default_agent: str
) -> None:
    """web/public/data/manifest.json in the spec §5.2 format (types.ts: Manifest): the agents in the
    order given (the order of the picker), the one selected on load, and the teaching positions.
    ValueError for no agents, two of one target, mixed board sizes, or an unknown default."""
    ids = [a["id"] for a in agents]
    if not agents or len(set(ids)) != len(ids):
        raise ValueError(f"need one or more agents with different targets, got {ids}")
    sizes = {a["board_size"] for a in agents}
    if len(sizes) != 1:
        raise ValueError(f"the agents' runs are on different boards: {sorted(sizes)}")
    if default_agent not in ids:
        raise ValueError(f"default agent {default_agent!r} is not one of {ids}")
    manifest = {
        "board_size": sizes.pop(),
        "default_agent": default_agent,
        "agents": [{k: v for k, v in a.items() if k != "board_size"} for a in agents],
        "teaching_positions": list(teaching_ids),
    }
    _write_json(path, manifest)


def write_curves(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    """Learning curves for the demo: games vs score_random / score_greedy / score_positional /
    score_selfplay (the flat line of F3), one array per metric, null where an eval point lacks it."""
    rows = sorted(rows, key=lambda r: r["games"])
    curves: dict[str, list[Any]] = {"games": [r["games"] for r in rows]}
    for key in CURVE_KEYS:
        curves[key] = [r.get(key) for r in rows]
    _write_json(path, curves, indent=None)


def write_heatmaps(
    path: str | Path, run_dir: str | Path, cfg: Config, teaching: Sequence[dict[str, Any]]
) -> None:
    """Q-values of the legal moves for every checkpoint × teaching position, precomputed so the demo's
    checkpoint slider needs no inference:

        {"checkpoints": [games, ...],
         "positions": [{"id", "board", "black_to_move", "note", "legal": [action, ...],
                        "q": [[Q of each legal move] for each checkpoint]}, ...]}"""
    checkpoints = rundir.list_checkpoints(run_dir)
    states = [engine.from_string(t["board"], t["black_to_move"]) for t in teaching]
    if any(s.n != cfg.board for s in states):
        raise ValueError(f"teaching positions must be {cfg.board}×{cfg.board}")
    legal = [np.flatnonzero(engine.legal_mask(s)) for s in states]
    planes = torch.from_numpy(np.stack([engine.to_planes(s) for s in states])) if states else None
    q_by_position: list[list[list[float]]] = [[] for _ in states]
    for _, ckpt in checkpoints:
        if planes is None:
            break
        with torch.no_grad():
            q = nets.load_net(ckpt, cfg)(planes).numpy()
        for i, moves in enumerate(legal):
            q_by_position[i].append(np.round(q[i, moves], DECIMALS).tolist())
    positions = [
        {
            "id": t["id"],
            "board": t["board"],
            "black_to_move": t["black_to_move"],
            "note": t.get("note", ""),
            "legal": moves.tolist(),
            "q": qs,
        }
        for t, moves, qs in zip(teaching, legal, q_by_position, strict=True)
    ]
    _write_json(path, {"checkpoints": [g for g, _ in checkpoints], "positions": positions}, indent=None)


def _write_json(path: str | Path, obj: Any, indent: int | None = 1) -> None:
    Path(path).write_text(json.dumps(obj, indent=indent, separators=None if indent else (",", ":")) + "\n")
