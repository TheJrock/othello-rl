"""Position-level checkpoint regret, adapted from MADRID (Samvelyan et al., AAMAS 2024; spec §4.7).

    reg_R(θ) = V^θ(R, T) − V^θ(T, T)

θ is a position with a side to move (MADRID's "level"), T is the target agent (a final checkpoint),
and R is a reference policy. V^θ(X, T) is the final outcome (+1 / 0 / −1) for the side to move at θ
when X plays that side and T plays the other. With greedy agents each V is one deterministic game,
so no repeats are needed (MADRID used 4 because football is stochastic). The random player is the
one stochastic reference: its V is a single draw.

Reference sets (spec D8):
    self-history  every trained checkpoint of T's own run before the final one (T itself, whose
                  regret is 0 by definition). Measures forgetting, but is biased toward pool
                  agents, which trained against exactly these checkpoints.
    held-out      the heuristic players + every 5th trained checkpoint of every *other* run,
                  counted back from its final one (so the finals are in). The same set for every T
                  up to which run is left out; this is the fair cross-condition comparison.

The untrained net is never a reference: it is an arbitrary fixed policy, not a point in training
(scripts/crossplay.py leaves it out for the same reason).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import nets, rundir, solver
from .engine import State, initial, is_terminal, legal_mask, legal_moves, pass_action, step
from .evaluate import reference_players
from .players import NetPlayer, Player
from .selfplay import play_games


def position_values(x: Player, t: Player, positions: Sequence[State], rng: np.random.Generator) -> np.ndarray:
    """V^θ(X, T) for every θ: X plays the side to move at θ, T the other side. Batched through
    selfplay.play_games. int8 array, one entry per position."""
    positions = list(positions)
    if not positions:
        return np.zeros(0, dtype=np.int8)
    black = [x if s.black_to_move else t for s in positions]
    white = [t if s.black_to_move else x for s in positions]
    trajectories = play_games(black, white, positions, rng)
    return np.array(
        [traj.outcome_for(s.black_to_move) for traj, s in zip(trajectories, positions, strict=True)],
        dtype=np.int8,
    )


def regret_matrix(
    target: Player,
    references: dict[str, Player],
    positions: Sequence[State],
    rng: np.random.Generator,
    v_tt: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    """(names, R) with R[i, j] = reg_{names[i]}(θ_j), int8 in −2..2. V^θ(T, T) is computed once
    (or passed in as `v_tt`, so several reference sets can share it)."""
    if v_tt is None:
        v_tt = position_values(target, target, positions, rng)
    names = list(references)
    rows = [
        position_values(references[name], target, positions, rng).astype(np.int16) - v_tt for name in names
    ]
    return names, np.array(rows, dtype=np.int8).reshape(len(names), len(v_tt))


def _trained_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    return [c for c in rundir.list_checkpoints(run_dir) if c[0] > 0]


def _every_from_end(items: list, every: int) -> list:
    """Every `every`-th item counted back from the last one (which is always in), in order."""
    return items[::-1][::every][::-1]


def _net_player(run_dir: Path, path: Path, name: str) -> NetPlayer:
    net = nets.load_net(path, rundir.load_run_config(run_dir))
    return NetPlayer(net, epsilon=0.0, device="cpu", name=name)


def self_history_checkpoints(run_dir: str | Path, every: int = 1) -> list[tuple[str, Path, Path]]:
    """(name, run, checkpoint path) for every `every`-th trained checkpoint of this run before its
    final one (counted back from the final, so the latest are always in), named "self@g<games>"."""
    run_dir = Path(run_dir)
    earlier = _trained_checkpoints(run_dir)[:-1]
    return [(f"self@g{games}", run_dir, path) for games, path in _every_from_end(earlier, every)]


def heldout_checkpoints(
    target_run: str | Path, all_runs: Sequence[Path], every: int = 5
) -> list[tuple[str, Path, Path]]:
    """(name, run, checkpoint path) for every `every`-th trained checkpoint of every run in
    `all_runs` except `target_run`, counted back from each run's final one (so every final is in),
    named "<target>-<sampling>/seed<k>@g<games>"."""
    target_run = Path(target_run).resolve()
    picked = []
    for run in map(Path, all_runs):
        if run.resolve() == target_run:
            continue
        for games, path in _every_from_end(_trained_checkpoints(run), every):
            picked.append((f"{run.parent.name}/{run.name}@g{games}", run, path))
    return picked


def self_history_references(run_dir: str | Path, every: int = 1) -> dict[str, Player]:
    """Greedy NetPlayers for self_history_checkpoints, by name."""
    return {
        name: _net_player(run, path, name) for name, run, path in self_history_checkpoints(run_dir, every)
    }


def heldout_references(
    target_run: str | Path, all_runs: Sequence[Path], n: int, every: int = 5
) -> dict[str, Player]:
    """The 3 heuristic players, then greedy NetPlayers for heldout_checkpoints, by name."""
    refs: dict[str, Player] = dict(reference_players(n))
    for name, run, path in heldout_checkpoints(target_run, all_runs, every):
        refs[name] = _net_player(run, path, name)
    return refs


def true_regret_4x4(
    target: Player,
    positions: Sequence[State],
    table: solver.Table,
    rng: np.random.Generator,
    v_tt: np.ndarray | None = None,
) -> np.ndarray:
    """V^θ(π*, T) − V^θ(T, T) with π* = solver.PerfectPlayer(table). Something MADRID can't compute
    in football: compare it with the max over checkpoint references to see how much true regret the
    checkpoints recover (F8). π* guarantees at least the game value V*(θ) against any T, so this is
    ≥ V*(θ) − V^θ(T, T): positive wherever T throws away a result it should have kept."""
    if v_tt is None:
        v_tt = position_values(target, target, positions, rng)
    perfect = position_values(solver.PerfectPlayer(table), target, positions, rng)
    return (perfect.astype(np.int16) - v_tt).astype(np.int8)


# --- positions ------------------------------------------------------------------------------------


def empties(s: State) -> int:
    return s.n * s.n - (s.me | s.opp).bit_count()


def disc_differential(s: State) -> int:
    """Discs of the side to move minus the other side's."""
    return s.me.bit_count() - s.opp.bit_count()


def sample_positions(
    n: int, count: int, min_empties: int, max_empties: int, seed: int, p_random: float = 0.25
) -> list[State]:
    """Distinct non-terminal positions spread evenly over min..max empties (count // levels each,
    the first count % levels levels one more), taken from games among the reference players with
    random moves mixed in for variety: each game pairs two of random / greedy / positional, and each
    move is uniformly random with probability p_random. Checkpoints play no part, so the set
    favours no run or condition. Used once to build data/regret_positions_6x6.json.

    Games are played until every level has its quota of candidates (at least 500 games, so the
    sample isn't just the first lines found), then each level's quota is drawn uniformly from its
    candidates. Raises ValueError if a level stays short after 50 × count games."""
    rng = np.random.default_rng(seed)
    players = list(reference_players(n).values())
    levels = list(range(min_empties, max_empties + 1))
    quota = {e: count // len(levels) + (i < count % len(levels)) for i, e in enumerate(levels)}
    candidates: dict[int, list[State]] = {e: [] for e in levels}
    seen: set[State] = set()
    games = 0
    while games < 500 or any(len(candidates[e]) < quota[e] for e in levels):
        if games >= 50 * count:
            short = {e: len(candidates[e]) for e in levels if len(candidates[e]) < quota[e]}
            raise ValueError(f"after {games} games, too few positions at these empties: {short}")
        black, white = (players[i] for i in rng.integers(len(players), size=2))
        s = initial(n)
        while not is_terminal(s):
            if (e := empties(s)) in candidates and s not in seen:
                seen.add(s)
                candidates[e].append(s)
            if legal_moves(s) == 0:
                s = step(s, pass_action(n))[0]
                continue
            if rng.random() < p_random:
                action = int(rng.choice(np.flatnonzero(legal_mask(s))))
            else:
                action = (black if s.black_to_move else white).act([s], rng)[0]
            s = step(s, action)[0]
        games += 1
    picked: list[State] = []
    for e in levels:
        idx = np.sort(rng.choice(len(candidates[e]), quota[e], replace=False))
        picked += [candidates[e][i] for i in idx]
    return picked


# --- files (scripts/regret.py writes them, analyze.py reads them) -----------------------------------


def save_regret_file(path: str | Path, arrays: dict[str, Any], meta: dict[str, Any]) -> None:
    """One compressed .npz: the arrays, name lists as fixed-width strings (so loading needs no
    pickle), and `meta` as a JSON string. Written to a temporary file and renamed, so a reader
    never sees half a file."""
    path = Path(path)
    out = {k: np.array(v, dtype=str) if k.endswith("_names") else np.asarray(v) for k, v in arrays.items()}
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:  # a file object, so numpy doesn't append ".npz" to the name
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **out)
    tmp.replace(path)


def load_regret_file(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """(arrays, meta) as save_regret_file wrote them, with the name arrays back as lists."""
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k].tolist() if k.endswith("_names") else f[k] for k in f.files if k != "meta"}
        return arrays, json.loads(str(f["meta"]))


# --- summaries ------------------------------------------------------------------------------------


def summarize(R: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """frac_positive: share of positions where any reference has regret > 0.
    mean_max: mean over positions of max_i R[i, θ].
    by_reference: {name: mean regret} (MADRID Fig. 4b analog).
    Both of the first two grow with the number of references (a max over more of them), so compare
    them only across targets measured against equally many references."""
    if len(names) != R.shape[0] or R.shape[0] == 0:
        raise ValueError(
            f"need one row of R per reference name, got {R.shape[0]} rows for {len(names)} names"
        )
    best = R.max(axis=0)
    return {
        "frac_positive": float(np.mean(best > 0)),
        "mean_max": float(best.mean()),
        "by_reference": {name: float(row.mean()) for name, row in zip(names, R, strict=True)},
    }


def regret_grid(
    empties: np.ndarray,
    disc_diff: np.ndarray,
    values: np.ndarray,
    empties_bins: np.ndarray,
    diff_bins: np.ndarray,
    min_count: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """(mean of `values` per (empties × disc-differential) cell, positions per cell): MADRID's
    Fig. 6 analog, with `values` usually each position's max regret. Cells with fewer than
    `min_count` positions are NaN. The bins are edges, as in np.histogram2d (the last bin includes
    its right edge); positions outside them are left out. Both arrays have shape
    (len(empties_bins) − 1, len(diff_bins) − 1)."""
    e, d = np.asarray(empties, dtype=float), np.asarray(disc_diff, dtype=float)
    bins = [np.asarray(empties_bins, dtype=float), np.asarray(diff_bins, dtype=float)]
    totals, _, _ = np.histogram2d(e, d, bins=bins, weights=np.asarray(values, dtype=float))
    counts, _, _ = np.histogram2d(e, d, bins=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts >= max(min_count, 1), totals / counts, np.nan), counts.astype(int)


def recovery(R: np.ndarray, lost: np.ndarray, ks: Sequence[int]) -> np.ndarray:
    """For each k, the expected share of the `lost` positions (a boolean mask, e.g. true regret > 0)
    where at least one of k references, drawn uniformly without replacement from R's rows, has
    regret > 0 (F8). Exact, not sampled: if m of the n references find a position, k of them all
    miss it with probability C(n − m, k) / C(n, k)."""
    n = R.shape[0]
    if any(not 1 <= k <= n for k in ks):
        raise ValueError(f"every k must be in 1..{n}, got {list(ks)}")
    m = (R[:, np.asarray(lost, dtype=bool)] > 0).sum(axis=0)
    if m.size == 0:
        return np.full(len(ks), np.nan)
    return np.array([1 - np.mean([math.comb(n - mi, k) / math.comb(n, k) for mi in m]) for k in ks])
