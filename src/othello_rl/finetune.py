"""One night of fine-tuning for one copy of a demo agent (spec §5.6). scripts/nightly.py runs the
four copies in parallel; this module is one of them:

    python -m othello_rl.finetune --copy n-visitor --hours 5 --device mps

Copies: a-visitor, a-control, n-visitor, n-control. Each starts from its agent's final checkpoint
(the run named in web/public/data/manifest.json) and never changes that checkpoint. Visitor copies
draw a share p of every batch from the visitors' games, p = V / (V + O) with V and O the sizes of
the visitor buffer and the copy's own buffer, so every stored transition is equally likely to be
drawn (no reweighting, spec §5.6). Controls use p = 0.

    runs/ft-8x8/<copy>/
        copy.json                which agent and arm, and the source run (fixed on night 1)
        nights/0001/             one complete night: ckpt.pt, log.jsonl, eval.json, meta.json,
                                 config.yaml
        nights/0002/state/       the full training state after the latest complete night: online
                                 and target weights, Adam, the own replay buffer, counters (spec
                                 §5.6). Only the latest night keeps one (~2.8 GB on 8×8).
        nights/0003.partial/     a night in progress
        nights/0003.failed-<t>/  a night that was cut short: kept for a look, never used

A night is atomic: everything, its state included, is written into `<night>.partial/`, and one rename
makes it complete. A night that's cut short (sleep, crash, power) leaves the previous night, and its
state, untouched; the next start picks up from there.
"""

from __future__ import annotations

import argparse
import copy as copy_module
import json
import math
import shutil
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from . import evaluate, nets, pool, rundir, selfplay, targets, train
from .config import Config
from .engine import State, initial, is_terminal, legal_mask, step, transform_state
from .players import NetPlayer, PositionalPlayer
from .replay import Batch, ReplayBuffer
from .visitor import GAMES_FILE, VisitorData, agent_positions_in_lost_games

ROOT = Path("runs/ft-8x8")
MANIFEST = Path("web/public/data/manifest.json")
PUBLISHED_FILE = "published.json"  # in ROOT: {agent id: {"checkpoint": path, ...}}, written on publish
ARMS = ("visitor", "control")
AGENTS = ("a", "n")
COPIES = tuple(f"{a}-{arm}" for a in AGENTS for arm in ARMS)

WARMUP_TRANSITIONS = 1_000_000  # own-buffer fill before the first gradient step of a fresh start
VISITOR_CAPACITY = 1_000_000  # transitions; the visitor buffer never evicts during this project
LOG_EVERY = 20_000  # games between training log rows (the source runs' eval_every on 8×8)
GATE_OPENINGS = 200  # the gate's bank: the first 200 of the 6-ply 8×8 bank, i.e. 400 games
GATE_PLIES = 6  # its openings' random plies: 4 + 6 discs
GATE_SCORE = (
    0.55  # AlphaGo Zero's bar: the mean over GATE_SETS against the published version and the original
)
CONFIRM_PLIES = 8  # the second and third sets' openings: 4 + 8 discs, so none is a gate opening
CONFIRM_SEED = 1  # the second set
THIRD_SEED = 2  # the third set (added Dec 12)
GATE_SETS = ("gate", "second", "third")
TEST_SEED = 3  # the test set (added Dec 12): the site's score against the original, never a decision
GATE_SE = 2.0  # positional may fall at most this many SE of the difference
LIEVAART_LEVEL = 3  # hewgill's Hard; measured every night, never used for a decision
ROLLBACK_SCORE = (
    0.45  # the mean over GATE_SETS vs the published version (the initial snapshot until a publish) ...
)
ROLLBACK_NIGHTS = 3  # ... this many complete nights running


# --- copies and paths ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CopyInfo:
    name: str  # e.g. "n-visitor"
    agent: str  # "a" | "n"
    arm: str  # "visitor" | "control"
    source: str  # the source run directory, e.g. "runs/e6-8x8/negamax-naive/seed1"

    def to_json(self) -> dict[str, str]:
        return {"name": self.name, "agent": self.agent, "arm": self.arm, "source": self.source}


def source_runs(manifest: str | Path = MANIFEST, runs_root: str | Path = "runs") -> dict[str, str]:
    """{agent id: run directory} for the demo's agents, from the site's manifest."""
    data = json.loads(Path(manifest).read_text())
    return {a["id"]: str(Path(runs_root) / a["run"]) for a in data["agents"]}


def copy_info(
    root: Path, name: str, manifest: str | Path = MANIFEST, runs_root: str | Path = "runs"
) -> CopyInfo:
    """The copy's identity. Night 1 resolves the source run from the manifest and writes copy.json;
    every later night reads copy.json, so a later manifest change can't switch a copy's source."""
    if name not in COPIES:
        raise ValueError(f"unknown copy {name!r}; expected one of {COPIES}")
    path = root / name / "copy.json"
    if path.exists():
        return CopyInfo(**json.loads(path.read_text()))
    agent, arm = name.split("-")
    info = CopyInfo(name, agent, arm, source_runs(manifest, runs_root)[agent])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info.to_json(), indent=2) + "\n")
    return info


def night_dirs(copy_dir: Path) -> list[Path]:
    """Complete nights, oldest first."""
    nights = copy_dir / "nights"
    return sorted(p for p in nights.glob("[0-9][0-9][0-9][0-9]") if p.is_dir()) if nights.exists() else []


def recover(copy_dir: Path) -> list[str]:
    """Tidy up before a night starts; return what was done, for the report.

    - `nights/<k>.partial/` is a night that was cut short: rename it `<k>.failed-<time>/`, kept for a
      look but never used, and delete its half-written state to free the disk.
    - Only the latest complete night keeps its state; older ones (left if a run stopped between the
      rename and the clean-up) are deleted.
    """
    notes = []
    nights = copy_dir / "nights"
    if not nights.exists():
        return notes
    for partial in sorted(nights.glob("*.partial")):
        shutil.rmtree(partial / "state", ignore_errors=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        k = partial.name.removesuffix(".partial")
        partial.rename(partial.with_name(f"{k}.failed-{stamp}"))
        notes.append(
            f"night {k} was cut short; kept as {k}.failed-{stamp}, and training continues from the night before"
        )
    for old in night_dirs(copy_dir)[:-1]:
        if (old / "state").exists():
            shutil.rmtree(old / "state")
    return notes


# --- training state -----------------------------------------------------------------------------


@dataclass
class TrainState:
    online: nn.Module
    target_net: nn.Module
    opt: torch.optim.Optimizer
    buffer: ReplayBuffer
    games: int = 0  # fine-tuning games so far, all nights
    grad_steps: int = 0  # fine-tuning gradient steps so far, all nights
    night: int = 0  # the last complete night this state belongs to (0 = fresh)


def fresh_state(cfg: Config, weights: str | Path) -> TrainState:
    """A new start from a checkpoint: its weights in both networks, a fresh Adam, an empty buffer."""
    online = nets.load_net(weights, cfg).to(cfg.device).train()
    target_net = copy_module.deepcopy(online).requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    return TrainState(online, target_net, opt, ReplayBuffer(cfg.replay_capacity, cfg.board, seed=cfg.seed))


def save_state(state: TrainState, path: Path) -> None:
    """Write the full state to `path` (a new directory), with a DONE marker written last."""
    path.mkdir(parents=True)
    torch.save(
        {
            "online": state.online.state_dict(),
            "target": state.target_net.state_dict(),
            "opt": state.opt.state_dict(),
            "games": state.games,
            "grad_steps": state.grad_steps,
            "night": state.night,
        },
        path / "nets.pt",
    )
    buf = state.buffer
    (path / "buffer").mkdir()
    for name in ("s", "a", "r", "s2", "mask2", "done"):
        np.save(path / "buffer" / f"{name}.npy", getattr(buf, name)[: buf.size])
    (path / "buffer" / "meta.json").write_text(json.dumps({"size": buf.size, "ptr": buf.ptr}))
    (path / "DONE").write_text("")


def load_state(path: Path, cfg: Config) -> TrainState:
    if not (path / "DONE").exists():
        raise FileNotFoundError(f"{path} has no complete training state")
    data = torch.load(path / "nets.pt", map_location=cfg.device, weights_only=True)
    online = nets.build_net(cfg).to(cfg.device)
    online.load_state_dict(data["online"])
    target_net = nets.build_net(cfg).to(cfg.device).requires_grad_(False)
    target_net.load_state_dict(data["target"])
    opt = torch.optim.Adam(online.parameters(), lr=cfg.lr)
    opt.load_state_dict(data["opt"])
    buf = ReplayBuffer(cfg.replay_capacity, cfg.board, seed=cfg.seed)
    meta = json.loads((path / "buffer" / "meta.json").read_text())
    for name in ("s", "a", "r", "s2", "mask2", "done"):
        arr = np.load(path / "buffer" / f"{name}.npy")
        getattr(buf, name)[: len(arr)] = arr
    buf.size, buf.ptr = meta["size"], meta["ptr"]
    return TrainState(online.train(), target_net, opt, buf, data["games"], data["grad_steps"], data["night"])


# --- sampling -----------------------------------------------------------------------------------


def visitor_share(visitor_size: int, own_size: int) -> float:
    """p = V / (V + O): every transition in either buffer equally likely (spec §5.6)."""
    return visitor_size / (visitor_size + own_size) if visitor_size else 0.0


def concat_batches(parts: Sequence[Batch]) -> Batch:
    if len(parts) == 1:
        return parts[0]
    return Batch(*(torch.cat([getattr(p, f) for p in parts]) for f in ("s", "a", "r", "s2", "mask2", "done")))


def mixed_batch(
    own: ReplayBuffer,
    visitor: ReplayBuffer | None,
    batch_size: int,
    rng: np.random.Generator,
    augment: bool,
    device: str,
) -> tuple[Batch, int]:
    """A batch with each row drawn from the visitor buffer with probability p (visitor_share), else
    from the copy's own buffer. Returns the batch and the number of visitor rows."""
    v = len(visitor) if visitor is not None else 0
    k = int(rng.binomial(batch_size, visitor_share(v, len(own)))) if v else 0
    parts = []
    if batch_size - k:
        parts.append(own.sample(batch_size - k, augment, device))
    if k:
        parts.append(visitor.sample(k, augment, device))
    return concat_batches(parts), k


def visitor_buffer(data: VisitorData, cfg: Config, seed: int) -> ReplayBuffer | None:
    """The training transitions in a buffer sized to hold them all, newest kept if they ever exceed
    VISITOR_CAPACITY (games are in arrival order)."""
    if not data.train:
        return None
    buf = ReplayBuffer(min(len(data.train), VISITOR_CAPACITY), cfg.board, seed=seed)
    buf.extend(data.train)
    return buf


# --- training -----------------------------------------------------------------------------------


def train_night(
    state: TrainState,
    cfg: Config,
    sampler: pool.OpponentSampler,
    learner: NetPlayer,
    visitor: ReplayBuffer | None,
    seconds: float,
    warmup: int,
    rng: np.random.Generator,
    log_path: Path,
    log_every: int = LOG_EVERY,
) -> dict[str, Any]:
    """Self-play rounds and gradient steps until `seconds` have passed (checked between rounds).

    Until the own buffer holds `warmup` transitions, rounds only fill it (no gradient steps): a fresh
    start would otherwise overfit its first few games. Returns the night's totals for meta.json."""
    start = time.perf_counter()
    games = steps = pending = visitor_rows = collected = warmup_collected = 0
    sums: defaultdict[str, float] = defaultdict(float)
    window_games = 0
    step_info: defaultdict[str, list[float]] = defaultdict(list)
    shares: list[float] = []
    warm = len(state.buffer) >= warmup
    next_log = log_every

    with rundir.JsonlLogger(log_path) as logger:

        def log_row() -> None:
            nonlocal window_games
            row: dict[str, Any] = {
                "games": state.games,
                "night_games": games,
                "grad_steps": state.grad_steps,
                "buffer": len(state.buffer),
                "visitor_buffer": len(visitor) if visitor is not None else 0,
                **{k: v / window_games for k, v in sums.items() if window_games},
                **{k: float(np.mean(v)) for k, v in step_info.items()},
                **sampler.stats(),
                "wall_time": time.perf_counter() - start,
            }
            logger.log(row)
            print(train._format_row(row), flush=True)
            sums.clear()
            step_info.clear()
            window_games = 0

        while time.perf_counter() - start < seconds:
            n = cfg.parallel_games
            transitions, stats = selfplay.collect(
                learner, sampler.opponents(cfg.pool_groups, rng), n, cfg, rng
            )
            state.buffer.extend(transitions)
            games += n
            state.games += n
            window_games += n
            collected += len(transitions)
            for k, v in stats.items():
                sums[k] += v * n
            if not warm:
                warmup_collected += len(transitions)
                warm = len(state.buffer) >= warmup
                pending = 0  # no burst of steps for the warm-up's transitions
            else:
                pending += len(transitions)
            while warm and pending >= cfg.transitions_per_grad_step and len(state.buffer) >= cfg.batch_size:
                pending -= cfg.transitions_per_grad_step
                batch, k = mixed_batch(state.buffer, visitor, cfg.batch_size, rng, cfg.augment, cfg.device)
                visitor_rows += k
                shares.append(visitor_share(len(visitor) if visitor is not None else 0, len(state.buffer)))
                loss, info = targets.td_loss(state.online, state.target_net, batch, cfg.target)
                state.opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(state.online.parameters(), cfg.grad_clip)
                state.opt.step()
                steps += 1
                state.grad_steps += 1
                if state.grad_steps % cfg.target_update_every == 0:
                    state.target_net.load_state_dict(state.online.state_dict())
                for k2, v in info.items():
                    step_info[k2].append(v)
                step_info["grad_norm"].append(float(grad_norm))
                if not math.isfinite(info["loss"]):
                    raise FloatingPointError(f"non-finite loss at fine-tuning step {state.grad_steps}")
            if games >= next_log:
                log_row()
                next_log += log_every
        if window_games:
            log_row()
    return {
        "games": games,
        "grad_steps": steps,
        "transitions": collected,
        "warmup_transitions": warmup_collected,  # collected before the first gradient step
        "seconds": time.perf_counter() - start,
        "visitor_rows": visitor_rows,
        "visitor_share_mean": float(np.mean(shares)) if shares else 0.0,
        "warm": warm,
    }


# --- evaluation ---------------------------------------------------------------------------------


def gate_bank(n: int, openings: int = GATE_OPENINGS) -> list:
    """The gate's openings: the first `openings` of the same seeded 6-ply bank as data/openings_8x8.json
    (opening_bank appends in a fixed order, so its first 100 are exactly that file)."""
    return evaluate.opening_bank(n, plies=GATE_PLIES, count=openings, seed=0)


def symmetry_key(s: State) -> tuple[int, int, bool]:
    """The same key for a position and its images under the board's 8 symmetries."""
    me, opp = min((t.me, t.opp) for t in (transform_state(s, k) for k in range(8)))
    return me, opp, s.black_to_move


def _discs(s: State) -> int:
    return (s.me | s.opp).bit_count()


def reachable_keys(starts: Sequence[State], discs: int) -> set[tuple[int, int, bool]]:
    """symmetry_key of every position with `discs` discs that a game from one of `starts` can reach.
    Each move adds one disc and a pass none, so this is every line of play up to that count."""
    keys: set[tuple[int, int, bool]] = set()
    frontier = list(starts)
    while frontier:
        s = frontier.pop()
        for a in np.flatnonzero(legal_mask(s)):
            t = step(s, int(a))[0]
            if _discs(t) == discs:
                keys.add(symmetry_key(t))
            elif _discs(t) < discs:  # after a pass
                frontier.append(t)
    return keys


def confirm_bank(
    n: int,
    openings: int = GATE_OPENINGS,
    gate_openings: int = GATE_OPENINGS,
    seed: int | None = None,
    exclude: frozenset | set = frozenset(),
) -> list[State]:
    """The gate's second opening set (spec §5.6): `openings` positions after CONFIRM_PLIES random
    plies with no pass among them, distinct up to the board's symmetries. Seeded (CONFIRM_SEED unless
    `seed`): the same every night.

    None can be a gate opening, any experiment's or E9's (data/openings_8x8.json is the gate's first
    100), or a play API opening: those have 4 + 6 discs and these 4 + 8. And none is, even as a mirror
    image, a position a game from a gate opening can reach, so no gate game passes through one and this
    set never replays part of the first. Nor is any in `exclude` (symmetry keys): third_bank's way of
    keeping clear of this set."""
    discs = 4 + CONFIRM_PLIES
    near = reachable_keys(gate_bank(n, gate_openings), discs) | set(exclude)
    rng = np.random.default_rng(CONFIRM_SEED if seed is None else seed)
    bank: list[State] = []
    seen: set[tuple[int, int, bool]] = set()
    max_tries = 100 * openings
    for _ in range(max_tries):
        s = initial(n)
        for _ in range(CONFIRM_PLIES):
            legal = np.flatnonzero(legal_mask(s))
            if legal.size == 0:  # the game ended
                break
            s = step(s, int(rng.choice(legal)))[0]
        else:
            key = symmetry_key(s)
            if _discs(s) == discs and not is_terminal(s) and key not in near and key not in seen:
                seen.add(key)
                bank.append(s)
                if len(bank) == openings:
                    return bank
    raise ValueError(
        f"found only {len(bank)} of {openings} {CONFIRM_PLIES}-ply openings in {max_tries} tries"
    )


def third_bank(n: int, openings: int = GATE_OPENINGS, gate_openings: int = GATE_OPENINGS) -> list[State]:
    """The gate's third opening set (added Dec 12): built like the second with THIRD_SEED, and sharing
    no position with it, even mirrored. (A 12-disc opening can't reach another 12-disc position, so
    that's all it takes for no game to overlap.)"""
    second = {symmetry_key(s) for s in confirm_bank(n, openings, gate_openings)}
    return confirm_bank(n, openings, gate_openings, seed=THIRD_SEED, exclude=second)


def testing_bank(n: int, gate_openings: int = GATE_OPENINGS) -> list[State]:
    """The test set (added Dec 12): len(GATE_SETS) × `gate_openings` openings (600 on 8×8, so 1,200
    games, as many as the gate's mean), built like the second set with TEST_SEED and sharing no
    position with the second or third, even mirrored, so no game overlaps any of the gate's. Only
    `make publish` plays it, after a version has passed: its score against the original is the number
    on the site, from games no decision ever saw (publish.testing_match)."""
    gate = gate_sets(n, gate_openings)
    taken = {symmetry_key(s) for name in ("second", "third") for s in gate[name]}
    count = len(GATE_SETS) * gate_openings
    return confirm_bank(n, count, gate_openings, seed=TEST_SEED, exclude=taken)


def gate_sets(n: int, openings: int = GATE_OPENINGS) -> dict[str, list[State]]:
    """The gate's three opening sets, by name (GATE_SETS), `openings` each: 2 × `openings` games a match."""
    return {
        "gate": gate_bank(n, openings),
        "second": confirm_bank(n, openings, openings),
        "third": third_bank(n, openings, openings),
    }


def pooled(matches: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Several matches' results as one: the score over all their games (so the mean of the matches'
    scores when they're the same size), with its Wilson interval."""
    w, d, l_ = (sum(m[k] for m in matches) for k in ("wins", "draws", "losses"))
    stats = evaluate.MatchStats(w, d, l_)
    return {
        "score": stats.score,
        "games": stats.games,
        "wins": w,
        "draws": d,
        "losses": l_,
        "ci": list(stats.ci()),
    }


def match(p1: Any, p2: Any, openings: Sequence, rng: np.random.Generator) -> dict[str, Any]:
    m = evaluate.play_match(p1, p2, openings, rng)
    return {
        "score": m.score,
        "games": m.games,
        "wins": m.wins,
        "draws": m.draws,
        "losses": m.losses,
        "ci": list(m.ci()),
    }


def gate_decision(
    vs_published: float, vs_original: float, pos_copy: float, pos_published: float, games: int
) -> dict[str, Any]:
    """The gate (spec §5.6; this form since Dec 12). It passes if the copy's mean over the three
    opening sets (GATE_SETS) is ≥ GATE_SCORE against the published version (`vs_published`) and against
    the original (`vs_original`; the same match until a publish), and its score against positional on
    the gate's set is no more than GATE_SE SE of the difference below the published version's.

    Nights before Dec 12 were gated by two checks against the published version alone: ≥ GATE_SCORE on
    the gate's set, then on the second set. Their eval.json has `first_passed` and `confirm` instead of
    `vs_original`, and `make publish` no longer takes them."""
    se = math.sqrt((pos_copy * (1 - pos_copy) + pos_published * (1 - pos_published)) / games)
    floor = pos_published - GATE_SE * se
    return {
        "passed": vs_published >= GATE_SCORE and vs_original >= GATE_SCORE and pos_copy >= floor,
        "sets": list(GATE_SETS),
        "h2h": vs_published,
        "vs_original": vs_original,
        "h2h_bar": GATE_SCORE,
        "positional": pos_copy,
        "positional_published": pos_published,
        "positional_floor": floor,
    }


def bellman_residual(
    net: nn.Module, transitions: Sequence, mode: str, device: str, batch: int = 4096
) -> float | None:
    """Mean Huber TD error of a net on fixed transitions, with the net as its own target (no D4
    transform): how far its values are from consistent with the held-out games."""
    if not transitions:
        return None
    buf = ReplayBuffer(len(transitions), transitions[0].s.shape[-1])
    buf.extend(transitions)
    total = 0.0
    with torch.no_grad():
        for lo in range(0, len(buf), batch):
            idx = np.arange(lo, min(lo + batch, len(buf)))
            b = Batch(
                *(
                    torch.from_numpy(getattr(buf, f)[idx]).to(device=device, dtype=dt)
                    for f, dt in (
                        ("s", torch.float32),
                        ("a", torch.int64),
                        ("r", torch.float32),
                        ("s2", torch.float32),
                        ("mask2", torch.bool),
                        ("done", torch.bool),
                    )
                )
            )
            loss, _ = targets.td_loss(net, net, b, mode)
            total += loss.item() * len(idx)
    return total / len(buf)


def repeat_rate(player: NetPlayer, positions: Sequence[tuple[Any, int]]) -> float | None:
    """Share of the agent's moves in held-out lost games that this net would still play (greedy)."""
    if not positions:
        return None
    states = [s for s, _ in positions]
    q = player.q_values(states)
    masks = np.stack([legal_mask(s) for s in states])
    choice = np.where(masks, q, -np.inf).argmax(axis=1)
    return float(np.mean(choice == np.array([a for _, a in positions])))


def evaluate_night(
    net: nn.Module,
    cfg: Config,
    info: CopyInfo,
    initial_ckpt: Path,
    published_ckpt: Path,
    data: VisitorData | None,
    rng: np.random.Generator,
    openings: int = GATE_OPENINGS,
    lievaart: bool = True,
) -> dict[str, Any]:
    """The night's evals (spec §5.6). Everything is logged for all four copies: each plays the original
    on all three of the gate's opening sets. Only visitor copies play the published version on them
    too and get a gate decision. Lievaart and the start games against the published version are
    measured, never used for a decision."""
    device = cfg.device
    me = NetPlayer(net.eval(), epsilon=0.0, device=device, name=info.name)
    initial_net = nets.load_net(initial_ckpt, cfg).to(device)
    original = NetPlayer(initial_net, device=device)
    sets = gate_sets(cfg.board, openings)
    bank = sets["gate"]
    positional = PositionalPlayer(cfg.board)
    out: dict[str, Any] = {"openings": len(bank)}
    out["vs_initial"] = match(me, original, bank, rng)
    out["vs_positional"] = match(me, positional, bank, rng)
    same = Path(published_ckpt).resolve() == Path(initial_ckpt).resolve()
    published_net = initial_net if same else nets.load_net(published_ckpt, cfg).to(device)
    pub = NetPlayer(published_net, device=device)
    if info.arm == "visitor":
        out["published"] = str(published_ckpt)
        out["vs_published"] = out["vs_initial"] if same else match(me, pub, bank, rng)
        out["published_vs_positional"] = match(pub, positional, bank, rng)
    if lievaart and cfg.board == 8:
        from .lievaart import LievaartPlayer

        engine_player = LievaartPlayer(LIEVAART_LEVEL)
        out["lievaart"] = {
            "level": LIEVAART_LEVEL,
            "bank": match(me, engine_player, evaluate.load_states(cfg.openings), rng),
            "start": match(me, engine_player, [initial(cfg.board)], rng),
        }
    # The other two opening sets, which no game from the gate's set reaches: against the original for
    # every copy, and against the published version for a visitor copy when that's another net. After
    # the matches above, so they draw what they always did.
    out["vs_initial_sets"] = {
        name: out["vs_initial"] if name == "gate" else match(me, original, sets[name], rng)
        for name in GATE_SETS
    }
    out["vs_initial_mean"] = pooled(list(out["vs_initial_sets"].values()))
    if info.arm == "visitor":
        if same:
            out["vs_published_sets"], out["vs_published_mean"] = (
                out["vs_initial_sets"],
                out["vs_initial_mean"],
            )
        else:
            out["vs_published_sets"] = {
                name: out["vs_published"] if name == "gate" else match(me, pub, sets[name], rng)
                for name in GATE_SETS
            }
            out["vs_published_mean"] = pooled(list(out["vs_published_sets"].values()))
        out["gate"] = gate_decision(
            out["vs_published_mean"]["score"],
            out["vs_initial_mean"]["score"],
            out["vs_positional"]["score"],
            out["published_vs_positional"]["score"],
            out["vs_positional"]["games"],
        )
    # Every copy, visitor or control, from the standard start against what's live: its own openings,
    # which the bank's random first plies skip. Measured, never used for a decision. Played after the
    # other matches so it leaves their random draws (exact-tie breaks) as they were.
    out["start_vs_published"] = {
        "published": str(published_ckpt),
        **evaluate.start_games(me, pub, cfg.board, rng),
    }
    if data is not None:
        positions = agent_positions_in_lost_games(data.holdout_games, info.agent)
        out["holdout"] = {
            "games": len(data.holdout_games),
            "transitions": len(data.holdout),
            "residual": bellman_residual(net, data.holdout, cfg.target, device),
            "lost_games_positions": len(positions),
            "repeat_rate": repeat_rate(me, positions),
        }
    net.train()
    return out


# --- one night ----------------------------------------------------------------------------------


def published_checkpoint(root: Path, agent: str, initial_ckpt: Path) -> Path:
    """The checkpoint the site serves as this agent's latest version, or the initial one."""
    path = root / PUBLISHED_FILE
    if path.exists():
        entry = json.loads(path.read_text()).get(agent)
        if entry:
            return Path(entry["checkpoint"])
    return initial_ckpt


def published_control_checkpoint(root: Path, agent: str, initial_ckpt: Path) -> Path:
    """The control's counterpart of the published version, where the control restarts when its visitor
    copy rolls back: the control checkpoint `make publish` saved with that version, or the initial
    snapshot if nothing has been published (spec §5.6, the rollback rule)."""
    path = root / PUBLISHED_FILE
    if path.exists():
        entry = json.loads(path.read_text()).get(agent)
        if entry and entry.get("control_checkpoint"):
            return Path(entry["control_checkpoint"])
    return initial_ckpt


def run_night(
    name: str,
    hours: float,
    root: Path = ROOT,
    device: str = "cpu",
    games_file: Path = GAMES_FILE,
    warmup: int = WARMUP_TRANSITIONS,
    restart_from: Path | None = None,
    openings: int = GATE_OPENINGS,
    lievaart: bool = True,
    manifest: Path = MANIFEST,
    runs_root: Path = Path("runs"),
    torch_threads: int = 1,
    overrides: dict[str, Any] | None = None,
) -> Path:
    """Train one copy for `hours`, evaluate it, and save the night atomically. Returns the night's
    directory. `restart_from` starts afresh from that checkpoint (the rollback rule, spec §5.6)."""
    code = rundir.git_info()  # the code this night runs: read now, as a commit made mid-night isn't it
    root = Path(root)
    info = copy_info(root, name, manifest, runs_root)
    copy_dir = root / name
    notes = recover(copy_dir)
    complete = night_dirs(copy_dir)
    night = (int(complete[-1].name) if complete else 0) + 1
    night_dir = copy_dir / "nights" / f"{night:04d}.partial"
    night_dir.mkdir(parents=True)

    source_cfg = rundir.load_run_config(info.source)
    cfg = replace(
        source_cfg,
        seed=night,  # a new seed each night, the same for a visitor copy and its control (spec §5.6)
        device=device,
        torch_threads=torch_threads,
        eps_start=source_cfg.eps_end,
        **(overrides or {}),
    )
    rng = train.seed_everything(cfg.seed)
    if cfg.torch_threads:
        torch.set_num_threads(cfg.torch_threads)
    initial_ckpt = rundir.list_checkpoints(info.source)[-1][1]

    if restart_from is not None:
        state = fresh_state(cfg, restart_from)
        notes.append(f"restarted from {restart_from} (rollback rule)")
    elif complete:
        state = load_state(complete[-1] / "state", cfg)
        if state.night != night - 1:
            raise RuntimeError(f"{complete[-1]}/state is from night {state.night}, expected {night - 1}")
    else:
        state = fresh_state(cfg, initial_ckpt)

    learner = NetPlayer(state.online, epsilon=cfg.eps_end, device=cfg.device, name="learner")
    sampler = pool.make_sampler(cfg, learner)
    sampler.set_epsilon(cfg.eps_end)
    if isinstance(sampler, pool.PoolSampler):  # the source run's checkpoints, then each night's
        for g, path in rundir.list_checkpoints(info.source):
            sampler.on_checkpoint(path, g)
        for d in complete:
            sampler.on_checkpoint(d / "ckpt.pt", int(d.name))
        sampler.set_epsilon(cfg.eps_end)

    data = VisitorData.load(games_file, cfg.board, cfg.target)
    visitor = visitor_buffer(data, cfg, seed=cfg.seed + 1) if info.arm == "visitor" else None

    started = datetime.now(UTC).isoformat(timespec="seconds")
    warmup = min(warmup, cfg.replay_capacity)
    totals = train_night(
        state, cfg, sampler, learner, visitor, hours * 3600, warmup, rng, night_dir / "log.jsonl"
    )
    state.night = night
    nets.save_checkpoint(
        night_dir / "ckpt.pt", state.online, games=state.games, grad_steps=state.grad_steps, night=night
    )
    evals = evaluate_night(
        state.online, cfg, info, initial_ckpt, published_checkpoint(root, info.agent, initial_ckpt), data, rng,
        openings=openings, lievaart=lievaart,
    )  # fmt: skip
    (night_dir / "eval.json").write_text(json.dumps(evals, indent=2) + "\n")
    meta = {
        "copy": info.to_json(),
        "night": night,
        "seed": cfg.seed,
        "hours": hours,
        "started": started,
        "ended": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": cfg.device,
        "total_games": state.games,
        "total_grad_steps": state.grad_steps,
        "training": totals,
        "visitor_games": {
            "train": len(data.train_games),
            "holdout": len(data.holdout_games),
            "skipped": data.skipped,
        },
        "visitor_transitions": len(data.train),
        "restarted_from": str(restart_from) if restart_from is not None else None,
        "notes": notes,
        **code,
    }
    (night_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    cfg.save(night_dir / "config.yaml")

    save_state(state, night_dir / "state")
    done_dir = night_dir.with_name(f"{night:04d}")
    night_dir.rename(done_dir)  # the commit point: the night, and its state, are complete
    for old in complete:
        shutil.rmtree(old / "state", ignore_errors=True)
    return done_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One night of fine-tuning for one copy (spec §5.6).")
    parser.add_argument("--copy", required=True, choices=COPIES)
    parser.add_argument("--hours", type=float, required=True, help="training time; the evals come after")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--games-file", type=Path, default=GAMES_FILE)
    parser.add_argument("--warmup", type=int, default=WARMUP_TRANSITIONS)
    parser.add_argument("--restart-from", type=Path, default=None)
    parser.add_argument(
        "--openings",
        type=int,
        default=GATE_OPENINGS,
        help="openings in each of the gate's three sets (400 games a set at 200)",
    )
    parser.add_argument("--no-lievaart", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args(argv)
    night = run_night(
        args.copy,
        args.hours,
        root=args.root,
        device=args.device,
        games_file=args.games_file,
        warmup=args.warmup,
        restart_from=args.restart_from,
        openings=args.openings,
        lievaart=not args.no_lievaart,
        torch_threads=args.torch_threads,
    )
    print(night)


if __name__ == "__main__":
    main()
