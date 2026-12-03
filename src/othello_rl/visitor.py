"""Visitors' games from the demo, turned into replay transitions for fine-tuning (spec §5.6).

The collector stores one record per game (collector/games.py documents the fields), and
`make visitor-games` copies them to data/cache/visitor_games.jsonl, one JSON object per line:
{"received_at": ..., "record": {...}}.

Decided for fine-tuning (spec §5.6): every legal game and every move in it is used, with no filter,
no reweighting and no de-duplication. Both agents learn from the same games, each cutting its own
transitions with its own target. About 10% of games are held out for evaluation, chosen by a hash of
the game id, so the split never changes from night to night.

Games from the play API (collector/play.py, site "api/<name>") start with `opening` random plies the
server chose. Those aren't either player's decisions, so they give no transitions; the positions they
lead to still do, as the start of the players' first real moves.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine import initial, is_terminal, legal_mask, legal_moves, pass_action, step, to_planes
from .replay import Transition
from .selfplay import Ply, Trajectory, cut_transitions
from .targets import TARGET_MODES

GAMES_FILE = Path("data/cache/visitor_games.jsonl")
HOLDOUT_EVERY = 10  # one game in ten (by id hash) is held out for evaluation
EARLY_STAGES = ("untrained", "early", "mid")  # the demo's ladder below "final"


@dataclass(frozen=True)
class VisitorGame:
    id: str
    agent: str  # the manifest's agent id: "a" or "n"
    snapshot: str  # the stage the visitor played ("final", or an early stage)
    model: str  # the ONNX file that played, e.g. "models/n/final.onnx"
    human_black: bool
    traj: Trajectory  # every ply, both sides; `final` is terminal only if `finished`
    finished: bool
    received_at: str
    opening: int = 0  # random plies at the start (play API games), not anyone's move
    site: str = ""  # the demo's commit, or "api/<name>" for a play API game

    @property
    def holdout(self) -> bool:
        return is_holdout(self.id)

    def agent_lost(self) -> bool:
        """True when the visitor won a finished game."""
        return self.finished and self.traj.outcome_for(self.human_black) == 1


def is_holdout(game_id: str) -> bool:
    """The fixed train/holdout split: a hash of the game id, so it's the same every night."""
    return int(hashlib.sha256(game_id.encode()).hexdigest(), 16) % HOLDOUT_EVERY == 0


def replay_record(record: dict[str, Any], received_at: str = "") -> VisitorGame:
    """Rebuild a game from its record by replaying the moves from the standard start. Raises
    ValueError for an illegal move or a game that claims to be finished but isn't (the collector
    checked both on arrival, so this is only a second line of defence)."""
    n = record["n"]
    s = initial(n)
    plies = []
    for a in record["moves"]:
        plies.append(Ply(s, int(a)))
        s, _, _ = step(s, int(a))  # raises ValueError for an illegal move
    finished = record["end"] == "finished"
    if finished != is_terminal(s):
        raise ValueError(f"game {record['id']}: end={record['end']!r} but the replay says otherwise")
    return VisitorGame(
        id=record["id"],
        agent=record["agent"],
        snapshot=record["snapshot"],
        model=record["model"],
        human_black=record["human"] == "black",
        traj=Trajectory(plies, s),
        finished=finished,
        received_at=received_at,
        opening=int(record.get("opening", 0)),
        site=record.get("site", ""),
    )


def load_games(path: str | Path = GAMES_FILE, n: int = 8) -> tuple[list[VisitorGame], int]:
    """Every n×n game in the file, oldest first, plus the number of lines skipped (another board
    size, or a record that doesn't replay). A missing file is no games."""
    path = Path(path)
    if not path.exists():
        return [], 0
    games: list[VisitorGame] = []
    skipped = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        record = row["record"]
        if record.get("n") != n:
            skipped += 1
            continue
        try:
            games.append(replay_record(record, row.get("received_at", "")))
        except (ValueError, KeyError):
            skipped += 1
    games.sort(key=lambda g: g.received_at)
    return games, skipped


def cut_visitor_transitions(game: VisitorGame, black: bool, mode: str) -> list[Transition]:
    """One side's transitions from a visitor game, cut as in training (selfplay.cut_transitions).

    A finished game is cut by cut_transitions itself, so training and fine-tuning agree exactly. An
    abandoned game has no terminal position, so the side's last transition can't end the game:
      negamax  it bootstraps from the position after the move (done = False), like any other ply.
      env      it needs the mover's next decision after the reply. If the game stopped before the
               reply (the other side is to move), or the mover can only pass, that decision is
               unknown and the transition is dropped. Otherwise it bootstraps from the final position.
    A play API game's random opening moves give no transitions (the module docstring says why).
    """
    if mode not in TARGET_MODES:
        raise ValueError(f"unknown target mode {mode!r}; expected one of {TARGET_MODES}")
    return _cut(game, black, mode)[_opening_moves(game, black, mode) :]


def _opening_moves(game: VisitorGame, black: bool, mode: str) -> int:
    """How many of the side's transitions come from the random opening: its plies among the first
    `opening`, counted as cut_transitions counts them (one per ply; env leaves out passes)."""
    pass_a = pass_action(game.traj.final.n)
    return sum(
        1
        for ply in game.traj.plies[: game.opening]
        if ply.state.black_to_move == black and (mode == "negamax" or ply.action != pass_a)
    )


def _cut(game: VisitorGame, black: bool, mode: str) -> list[Transition]:
    if game.finished:
        return cut_transitions(game.traj, black, mode)
    traj = game.traj
    states = [ply.state for ply in traj.plies] + [traj.final]
    last = len(traj.plies)
    mine = [i for i, ply in enumerate(traj.plies) if ply.state.black_to_move == black]
    if mode == "env":
        mine = [i for i in mine if traj.plies[i].action != pass_action(traj.final.n)]
        nexts = mine[1:] + [last]
        final_is_mine = traj.final.black_to_move == black and legal_moves(traj.final) != 0
        if mine and not final_is_mine:
            mine, nexts = mine[:-1], nexts[:-1]
    else:
        nexts = [i + 1 for i in mine]
    return [
        Transition(
            s=to_planes(states[i]),
            a=traj.plies[i].action,
            r=0.0,
            s2=to_planes(states[j]),
            mask2=legal_mask(states[j]),
            done=False,
        )
        for i, j in zip(mine, nexts)
    ]


def game_transitions(games: Iterable[VisitorGame], mode: str) -> list[Transition]:
    """Both sides' transitions from every game (spec D2), in game order."""
    return [t for g in games for black in (True, False) for t in cut_visitor_transitions(g, black, mode)]


@dataclass
class VisitorData:
    """The night's visitor games for one target: training transitions and the held-out games."""

    train_games: list[VisitorGame]
    holdout_games: list[VisitorGame]
    train: list[Transition]
    holdout: list[Transition]
    skipped: int

    @classmethod
    def load(cls, path: str | Path, n: int, mode: str) -> VisitorData:
        games, skipped = load_games(path, n)
        train_games = [g for g in games if not g.holdout]
        holdout_games = [g for g in games if g.holdout]
        return cls(
            train_games,
            holdout_games,
            game_transitions(train_games, mode),
            game_transitions(holdout_games, mode),
            skipped,
        )


def agent_positions_in_lost_games(games: Sequence[VisitorGame], agent: str) -> list[tuple[Any, int]]:
    """(state, the move the agent played) at every agent move with a real choice (two or more legal
    actions), in held-out games the agent lost. Only games against the trained agent itself: its
    final snapshot or a fine-tuned version, not the demo's early training stages. Used for the
    repeat rate (spec §5.6): how often a copy would still play those moves."""
    out = []
    for g in games:
        if g.agent != agent or g.snapshot in EARLY_STAGES or not g.agent_lost():
            continue
        for ply in g.traj.plies[g.opening :]:  # the random opening wasn't the agent's choice
            agent_to_move = ply.state.black_to_move != g.human_black
            if agent_to_move and legal_mask(ply.state).sum() >= 2:
                out.append((ply.state, ply.action))
    return out
