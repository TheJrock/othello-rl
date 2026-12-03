"""The play API (spec §5.6): a program plays the demo's agents over HTTP, and each finished game is
stored like a visitor's, for the nightly fine-tuning. This module is the part that needs no web
server or database; app.py has the routes and the SQL. PLAY_API.md is the guide for players.

Two deterministic players would replay one game forever, so the server chooses every game:
  - **The schedule.** Each day (UTC) a key first plays two games from the standard start, once as
    Black and once as White: they show how the agents do in their own openings, and repeat while
    neither player changes. Then the next PER_DAY openings of a fixed bank (play_openings_8x8.json:
    6 random plies, distinct up to symmetry, none from the evaluation bank), each once as Black and
    once as White. That's the daily limit: 2 × PER_DAY + 2 games per key and agent. The bank lasts
    about a month before it comes round again.
  - **The opponent.** The agent plays its Learning version, whichever net the live site's manifest
    names (the newest that passed its gate, or the original's final net), fetched from the site,
    so `make publish` + push reaches the API without a redeploy. Its moves are the site's: the
    legal move with the highest Q.
Each finished game becomes a record in the collector's format (games.py) with site "api/<key name>"
and `opening`: the number of random plies at the start, which training doesn't count as anyone's move.

Keys live in the server's play_keys table, as hashes: `make play-key NAME=…` on the laptop makes one
and adds it over ssh (scripts/play_keys.py), with no restart; `make revoke-key` turns one off.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import time
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from othello_rl import engine

N = 8
EPOCH = date(2026, 12, 1)  # day 0 of the opening schedule
OPENINGS_FILE = Path(__file__).with_name("play_openings_8x8.json")
PER_DAY = 50  # bank openings a day per key and agent, each from both sides: 100 games, + 2 from the start
STALE = timedelta(hours=1)  # a game with no move for this long is abandoned, and its slot reopens
MAX_ACTIVE = 4  # games in progress at once, per key and agent
MANIFEST_TTL = 600.0  # seconds between looks at the site's manifest
MAX_NETS = 4  # nets kept loaded (a game keeps the net it started with)
SNAPSHOT = "learning"  # what the records call the version played (the site's id for it)
_KEY_NAME = re.compile(r"[a-z0-9][a-z0-9_.\-]{0,39}")
_MODEL_PATH = re.compile(r"models/[a-z0-9]+/[a-z0-9_.\-]+\.onnx")


class Unavailable(Exception):
    """The site's manifest or a model couldn't be fetched (and nothing usable is cached)."""


class UnknownAgent(ValueError):
    pass


class IllegalMove(ValueError):
    def __init__(self, message: str, legal: list[str]):
        super().__init__(message)
        self.legal = legal


class GameOver(ValueError):
    pass


class BadMove(ValueError):
    """Not a square name or 'pass'."""


# --- squares ---------------------------------------------------------------------------------------


def square_name(a: int, n: int = N) -> str:
    """'d3' for action 19 on 8×8: column letter, then row number from the top (as the site shows it)."""
    if a == engine.pass_action(n):
        return "pass"
    return f"{'abcdefgh'[a % n]}{a // n + 1}"


def parse_move(text: object, n: int = N) -> int:
    if not isinstance(text, str):
        raise BadMove("move: expected a square like 'd3', or 'pass'")
    t = text.strip().lower()
    if t == "pass":
        return engine.pass_action(n)
    m = re.fullmatch(r"([a-h])([1-8])", t)
    if not m or ord(m.group(1)) - 97 >= n or int(m.group(2)) > n:
        raise BadMove(f"move: {text!r} isn't a square like 'd3', or 'pass'")
    return (int(m.group(2)) - 1) * n + ord(m.group(1)) - 97


def legal_names(s: engine.State) -> list[str]:
    return [square_name(int(a), s.n) for a in np.flatnonzero(engine.legal_mask(s))]


def disc_counts(s: engine.State) -> tuple[int, int]:
    """(black, white)."""
    mine, theirs = s.me.bit_count(), s.opp.bit_count()
    return (mine, theirs) if s.black_to_move else (theirs, mine)


def board_rows(s: engine.State) -> list[str]:
    """Row 1 first, a to h: 'B' black, 'W' white, '.' empty."""
    black, white = (s.me, s.opp) if s.black_to_move else (s.opp, s.me)
    n = s.n
    return [
        "".join(
            "B" if black >> (r * n + c) & 1 else "W" if white >> (r * n + c) & 1 else "." for c in range(n)
        )
        for r in range(n)
    ]


# --- the schedule ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    index: int  # within the day: 0 .. games_per_day(per_day) - 1
    opening_index: int  # into the bank, or FROM_START
    opening: tuple[int, ...]  # () from the standard start
    bot_black: bool  # the program plays Black


FROM_START = -1  # a Slot's opening_index for the games from the standard start


def load_openings(path: Path = OPENINGS_FILE) -> list[tuple[int, ...]]:
    doc = json.loads(Path(path).read_text())
    return [tuple(parse_move(m, doc["n"]) for m in o) for o in doc["openings"]]


def today() -> date:
    return datetime.now(UTC).date()


def next_reset(now: datetime | None = None) -> datetime:
    now = now or datetime.now(UTC)
    return datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), UTC)


def games_per_day(per_day: int = PER_DAY) -> int:
    return 2 * per_day + 2


def day_slots(day: date, bank: list[tuple[int, ...]], per_day: int = PER_DAY) -> list[Slot]:
    """The day's games: first the two from the standard start (the program as Black, then as White),
    then the next `per_day` openings of the bank (wrapping round), each as Black and as White.
    Consecutive days share no bank opening until the whole bank has been played."""
    if not 0 < per_day <= len(bank):
        raise ValueError(f"per_day must be in [1, {len(bank)}]")
    start = (day - EPOCH).days * per_day
    slots = [Slot(0, FROM_START, (), True), Slot(1, FROM_START, (), False)]
    for i in range(per_day):
        k = (start + i) % len(bank)
        for bot_black in (True, False):
            slots.append(Slot(len(slots), k, bank[k], bot_black))
    return slots


def next_slot(taken: Iterable[int], total: int) -> int | None:
    used = set(taken)
    return next((i for i in range(total) if i not in used), None)


# --- the agent ---------------------------------------------------------------------------------------


class Net:
    """One ONNX net, choosing moves as the site does: the only legal move if there's one (a forced
    pass included), else the legal move with the highest Q (ties: the lowest square)."""

    def __init__(self, model: bytes):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # the server is small and shared
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def q(self, s: engine.State) -> np.ndarray:
        planes = engine.to_planes(s)[None].astype(np.float32)
        return self.session.run(["q"], {"planes": planes})[0][0]

    def choose(self, s: engine.State) -> int:
        legal = np.flatnonzero(engine.legal_mask(s))
        if len(legal) == 1:
            return int(legal[0])
        return int(legal[np.argmax(self.q(s)[legal])])


@dataclass(frozen=True)
class Version:
    agent: str  # "a" or "n"
    label: str  # "Nash"
    run: str
    model: str  # e.g. "models/n/ft-0003.onnx", relative to the site
    games: int  # its training games, for the record's snapshot_games


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "othello-play-api"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()


class Models:
    """The agents' Learning versions, as the live site serves them. Blocking (it fetches): app.py
    calls it from a thread."""

    def __init__(
        self,
        site: str,
        fetch: Callable[[str], bytes] = _fetch,
        ttl: float = MANIFEST_TTL,
        clock: Callable[[], float] = time.monotonic,
        make_net: Callable[[bytes], Any] = Net,
    ):
        self.site = site.rstrip("/") + "/"
        self.fetch, self.ttl, self.clock, self.make_net = fetch, ttl, clock, make_net
        self._manifest: dict[str, Any] | None = None
        self._checked = -math.inf
        self._nets: OrderedDict[str, Any] = OrderedDict()

    def manifest(self) -> dict[str, Any]:
        """The site's manifest, looked at again every `ttl` seconds. If the site doesn't answer, the
        last one is kept; with none yet, Unavailable."""
        now = self.clock()
        if self._manifest is None or now - self._checked >= self.ttl:
            try:
                self._manifest = json.loads(self.fetch(self.site + "data/manifest.json"))
            except Exception as e:
                if self._manifest is None:
                    raise Unavailable(f"the site's manifest: {e}") from e
            self._checked = now
        return self._manifest

    def agents(self) -> list[str]:
        return [a["id"] for a in self.manifest()["agents"]]

    def current(self, agent: str) -> Version:
        """The agent's Learning version: the published net, or the original's final one."""
        a = next((x for x in self.manifest()["agents"] if x["id"] == agent), None)
        if a is None:
            raise UnknownAgent(f"agent: expected one of {self.agents()}")
        final = next((s for s in a["snapshots"] if s["id"] == "final"), a["snapshots"][-1])
        learning = a.get("learning")  # absent in manifests from before `make publish` existed
        model, games = (
            (learning["model"], learning["games"]) if learning else (final["model"], final["games"])
        )
        if not _MODEL_PATH.fullmatch(model):
            raise Unavailable(f"the manifest names an unexpected model path {model!r}")
        return Version(agent, a["label"], a["run"], model, games)

    def net(self, model: str) -> Any:
        if not _MODEL_PATH.fullmatch(model):
            raise Unavailable(f"unexpected model path {model!r}")
        if model in self._nets:
            self._nets.move_to_end(model)
            return self._nets[model]
        try:
            net = self.make_net(self.fetch(self.site + model))
        except Exception as e:
            raise Unavailable(f"{model}: {e}") from e
        self._nets[model] = net
        while len(self._nets) > MAX_NETS:
            self._nets.popitem(last=False)
        return net


# --- games -------------------------------------------------------------------------------------------


@dataclass
class Game:
    id: str
    key: str  # the key's name
    agent: str
    bot_black: bool
    model: str
    run: str
    snapshot_games: int
    opening: int  # random plies at the start
    moves: list[int]
    n: int = N

    def state(self) -> engine.State:
        return replay(self.moves, self.n)


def replay(moves: Iterable[int], n: int = N) -> engine.State:
    s = engine.initial(n)
    for a in moves:
        s = engine.step(s, a)[0]
    return s


def agent_turns(s: engine.State, bot_black: bool, choose: Callable[[engine.State], int]) -> list[int]:
    """The agent's moves until it's the program's turn or the game is over. The program passes for
    itself (it's sent 'pass' as its only legal move), as a visitor does on the site."""
    played = []
    while not engine.is_terminal(s) and s.black_to_move != bot_black:
        a = choose(s)
        played.append(a)
        s = engine.step(s, a)[0]
    return played


def start_moves(slot: Slot, choose: Callable[[engine.State], int], n: int = N) -> list[int]:
    """A new game's moves: the opening, then the agent's reply if it's the agent's turn."""
    moves = list(slot.opening)
    return moves + agent_turns(replay(moves, n), slot.bot_black, choose)


def play_move(game: Game, move: int, choose: Callable[[engine.State], int]) -> list[int]:
    """The game's moves after the program's `move` and the agent's reply. IllegalMove or GameOver."""
    s = game.state()
    if engine.is_terminal(s):
        raise GameOver("the game is over")
    if not engine.legal_mask(s)[move]:
        legal = legal_names(s)
        raise IllegalMove(f"{square_name(move, game.n)} isn't legal here; legal: {', '.join(legal)}", legal)
    s = engine.step(s, move)[0]
    return [*game.moves, move, *agent_turns(s, game.bot_black, choose)]


def record(game: Game) -> dict[str, Any]:
    """The finished game in the collector's record format (games.py), as a visitor's game is stored."""
    s = game.state()
    black, white = disc_counts(s)
    you, agent = (black, white) if game.bot_black else (white, black)
    return {
        "v": 1,
        "id": game.id,
        "session": game.id,
        "site": f"api/{game.key}",
        "n": game.n,
        "agent": game.agent,
        "run": game.run,
        "snapshot": SNAPSHOT,
        "snapshot_games": game.snapshot_games,
        "model": game.model,
        "human": "black" if game.bot_black else "white",
        "moves": list(game.moves),
        "hints": [],
        "end": "finished" if engine.is_terminal(s) else "abandoned",
        "score": {"human": you, "agent": agent},
        "opening": game.opening,
    }


def view(game: Game, games_left_today: int | None = None) -> dict[str, Any]:
    """What a player sees of a game: the JSON the API answers with."""
    s = game.state()
    over = engine.is_terminal(s)
    yours = not over and s.black_to_move == game.bot_black
    black, white = disc_counts(s)
    you, agent = (black, white) if game.bot_black else (white, black)
    out: dict[str, Any] = {
        "id": game.id,
        "agent": game.agent,
        "model": game.model,
        "you": "black" if game.bot_black else "white",
        "opening": [square_name(a, game.n) for a in game.moves[: game.opening]],
        "moves": [square_name(a, game.n) for a in game.moves],
        "board": board_rows(s),
        "to_move": None if over else "you" if yours else "agent",
        "legal": legal_names(s) if yours else [],
        "over": over,
        "score": {"you": you, "agent": agent},
        "result": None if not over else "win" if you > agent else "loss" if you < agent else "draw",
    }
    if games_left_today is not None:
        out["games_left_today"] = games_left_today
    return out


# --- summaries -------------------------------------------------------------------------------------


def summarize(
    games: Iterable[dict[str, Any]], labels: dict[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    """Per agent, from finished games given as {"agent", "opening" (random plies), "bot_black", "you",
    "agent_score", "model"}: the random openings' results for the program, and its two games from
    the standard start (None until played). Shared by the API (app.py) and the morning report."""
    out: dict[str, dict[str, Any]] = {}
    for g in games:
        a = out.setdefault(
            g["agent"],
            {
                "name": (labels or {}).get(g["agent"], g["agent"]),
                "models": [],
                "openings": {"played": 0, "won": 0, "lost": 0, "drawn": 0},
                "from_the_start": {"as_black": None, "as_white": None},
            },
        )
        if g["model"] not in a["models"]:
            a["models"].append(g["model"])
        you, agent = g["you"], g["agent_score"]
        outcome = "won" if you > agent else "lost" if you < agent else "drawn"
        if g["opening"] == 0:
            side = "as_black" if g["bot_black"] else "as_white"
            a["from_the_start"][side] = {"result": RESULT[outcome], "score": f"{you}-{agent}"}
        else:
            a["openings"]["played"] += 1
            a["openings"][outcome] += 1
    return out


RESULT = {"won": "win", "lost": "loss", "drawn": "draw"}


def summary_text(a: dict[str, Any], who: str = "you") -> str:
    """One line, e.g. "Against Nash, you won 37 of 100 random openings (60 lost, 3 drawn); from the
    start you lost 28-36 as Black and won 40-24 as White." Scores are the program's first."""
    o = a["openings"]
    text = f"Against {a['name']}, {who} won {o['won']} of {o['played']} random openings ({o['lost']} lost, {o['drawn']} drawn)"
    verbs = {"win": "won", "loss": "lost", "draw": "drew"}
    start = [
        f"{verbs[g['result']]} {g['score']} as {side.split('_')[1].capitalize()}"
        for side in ("as_black", "as_white")
        if (g := a["from_the_start"][side])
    ]
    text += (
        f"; from the start {who} {' and '.join(start)}"
        if start
        else "; the games from the start aren't played yet"
    )
    return text + "."


# --- keys --------------------------------------------------------------------------------------------
#
# A key is made on the laptop (scripts/play_keys.py: make play-key NAME=…) and only its SHA-256 hash
# goes to the server, into the play_keys table; app.py looks each request's key up there.


def hash_key(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def check_key_name(name: str) -> str:
    """A key's name: it tags the player's games ("api/<name>"), so it must be a short lowercase word."""
    if not _KEY_NAME.fullmatch(name):
        raise ValueError(
            "name: lowercase letters, digits, '.', '_' or '-', at most 40, starting with a letter or digit"
        )
    return name


def new_key() -> tuple[str, str]:
    """(the key to give the player, its hash for the server)."""
    token = "oth_" + secrets.token_urlsafe(24)
    return token, hash_key(token)
