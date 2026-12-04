"""The parts of the visitor-game collector (spec §5.6) that need no web server or database: checking
one game record by replaying it through the engine, and rate limiting.

A record is what the demo sends when a visitor's game ends or is abandoned (web/src/record.ts):

    v               RECORD_VERSION
    id, session     random UUIDs: one per game, one per page load (nothing outlives the page)
    site            the demo build's git commit, or "dev"
    n               board size
    agent, run, snapshot, snapshot_games, model
                    which network played: the manifest's agent id, its training run, the stage
                    (snapshot id), that snapshot's training games, and the ONNX file it loaded
    human           "black" or "white"
    moves           every action in order, both sides; a pass is n*n
    hints           indices into `moves` of the visitor's moves made while the ranks overlay showed
    legal_hidden    indices into `moves` of the visitor's discs placed with "Show legal moves" off
    undos           how many times the visitor took back a move (the moves hold the line they kept)
    end             "finished" (the game is over) or "abandoned" (new game, or the page closed)
    score           disc counts at the end: {"human": ..., "agent": ...}

`legal_hidden` and `undos` came with the Dec 3 demo; older records don't have them (not recorded,
rather than none). A game the visitor took moves back in is sent again with the line they kept, so a
later copy can be shorter: app.py keeps the copy with the most undos, then the most moves.

Games from the play API (play.py) are the same records, with `human` the program's colour, site
"api/<key name>", and one more field:

    opening         how many of the first moves were a random opening the server chose (not either
                    player's choice); training skips them as actions

The check is strict: unknown keys, an illegal move, or a score that doesn't match the replay reject
the whole record. So only real games against the demo's agents get stored.
"""

from __future__ import annotations

import re
import time
import uuid
from collections import deque

from othello_rl import engine

RECORD_VERSION = 1
MAX_BYTES = 16_384  # an 8×8 game is ~1.5 KB
SIZES = (4, 6, 8)
FIELDS = frozenset(
    [
        "v",
        "id",
        "session",
        "site",
        "n",
        "agent",
        "run",
        "snapshot",
        "snapshot_games",
        "model",
        "human",
        "moves",
        "hints",
        "end",
        "score",
    ]
)
OPTIONAL_FIELDS = frozenset(["legal_hidden", "undos"])  # absent from records before Dec 3
API_FIELDS = frozenset(["opening"])  # play API games only
MAX_UNDOS = 100_000
_NAME = re.compile(r"[a-z0-9][a-z0-9_.\-/]{0,79}")  # agent, run, snapshot, model, site
API_SITE = "api/"  # the site of a play API game: the server played the agent's side itself


class Invalid(ValueError):
    """The record is malformed or isn't a legal game; the message says why."""


def _uuid(value: object, field: str) -> str:
    try:
        if isinstance(value, str) and str(uuid.UUID(value)) == value:
            return value
    except ValueError:
        pass
    raise Invalid(f"{field}: not a lowercase UUID")


def _name(value: object, field: str) -> str:
    if isinstance(value, str) and _NAME.fullmatch(value):
        return value
    raise Invalid(f"{field}: not a short lowercase name")


def _int(value: object, field: str, lo: int, hi: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and lo <= value <= hi:
        return value
    raise Invalid(f"{field}: not an integer in [{lo}, {hi}]")


def _ints(value: object, field: str, lo: int, hi: int, max_len: int) -> list[int]:
    if not isinstance(value, list) or len(value) > max_len:
        raise Invalid(f"{field}: not a list of at most {max_len}")
    return [_int(x, f"{field}[{i}]", lo, hi) for i, x in enumerate(value)]


def disc_counts(s: engine.State) -> tuple[int, int]:
    """(black, white) disc counts."""
    mine, theirs = s.me.bit_count(), s.opp.bit_count()
    return (mine, theirs) if s.black_to_move else (theirs, mine)


def check_record(record: object, api: bool = False) -> dict:
    """Return the record if it's a well-formed, legal game with at least one move by the visitor
    after any random opening; otherwise raise Invalid. Only the play API's own records (api=True) may
    carry an "api/" site or an opening: from the demo they're refused, so that tag always means the
    server played the agent's moves."""
    if not isinstance(record, dict):
        raise Invalid("not a JSON object")
    allowed = FIELDS | OPTIONAL_FIELDS | (API_FIELDS if api else frozenset())
    if not FIELDS <= record.keys() or not record.keys() <= allowed:
        missing, extra = sorted(FIELDS - record.keys()), sorted(record.keys() - allowed)
        raise Invalid(f"fields: missing {missing}, unexpected {extra}")
    if not api and isinstance(record["site"], str) and record["site"].startswith(API_SITE):
        raise Invalid("site: 'api/' is for the play API's own games")
    if record["v"] != RECORD_VERSION or isinstance(record["v"], bool):
        raise Invalid(f"v: expected {RECORD_VERSION}")
    _uuid(record["id"], "id")
    _uuid(record["session"], "session")
    for field in ("site", "agent", "run", "snapshot", "model"):
        _name(record[field], field)
    n = record["n"]
    if n not in SIZES or isinstance(n, bool):
        raise Invalid(f"n: expected one of {SIZES}")
    _int(record["snapshot_games"], "snapshot_games", 0, 10**9)
    if record["human"] not in ("black", "white"):
        raise Invalid("human: expected 'black' or 'white'")
    if record["end"] not in ("finished", "abandoned"):
        raise Invalid("end: expected 'finished' or 'abandoned'")
    score = record["score"]
    if not isinstance(score, dict) or score.keys() != {"human", "agent"}:
        raise Invalid("score: expected {'human': ..., 'agent': ...}")
    for side in ("human", "agent"):
        _int(score[side], f"score.{side}", 0, n * n)

    # A game has at most n*n - 4 placements, and a pass never follows a pass (that ends the game).
    pass_action = engine.pass_action(n)
    moves = _ints(record["moves"], "moves", 0, pass_action, 2 * (n * n - 4))
    hints = _ints(record["hints"], "hints", 0, len(moves) - 1, len(moves))
    legal_hidden = _ints(record.get("legal_hidden", []), "legal_hidden", 0, len(moves) - 1, len(moves))
    _int(record.get("undos", 0), "undos", 0, MAX_UNDOS)
    opening = _int(record.get("opening", 0), "opening", 0, len(moves))
    for field, marks in (("hints", hints), ("legal_hidden", legal_hidden)):
        if marks != sorted(set(marks)):
            raise Invalid(f"{field}: not strictly increasing")

    human_is_black = record["human"] == "black"
    human_moves = set()
    s = engine.initial(n)
    for i, a in enumerate(moves):
        if engine.is_terminal(s):
            raise Invalid(f"moves[{i}]: the game was already over")
        if not engine.legal_mask(s)[a]:
            raise Invalid(f"moves[{i}]: {a} is illegal")
        if s.black_to_move == human_is_black and i >= opening:
            human_moves.add(i)
        s, _, _ = engine.step(s, a)
    if not human_moves:
        raise Invalid("moves: the visitor never moved")
    for field, marks in (("hints", hints), ("legal_hidden", legal_hidden)):
        if not set(marks) <= human_moves:
            raise Invalid(f"{field}: includes a move the visitor didn't make")
    if (record["end"] == "finished") != engine.is_terminal(s):
        raise Invalid(f"end: '{record['end']}' doesn't match the replay")
    black, white = disc_counts(s)
    expected = {"human": black, "agent": white} if human_is_black else {"human": white, "agent": black}
    if score != expected:
        raise Invalid(f"score: {score} doesn't match the replay's {expected}")
    return record


class RateLimit:
    """At most `per_key` events per key and `total` overall in any `window` seconds (sliding).

    In memory only: the collector keeps no IP addresses, and a restart just forgets the counts."""

    def __init__(self, per_key: int, total: int, window: float = 3600.0) -> None:
        self.per_key, self.total, self.window = per_key, total, window
        self._all: deque[float] = deque()
        self._keys: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        cutoff = now - self.window
        while self._all and self._all[0] <= cutoff:
            self._all.popleft()
        times = self._keys.setdefault(key, deque())
        while times and times[0] <= cutoff:
            times.popleft()
        if len(times) >= self.per_key or len(self._all) >= self.total:
            return False
        times.append(now)
        self._all.append(now)
        if len(self._keys) > 10_000:  # forget keys that have gone quiet
            self._keys = {k: t for k, t in self._keys.items() if t and t[-1] > cutoff}
        return True
