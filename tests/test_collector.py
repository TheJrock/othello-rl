"""The visitor-game collector's record check and rate limiter (collector/games.py, spec §5.6).

web/tests/fixtures/record.json is a whole 8×8 game with an agent pass, as the demo would send it:
web/tests/record.test.ts checks the demo builds exactly that record, and these tests check the
collector accepts it, so the two sides agree on the format."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from othello_rl import engine

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "web" / "tests" / "fixtures" / "record.json").read_text())


def _games():
    spec = importlib.util.spec_from_file_location("collector_games", ROOT / "collector" / "games.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["collector_games"] = module
    spec.loader.exec_module(module)
    return module


games = _games()


def _record(**changes) -> dict:
    record = copy.deepcopy(FIXTURE)
    record.update(changes)
    return record


def _abandoned_after(k: int) -> dict:
    """The fixture's game cut off after k moves, with the score at that point."""
    record = _record(
        moves=FIXTURE["moves"][:k],
        hints=[h for h in FIXTURE["hints"] if h < k],
        legal_hidden=[h for h in FIXTURE["legal_hidden"] if h < k],
        end="abandoned",
    )
    s = engine.initial(8)
    for a in record["moves"]:
        s = engine.step(s, a)[0]
    black, white = games.disc_counts(s)
    record["score"] = {"human": white, "agent": black}  # the visitor is White
    return record


def test_the_demos_record_is_accepted():
    assert FIXTURE["moves"].count(engine.pass_action(8)) == 1
    assert games.check_record(copy.deepcopy(FIXTURE)) == FIXTURE
    assert len(json.dumps(FIXTURE)) < games.MAX_BYTES // 8


def test_records_from_before_undos_and_hidden_legal_moves_are_accepted():
    old = {k: v for k, v in FIXTURE.items() if k not in ("legal_hidden", "undos")}
    assert games.check_record(copy.deepcopy(old)) == old


def test_abandoned_games_are_accepted():
    for k in (2, 3, 30, len(FIXTURE["moves"]) - 1):
        assert games.check_record(_abandoned_after(k))["end"] == "abandoned"


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        ([], "not a JSON object"),
        (_record(extra=1), "unexpected \\['extra'\\]"),
        ({k: v for k, v in FIXTURE.items() if k != "hints"}, "missing \\['hints'\\]"),
        (_record(v=2), "^v:"),
        (_record(v=True), "^v:"),
        (_record(id="0B6F5C2E-3A51-4D8E-9F7A-2C4D6E8F0A1B"), "^id:"),
        (_record(session="not-a-uuid"), "^session:"),
        (_record(agent="N"), "^agent:"),
        (_record(model="x" * 81), "^model:"),
        (_record(n=7), "^n:"),
        (_record(snapshot_games=-1), "^snapshot_games:"),
        (_record(human="red"), "^human:"),
        (_record(end="won"), "^end:"),
        (_record(score={"human": 29}), "^score:"),
        (_record(moves=[19, "18"]), "^moves\\[1\\]:"),
        (_record(moves=[19] * 121), "^moves: not a list"),
        (_record(moves=[19, 19], hints=[], legal_hidden=[]), "moves\\[1\\]: 19 is illegal"),  # d3 is taken
        (_record(moves=[*FIXTURE["moves"], 64]), "already over"),
        (_record(moves=[65]), "^moves\\[0\\]:"),
        (_record(hints=[7, 1]), "strictly increasing"),
        (_record(hints=[0]), "didn't make"),  # move 0 is Black's, the agent's
        (_record(hints=[61]), "^hints\\[0\\]:"),
        (_record(legal_hidden=[5, 3]), "legal_hidden: not strictly increasing"),
        (_record(legal_hidden=[0]), "legal_hidden: includes a move the visitor didn't make"),
        (_record(legal_hidden=[61]), "^legal_hidden\\[0\\]:"),
        (_record(legal_hidden=3), "^legal_hidden: not a list"),
        (_record(undos=-1), "^undos:"),
        (_record(undos="2"), "^undos:"),
        (_record(undos=True), "^undos:"),
        (_record(opening=0), "unexpected \\['opening'\\]"),  # the play API's field
        (_record(end="abandoned"), "doesn't match the replay"),
        (_record(score={"human": 35, "agent": 29}), "doesn't match the replay"),
    ],
)
def test_bad_records_are_rejected(record, reason):
    with pytest.raises(games.Invalid, match=reason):
        games.check_record(record)


def test_the_visitor_must_have_moved():
    """The visitor is White, so a game of only Black's first move has none of theirs."""
    record = _abandoned_after(1)
    with pytest.raises(games.Invalid, match="never moved"):
        games.check_record(record)
    record = _abandoned_after(2)
    with pytest.raises(games.Invalid, match="doesn't match"):
        games.check_record({**record, "end": "finished"})


def test_rate_limit():
    limit = games.RateLimit(per_key=2, total=3, window=10)
    assert [limit.allow("a", t) for t in (0, 1, 2)] == [True, True, False]  # per key
    assert limit.allow("b", 3) and not limit.allow("c", 4)  # overall
    assert limit.allow("a", 10.5)  # a's first event has left the window (and freed a total slot)
    assert not limit.allow("a", 10.6)  # but its second, at t=1, hasn't
    assert limit.allow("a", 11.5)
