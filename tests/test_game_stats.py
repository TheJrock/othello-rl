"""scripts/game_stats.py: visitors' games counted by setting (counts, not wording)."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("game_stats", ROOT / "scripts" / "game_stats.py")
stats = importlib.util.module_from_spec(_spec)
sys.modules["game_stats"] = stats
_spec.loader.exec_module(stats)


def _rec(agent="n", snapshot="final", human="black", end="finished", you=40, it=24, hints=(), site="abc123"):
    return {"agent": agent, "snapshot": snapshot, "human": human, "end": end, "score": {"human": you, "agent": it},
            "hints": list(hints), "site": site, "moves": [0] * (60 if end == "finished" else 10)}  # fmt: skip


def test_outcomes_are_the_visitors():
    assert stats.outcome(_rec(you=40, it=24)) == "won"
    assert stats.outcome(_rec(you=20, it=44)) == "lost"
    assert stats.outcome(_rec(you=32, it=32)) == "drawn"
    assert stats.outcome(_rec(end="abandoned", you=50, it=2)) == "abandoned"  # not a win, however it stood


def test_groups_count_each_setting():
    recs = [
        _rec(),
        _rec(you=10, it=54),
        _rec(end="abandoned"),
        _rec(agent="a", hints=[3]),
        _rec(snapshot="learning"),
    ]
    by_agent = stats.group(recs, lambda r: r["agent"])
    assert by_agent["n"] == Counter(won=2, lost=1, abandoned=1) and by_agent["a"] == Counter(won=1)
    by_hints = stats.group(recs, lambda r: bool(r["hints"]))
    assert sum(by_hints[True].values()) == 1 and sum(by_hints[False].values()) == 4


def test_play_api_games_are_kept_apart():
    rows = [
        ("2026-12-02T12:00:00+00:00", _rec()),
        ("2026-12-02T12:00:00+00:00", _rec(site="api/boss", you=10, it=54)),
    ]
    text = "\n".join(stats.report(rows, {"n": "Nash"}))
    site_rows = [line for line in text.splitlines() if line.strip().startswith("all games")]
    assert site_rows and site_rows[0].split()[2] == "1"  # the site's table counts only the site's game
    assert "boss vs Nash" in text
    assert stats.report([]) == ["No games yet."]


def test_endings_tell_wipeouts_from_blocked_boards():
    assert stats.ending(_rec(you=29, it=0)) == "visitor wiped out the agent"
    assert stats.ending(_rec(you=0, it=40)) == "agent wiped out the visitor"
    assert stats.ending(_rec(you=40, it=24)) == "board full"
    assert stats.ending(_rec(you=12, it=51)) == "blocked"  # 63 discs: a square neither side could play
    assert stats.ending(_rec(end="abandoned", you=20, it=0)) is None  # left, not wiped out
    rows = [_rec(you=29, it=0), _rec(you=15, it=0), _rec(you=40, it=24), _rec(end="abandoned")]
    text = "\n".join(stats.endings_table("t", rows, lambda r: "Nash Final"))
    row = next(line for line in text.splitlines() if "Nash Final" in line)
    assert row.split()[2] == "3"  # finished games only


def test_take_backs_and_hidden_legal_moves_split_from_games_that_never_recorded_them():
    old = _rec()  # from before Dec 3: neither field
    shown = {**_rec(), "legal_hidden": [], "undos": 0}
    hidden_and_undone = {**_rec(you=10, it=54), "legal_hidden": [5], "undos": 3}
    recs = [old, shown, hidden_and_undone]
    by_legal = stats.group(recs, stats.legal_moves)
    by_undo = stats.group(recs, stats.take_backs)
    for groups in (by_legal, by_undo):
        assert sorted(sum(c.values()) for c in groups.values()) == [1, 1, 1]  # three apart, none merged
    assert by_legal[stats.legal_moves(hidden_and_undone)] == Counter(lost=1)
    assert by_undo[stats.take_backs(hidden_and_undone)] == Counter(lost=1)
    assert stats.legal_moves(old) == stats.take_backs(old) == stats.NOT_RECORDED
    assert stats.legal_moves(shown) != stats.NOT_RECORDED != stats.take_backs(shown)
