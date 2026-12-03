"""The play API (collector/play.py, spec §5.6): the opening bank and its daily schedule, the agent's
moves (the site's nets and rule), the games and the records they become, the keys, and training's
handling of the random openings. The HTTP routes and SQL (collector/app.py) are checked end to end
against a real Postgres in Docker, not here."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from othello_rl import engine, finetune, visitor

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


play = _load("collector_play", ROOT / "collector" / "play.py")
games = _load("collector_games", ROOT / "collector" / "games.py")
openings_script = _load("make_play_openings", ROOT / "scripts" / "make_play_openings.py")
BANK = play.load_openings()
MODEL = ROOT / "web" / "public" / "models" / "n" / "final.onnx"


class FakeNet:
    """Plays the lowest legal square: deterministic, and needs no model file."""

    def choose(self, s):
        return int(np.flatnonzero(engine.legal_mask(s))[0])


LOWEST = FakeNet().choose


def _game(slot, choose=LOWEST, **kw):
    return play.Game(
        "00000000-0000-4000-8000-000000000001", kw.get("key", "boss"), "n", slot.bot_black,
        "models/n/final.onnx", "e6-8x8/negamax-naive/seed1", 1_000_000, len(slot.opening),
        play.start_moves(slot, choose),
    )  # fmt: skip


def _finish(game, choose=LOWEST):
    """Play the program's side with the lowest legal square until the game ends."""
    while not engine.is_terminal(game.state()):
        s = game.state()
        game.moves = play.play_move(game, int(np.flatnonzero(engine.legal_mask(s))[0]), choose)
    return game


# --- squares and the bank ------------------------------------------------------------------------


def test_square_names_match_the_site():
    # web/src/game.ts: column letter, then row number from the top.
    assert [play.square_name(a) for a in (0, 19, 63, 64)] == ["a1", "d3", "h8", "pass"]
    for a in range(65):
        assert play.parse_move(play.square_name(a)) == a
    assert play.parse_move(" D3 ") == 19
    for bad in ("i1", "a9", "d", "", 19, None):
        with pytest.raises(ValueError):
            play.parse_move(bad)


def test_opening_bank_is_the_generators_output_and_avoids_the_evaluation_openings():
    assert [list(o) for o in BANK] == [[play.parse_move(m) for m in o] for o in openings_script.openings()]
    keys = set()
    for opening in BANK:
        s = engine.initial(8)
        for a in opening:  # a legal 6-ply game
            assert engine.legal_mask(s)[a]
            s = engine.step(s, a)[0]
        assert len(opening) == 6 and not engine.is_terminal(s)
        keys.add(openings_script.symmetry_key(s))
    assert len(keys) == len(BANK)  # distinct up to symmetry
    assert not keys & {openings_script.symmetry_key(s) for s in finetune.gate_bank(8)}
    assert {play.square_name(o[0]) for o in BANK} == {"d3", "c4", "f5", "e6"}  # all four first moves


def test_each_day_plays_the_start_and_new_openings_from_both_sides():
    day = date(2026, 12, 2)
    slots = play.day_slots(day, BANK, 50)
    assert len(slots) == play.games_per_day(50) == 102 and [s.index for s in slots] == list(range(102))
    # First the two games from the standard start, one from each side.
    assert [(s.opening, s.opening_index, s.bot_black) for s in slots[:2]] == [
        ((), play.FROM_START, True),
        ((), play.FROM_START, False),
    ]
    by_opening: dict[int, set[bool]] = {}
    for s in slots[2:]:
        by_opening.setdefault(s.opening_index, set()).add(s.bot_black)
    assert len(by_opening) == 50 and all(v == {True, False} for v in by_opening.values())
    # No opening comes back until the whole bank has been played.
    days = len(BANK) // 50
    seen = [
        k
        for d in range(days)
        for k in {s.opening_index for s in play.day_slots(day + timedelta(d), BANK, 50)[2:]}
    ]
    assert len(seen) == len(set(seen)) == days * 50
    assert play.day_slots(day, BANK, 50) == slots  # the same day, the same games
    with pytest.raises(ValueError):
        play.day_slots(day, BANK, len(BANK) + 1)


def test_next_slot():
    assert play.next_slot([], 4) == 0
    assert play.next_slot([0, 1, 3], 4) == 2
    assert play.next_slot(range(4), 4) is None


# --- the agent -----------------------------------------------------------------------------------------


def test_net_matches_the_site_model_and_moves_as_the_site_does():
    net = play.Net(MODEL.read_bytes())
    fixture = json.loads((ROOT / "web" / "tests" / "fixtures" / "model-n.json").read_text())
    for case in fixture["cases"][:20]:
        s = engine.from_string(case["board"], case["black_to_move"])
        assert np.allclose(net.q(s), case["q"], atol=1e-4)
        legal = np.flatnonzero(engine.legal_mask(s))
        expected = int(legal[0]) if len(legal) == 1 else int(legal[np.argmax(np.asarray(case["q"])[legal])])
        assert net.choose(s) == expected


class Site:
    """A fake site: a manifest whose `learning` entry can change, and model bytes by path."""

    def __init__(self, learning=None):
        self.learning, self.calls, self.up = learning, [], True

    def fetch(self, url):
        self.calls.append(url)
        if not self.up:
            raise OSError("site down")
        if url.endswith("data/manifest.json"):
            snaps = [{"id": "final", "model": "models/n/final.onnx", "games": 1_000_000}]
            agent = {"id": "n", "label": "Nash", "run": "e6-8x8/negamax-naive/seed1", "snapshots": snaps}
            if self.learning != "absent":
                agent["learning"] = self.learning
            return json.dumps({"agents": [agent]}).encode()
        return url.encode()  # stands in for model bytes


def test_models_follow_the_published_version():
    site = Site()
    clock = [0.0]
    models = play.Models(
        "https://x.test", fetch=site.fetch, ttl=600, clock=lambda: clock[0], make_net=lambda b: b
    )
    v = models.current("n")
    assert (v.model, v.games, v.label) == ("models/n/final.onnx", 1_000_000, "Nash")  # nothing published
    site.learning = {"model": "models/n/ft-0003.onnx", "games": 1_400_000}
    assert (
        models.current("n").model == "models/n/final.onnx"
    )  # the manifest is looked at again only after ttl
    clock[0] = 601
    v = models.current("n")
    assert (v.model, v.games) == ("models/n/ft-0003.onnx", 1_400_000)
    assert models.net(v.model) == b"https://x.test/models/n/ft-0003.onnx"
    n_calls = len(site.calls)
    models.net(v.model)
    assert len(site.calls) == n_calls  # cached
    site.up = False
    clock[0] = 1300
    assert models.current("n").model == "models/n/ft-0003.onnx"  # the site down: the last manifest stands
    with pytest.raises(play.UnknownAgent):
        models.current("z")
    with pytest.raises(play.Unavailable):
        play.Models("https://x.test", fetch=site.fetch).current("n")  # down, nothing cached
    absent = play.Models("https://x.test", fetch=Site("absent").fetch, make_net=lambda b: b)
    assert absent.current("n").model == "models/n/final.onnx"  # manifests from before `make publish`
    with pytest.raises(play.Unavailable):
        models.net("../../etc/passwd")


# --- games and records -----------------------------------------------------------------------------


def _slot(bot_black: bool, from_start: bool = False, day: date = date(2026, 12, 5)):
    return next(
        s
        for s in play.day_slots(day, BANK, 50)
        if s.bot_black == bot_black and (s.opening_index == play.FROM_START) == from_start
    )


@pytest.mark.parametrize("from_start", [False, True])
@pytest.mark.parametrize("bot_black", [True, False])
def test_a_game_starts_with_the_opening_and_the_agent_moves_when_its_turn(bot_black, from_start):
    slot = _slot(bot_black, from_start)
    game = _game(slot)
    k = len(slot.opening)
    assert k == (0 if from_start else 6) and tuple(game.moves[:k]) == slot.opening
    assert len(game.moves) == k + (0 if bot_black else 1)  # Black is to move: the program, or the agent
    v = play.view(game, 99)
    assert (
        v["to_move"] == "you" and v["legal"] and v["opening"] == [play.square_name(a) for a in slot.opening]
    )
    assert v["you"] == ("black" if bot_black else "white") and v["games_left_today"] == 99
    assert len(v["board"]) == 8 and all(len(r) == 8 for r in v["board"])


def test_moves_are_checked_and_the_agent_replies():
    game = _game(_slot(True))
    s = game.state()
    illegal = next(a for a in range(64) if not engine.legal_mask(s)[a])
    with pytest.raises(play.IllegalMove) as e:
        play.play_move(game, illegal, FakeNet().choose)
    assert e.value.legal == play.legal_names(s)
    legal = int(np.flatnonzero(engine.legal_mask(s))[0])
    after = play.play_move(game, legal, FakeNet().choose)
    assert after[: len(game.moves) + 1] == [*game.moves, legal] and len(after) >= len(game.moves) + 2
    _finish(game)
    with pytest.raises(play.GameOver):
        play.play_move(game, 0, FakeNet().choose)


@pytest.mark.parametrize("from_start", [False, True])
@pytest.mark.parametrize("bot_black", [True, False])
def test_a_finished_game_is_a_valid_record(bot_black, from_start):
    game = _finish(_game(_slot(bot_black, from_start, date(2026, 12, 6))))
    rec = play.record(game)
    assert games.check_record(rec, api=True) is rec
    assert (
        rec["site"] == "api/boss" and rec["opening"] == (0 if from_start else 6) and rec["end"] == "finished"
    )
    assert rec["human"] == ("black" if bot_black else "white") and rec["snapshot"] == "learning"
    v = play.view(game)
    assert v["over"] and v["to_move"] is None and v["legal"] == []
    assert v["result"] == ("win" if v["score"]["you"] > v["score"]["agent"] else "loss" if v["score"]["you"] < v["score"]["agent"] else "draw")  # fmt: skip
    # The demo's route can't pass a game off as the play API's.
    with pytest.raises(games.Invalid):
        games.check_record(rec)
    with pytest.raises(games.Invalid):
        games.check_record({k: v for k, v in rec.items() if k != "opening"})  # "api/" site


def test_a_record_needs_a_move_by_the_program_after_the_opening():
    slot = _slot(True, day=date(2026, 12, 6))
    game = _game(slot)
    game.moves = list(slot.opening)
    rec = {**play.record(game), "end": "abandoned"}
    with pytest.raises(games.Invalid, match="never moved"):
        games.check_record(rec, api=True)


# --- summaries ---------------------------------------------------------------------------------------


def _summary_games():
    """A day's 102 finished games against Nash: the program wins 37 openings, draws 3, loses 60; from
    the start it loses as Black and wins as White."""
    g = [
        {
            "agent": "n",
            "opening": 6,
            "bot_black": i % 2 == 0,
            "you": y,
            "agent_score": 64 - y,
            "model": "models/n/final.onnx",
        }
        for i, y in enumerate([40] * 37 + [32] * 3 + [20] * 60)
    ]
    g.append(
        {
            "agent": "n",
            "opening": 0,
            "bot_black": True,
            "you": 28,
            "agent_score": 36,
            "model": "models/n/final.onnx",
        }
    )
    g.append(
        {
            "agent": "n",
            "opening": 0,
            "bot_black": False,
            "you": 40,
            "agent_score": 24,
            "model": "models/n/final.onnx",
        }
    )
    return g


def test_summary_counts_the_openings_and_reports_the_start_games():
    s = play.summarize(_summary_games(), {"n": "Nash"})["n"]
    assert s["name"] == "Nash" and s["models"] == ["models/n/final.onnx"]
    assert s["openings"] == {"played": 100, "won": 37, "lost": 60, "drawn": 3}
    assert s["from_the_start"] == {
        "as_black": {"result": "loss", "score": "28-36"},
        "as_white": {"result": "win", "score": "40-24"},
    }
    text = play.summary_text(s)
    for part in ("Nash", "37", "100", "60", "28-36", "40-24"):
        assert part in text
    assert "boss" in play.summary_text(s, who="boss")
    partial = play.summarize(_summary_games()[:5])["n"]
    assert partial["from_the_start"] == {"as_black": None, "as_white": None} and partial["name"] == "n"
    assert play.summary_text(partial) != text


# --- training skips the random opening --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["negamax", "env"])
def test_training_skips_the_opening_moves_but_keeps_the_rest(mode):
    slot = play.day_slots(date(2026, 12, 7), BANK, 50)[3]
    rec = play.record(_finish(_game(slot)))
    with_opening = visitor.replay_record(rec)
    without = visitor.replay_record({**rec, "opening": 0})
    assert with_opening.opening == 6 and with_opening.site == "api/boss"
    opening_states = {with_opening.traj.plies[i].state for i in range(6)}
    for black in (True, False):
        all_ts = visitor.cut_visitor_transitions(without, black, mode)
        kept = visitor.cut_visitor_transitions(with_opening, black, mode)
        mine = [p.state for p in without.traj.plies if p.state.black_to_move == black]
        if mode == "env":
            mine = [p.state for p in without.traj.plies if p.state.black_to_move == black and p.action != 64]
        dropped = sum(1 for st in mine if st in opening_states)
        assert dropped == 3  # each side made 3 of the 6 random plies
        assert len(kept) == len(all_ts) - dropped
        assert all(np.array_equal(a.s, b.s) and a.a == b.a for a, b in zip(kept, all_ts[dropped:]))


# --- keys ---------------------------------------------------------------------------------------------

play_keys = _load("play_keys_script", ROOT / "scripts" / "play_keys.py")


class FakeServer:
    """Stands in for ssh + psql: records each command and answers with canned output."""

    def __init__(self, stdout="", stderr="", code=0):
        self.argvs, self.stdout, self.stderr, self.code = [], stdout, stderr, code

    def __call__(self, argv):
        self.argvs.append(argv)
        return subprocess.CompletedProcess(argv, self.code, self.stdout, self.stderr)


def test_keys_are_random_and_only_their_hash_is_shared():
    token, digest = play.new_key()
    assert token.startswith("oth_") and len(token) > 30 and digest == play.hash_key(token)
    assert play.new_key()[0] != token
    assert play.check_key_name("boss") == "boss"
    for bad in ("Boss", "-x", "a b", "x" * 41, "o'brien"):
        with pytest.raises(ValueError):
            play.check_key_name(bad)


def test_adding_a_key_sends_the_hash_over_ssh_and_prints_the_key_once():
    server = FakeServer(stdout="7\n")
    lines = play_keys.add("boss", play_keys.Target(server="oracle"), run=server)
    token = lines[0].split(": ")[1]
    (argv,) = server.argvs
    assert argv[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "oracle"]
    remote = argv[6]
    assert play.hash_key(token) in remote and token not in remote  # the server never sees the key
    assert "INSERT INTO play_keys" in remote and "'boss'" in remote
    assert "-qAt" in remote  # quiet: psql's "INSERT 0 1" / "UPDATE 0" lines would read as rows
    assert play_keys.GUIDE in "\n".join(lines)
    local = FakeServer(stdout="8\n")
    play_keys.add("boss", play_keys.Target(local=True, container="pg", db_user="othello"), run=local)
    assert local.argvs[0][:3] == ["docker", "exec", "pg"] and "othello" in local.argvs[0]


def test_bad_names_never_reach_the_server():
    server = FakeServer()
    with pytest.raises(ValueError):
        play_keys.add("x'; DROP TABLE games; --", play_keys.Target(), run=server)
    assert server.argvs == []


def test_errors_are_explained():
    dup = FakeServer(
        code=1, stderr='ERROR:  duplicate key value violates unique constraint "play_keys_active_name"'
    )
    with pytest.raises(RuntimeError) as e:
        play_keys.add("boss", play_keys.Target(), run=dup)
    assert "revoke-key NAME=boss" in play_keys._explain(e.value, "boss")
    missing = FakeServer(code=1, stderr='ERROR:  relation "play_keys" does not exist')
    with pytest.raises(RuntimeError) as e:
        play_keys.add("boss", play_keys.Target(), run=missing)
    assert "deploy the updated collector" in play_keys._explain(e.value, "boss")


def test_revoke_and_list():
    assert "Revoked" in play_keys.revoke("boss", play_keys.Target(), run=FakeServer(stdout="boss\n"))[0]
    assert "No active key" in play_keys.revoke("boss", play_keys.Target(), run=FakeServer(stdout=""))[0]
    rows = "boss|2026-12-02||12|3\nold|2026-12-01|2026-12-02|40|0\n"
    lines = play_keys.listing(play_keys.Target(), run=FakeServer(stdout=rows))
    assert "active" in lines[1] and lines[1].split()[-2:] == ["12", "3"]
    assert "revoked 2026-12-02" in lines[2] and lines[2].split()[-1] == "40"
    assert "No keys yet" in play_keys.listing(play_keys.Target(), run=FakeServer(stdout=""))[0]
