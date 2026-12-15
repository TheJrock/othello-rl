"""scripts/engine_match.py (spec §4.8, E9): the target comparison's permutation test, games against
the compiled original (skipped when it isn't built: `make lievaart-check`), and the level-3 curve's
nightly join and final-checkpoint check (added Dec 14)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from othello_rl import engine, lievaart
from othello_rl.players import GreedyPlayer, RandomPlayer

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("engine_match", ROOT / "scripts" / "engine_match.py")
script = importlib.util.module_from_spec(_spec)
sys.modules["engine_match"] = script
_spec.loader.exec_module(script)

BINARY = script._lievaart_c().binary_path()
needs_binary = pytest.mark.skipif(
    not BINARY.exists(), reason="the original isn't built: run `make lievaart-check`"
)


def _row(run: str, score: float) -> dict:
    return {"agent": run, "bank": {"score": score}}


RUNS = [f"{t}-{s}/seed{k}" for t in ("env", "negamax") for s in ("naive", "pool") for k in (0, 1)]


def test_target_test_counts_the_splits():
    # N's four runs all above A's: only the true split is that extreme, so p = 1/70.
    rows = [_row(r, (0.7 if r.startswith("negamax") else 0.6) + 0.001 * i) for i, r in enumerate(RUNS)]
    t = script.target_test(rows)
    assert (t["count"], t["splits"]) == (1, 70) and t["p"] == pytest.approx(1 / 70)
    assert t["gap"] == pytest.approx(t["n_mean"] - t["a_mean"]) and t["gap"] > 0.09
    # The other way round, every split is at least as extreme: the test is one-sided (N higher).
    flipped = [_row(r["agent"], 1.3 - r["bank"]["score"]) for r in rows]
    t = script.target_test(flipped)
    assert t["gap"] < 0 and t["count"] == 70 and t["p"] == 1.0


def test_target_test_needs_both_targets():
    with pytest.raises(ValueError):
        script.target_test([_row(r, 0.5) for r in RUNS if r.startswith("env")])


def test_final_runs_are_the_eight():
    runs = script.final_runs()
    if not runs:
        pytest.skip("no 8×8 runs here")
    assert [str(r.relative_to(script.EXP)) for r in runs] == RUNS


def _replay(moves: str) -> engine.State:
    s = engine.initial(8)
    for name in moves.split():
        a = lievaart.PASS if name == "pass" else "abcdefgh".index(name[0]) + 8 * (int(name[1]) - 1)
        assert engine.legal_mask(s)[a], name
        s = engine.step(s, a)[0]
    return s


@needs_binary
@pytest.mark.parametrize("level", [0, 1, 2])
def test_games_against_the_original(level):
    for black, seed in ((RandomPlayer(), 0), (GreedyPlayer(), 1)):
        g = script.play_original(BINARY, level, black, np.random.default_rng(seed))
        # The recorded moves are a legal game from the start, ending in the reported score.
        final = _replay(g["moves"])
        assert engine.is_terminal(final)
        mine, theirs = script._discs(final, agent_black=True)
        assert g["score"] == f"{mine}-{theirs}"
        assert g["result"] == ("win" if mine > theirs else "draw" if mine == theirs else "loss")
        # It deepened once fewer than 15 squares were empty, 2 levels a move, to 10 or 11.
        assert g["deepened_at_empties"] is not None and g["deepened_at_empties"] < 15
        assert g["final_level"] > level and (g["final_level"] - level) % 2 == 0 and g["final_level"] <= 11
        assert g["checked_against_port"] > 15


@needs_binary
def test_a_port_mismatch_stops_the_game(monkeypatch):
    real = lievaart.search
    monkeypatch.setattr(lievaart, "search", lambda s, level: (real(s, level)[0], real(s, level)[1] + 1))
    with pytest.raises(AssertionError, match="port"):
        script.play_original(BINARY, 1, RandomPlayer(), np.random.default_rng(0))


@pytest.mark.parametrize("n_openings", [2, 3])
def test_one_plays_the_first_openings_with_both_colours(monkeypatch, n_openings):
    monkeypatch.setattr(script, "final_player", lambda run: GreedyPlayer())
    monkeypatch.setattr(script.torch, "set_num_threads", lambda n: None)
    r = script.one(("greedy", "unused", 0, n_openings))
    b = r["bank"]
    assert b["games"] == 2 * n_openings == b["wins"] + b["draws"] + b["losses"]
    assert set(r["start"]) == {"as_black", "as_white"} and (r["level"], r["agent"]) == (0, "greedy")


# --- the level-3 curve (added Dec 14) ------------------------------------------------------------


def _curve_row(agent: str, games: int, wdl: tuple[int, int, int]) -> dict:
    return {"agent": agent, "games_trained": games, "bank": dict(zip(("wins", "draws", "losses"), wdl))}


def test_the_final_checkpoints_must_reproduce_e9(tmp_path):
    targets = {
        "rows": [
            {
                "agent": str(run.relative_to(script.EXP)),
                "bank": {"wins": 120 + i, "draws": 6, "losses": 74 - i},
            }
            for i, run in enumerate(script.AGENTS.values())
        ]
    }
    (tmp_path / "engine_match_targets.json").write_text(json.dumps(targets))
    rows = [
        r
        for i, agent in enumerate(script.AGENTS)
        for r in (_curve_row(agent, 980_000, (1, 2, 197)), _curve_row(agent, 1_000_000, (120 + i, 6, 74 - i)))
    ]
    assert len(script.check_finals(rows, tmp_path)) == 2
    rows[-1]["bank"]["wins"] += 1
    rows[-1]["bank"]["losses"] -= 1
    with pytest.raises(AssertionError, match="E9's targets row"):
        script.check_finals(rows, tmp_path)


def test_nightly_scores_join_the_curve_after_the_runs_games(tmp_path):
    august_run = next(iter(script.AGENTS.values()))
    source = str(august_run.relative_to(ROOT))

    def night(copy: str, n: int, total: int, lievaart: dict | None, src: str = source) -> None:
        d = tmp_path / copy / "nights" / f"{n:04d}"
        d.mkdir(parents=True)
        arm = copy.split("-")[1]
        (tmp_path / copy / "copy.json").write_text(json.dumps({"name": copy, "arm": arm, "source": src}))
        bank = {"score": 0.6, "games": 200, "wins": 118, "draws": 4, "losses": 78, "ci": [0.53, 0.67]}
        ev = {"lievaart": {"level": 3, "bank": bank, **(lievaart or {})}} if lievaart is not None else {}
        (d / "eval.json").write_text(json.dumps(ev))
        (d / "meta.json").write_text(json.dumps({"night": n, "total_games": total}))

    night("a-visitor", 1, 110_000, {})
    night("a-visitor", 2, 220_000, None)  # no Lievaart that night
    night("a-control", 1, 112_000, {"level": 2})  # another level
    night("x-visitor", 1, 100_000, {}, src="runs/elsewhere/seed0")  # not a demo agent
    rows = script.nightly_rows(tmp_path)
    assert [(r["copy"], r["night"], r["games_trained"]) for r in rows] == [("a-visitor", 1, 1_110_000)]
    assert rows[0]["agent"] == next(iter(script.AGENTS)) and rows[0]["bank"]["ci95"] == [0.53, 0.67]
