"""Nightly fine-tuning on visitors' games (spec §5.6): visitor games → transitions, the mixed
sampling, the gate, the saved training state, whole nights on a tiny 4×4 setup (continuing, and
recovering from a night cut short), and scripts/nightly.py's checks and report."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import re
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_rl import evaluate, finetune, nets, rundir, visitor
from othello_rl.config import Config
from othello_rl.engine import initial, is_terminal, legal_mask, legal_moves, pass_action, step
from othello_rl.players import NetPlayer
from othello_rl.replay import ReplayBuffer
from othello_rl.selfplay import cut_transitions

ROOT = Path(__file__).resolve().parents[1]


def _nightly():
    spec = importlib.util.spec_from_file_location("nightly", ROOT / "scripts" / "nightly.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["nightly"] = module
    spec.loader.exec_module(module)
    return module


def _record(
    n: int,
    seed: int,
    stop: int | None = None,
    human: str = "black",
    agent: str = "n",
    snapshot: str = "final",
):
    """A random legal game as the demo would record it, cut off after `stop` moves (abandoned)."""
    rng = np.random.default_rng(seed)
    s, moves = initial(n), []
    while not is_terminal(s) and (stop is None or len(moves) < stop):
        a = int(rng.choice(np.flatnonzero(legal_mask(s))))
        moves.append(a)
        s = step(s, a)[0]
    mine, theirs = s.me.bit_count(), s.opp.bit_count()
    black, white = (mine, theirs) if s.black_to_move else (theirs, mine)
    hb = human == "black"
    return {
        "v": 1, "id": str(uuid.UUID(int=seed + 1)), "session": str(uuid.UUID(int=7)), "site": "dev", "n": n,
        "agent": agent, "run": "x", "snapshot": snapshot, "snapshot_games": 0, "model": f"models/{agent}/{snapshot}.onnx",
        "human": human, "moves": moves, "hints": [], "end": "finished" if is_terminal(s) else "abandoned",
        "score": {"human": black if hb else white, "agent": white if hb else black},
    }  # fmt: skip


def _same(t1, t2) -> bool:
    return (
        np.array_equal(t1.s, t2.s)
        and t1.a == t2.a
        and t1.r == t2.r
        and np.array_equal(t1.s2, t2.s2)
        and np.array_equal(t1.mask2, t2.mask2)
        and t1.done == t2.done
    )


# --- visitor games ------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["env", "negamax"])
def test_finished_games_cut_exactly_as_training_does(mode):
    for seed in range(5):
        g = visitor.replay_record(_record(6, seed))
        assert g.finished
        for black in (True, False):
            got = visitor.cut_visitor_transitions(g, black, mode)
            assert len(got) == len(cut_transitions(g.traj, black, mode))
            assert all(_same(a, b) for a, b in zip(got, cut_transitions(g.traj, black, mode)))


@pytest.mark.parametrize("mode", ["env", "negamax"])
def test_abandoned_games_give_a_prefix_of_the_full_game(mode):
    """Cut a game off after k moves: each side's transitions are the first ones the whole game would
    give, none of them terminal. Under negamax that's every move made; under env the side's last move
    is dropped exactly when its next decision isn't in the record (the other side is to move, or the
    side can only pass)."""
    dropped = kept = 0
    for seed in range(12):
        full_rec = _record(6, seed)
        full = visitor.replay_record(full_rec)
        for k in range(1, len(full_rec["moves"]) - 1, 3):
            part = visitor.replay_record(_record(6, seed, stop=k))
            assert not part.finished and len(part.traj.plies) == k
            for black in (True, False):
                got = visitor.cut_visitor_transitions(part, black, mode)
                whole = cut_transitions(full.traj, black, mode)
                assert all(_same(a, b) for a, b in zip(got, whole)) and not any(t.done for t in got)
                made = [i for i in range(k) if part.traj.plies[i].state.black_to_move == black]
                if mode == "env":
                    made = [i for i in made if part.traj.plies[i].action != pass_action(6)]
                    mine_next = part.traj.final.black_to_move == black and legal_moves(part.traj.final) > 0
                    expected = len(made) - (1 if made and not mine_next else 0)
                    dropped += len(made) - expected
                    kept += expected
                else:
                    expected = len(made)
                assert len(got) == expected
    if mode == "env":
        assert dropped and kept  # both cases happened: the last move dropped, and kept


def test_holdout_split_is_stable_and_about_one_in_ten():
    ids = [str(uuid.UUID(int=i)) for i in range(3000)]
    share = np.mean([visitor.is_holdout(i) for i in ids])
    assert 0.08 < share < 0.12
    assert [visitor.is_holdout(i) for i in ids[:50]] == [visitor.is_holdout(i) for i in ids[:50]]


def test_load_games_skips_other_boards_and_bad_records(tmp_path):
    path = tmp_path / "games.jsonl"
    bad = _record(8, 3)
    bad["moves"] = [0, *bad["moves"]]  # a1 isn't legal from the start
    rows = [
        {"received_at": "2026-12-02", "record": _record(8, 1)},
        {"received_at": "2026-12-01", "record": _record(8, 2, stop=10)},
        {"received_at": "2026-12-03", "record": _record(6, 4)},
        {"received_at": "2026-12-04", "record": bad},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    games, skipped = visitor.load_games(path, 8)
    assert [g.received_at for g in games] == ["2026-12-01", "2026-12-02"] and skipped == 2
    assert [g.finished for g in games] == [False, True]
    assert visitor.load_games(tmp_path / "missing.jsonl") == ([], 0)


def test_agent_positions_in_lost_games():
    lost = next(g for s in range(40) if (g := visitor.replay_record(_record(6, s))).agent_lost())
    won = next(
        g for s in range(40) if (g := visitor.replay_record(_record(6, s))).finished and not g.agent_lost()
    )
    early = visitor.replay_record({**_record(6, 0), "snapshot": "early"})
    positions = visitor.agent_positions_in_lost_games([lost, won, early], "n")
    assert positions and all(not s.black_to_move for s, _ in positions)  # the visitor was Black
    assert all(legal_mask(s).sum() >= 2 and legal_mask(s)[a] for s, a in positions)
    assert visitor.agent_positions_in_lost_games([lost], "a") == []


# --- sampling, gate, state ----------------------------------------------------------------------


def test_visitor_share_and_mixed_batches():
    assert finetune.visitor_share(0, 100) == 0.0
    assert finetune.visitor_share(30_000, 6_000_000) == pytest.approx(30_000 / 6_030_000)
    g = visitor.replay_record(_record(4, 0))
    own, vis = ReplayBuffer(1000, 4), ReplayBuffer(1000, 4)
    own.extend(cut_transitions(g.traj, True, "negamax") * 50)
    rng = np.random.default_rng(0)
    batch, k = finetune.mixed_batch(own, None, 64, rng, True, "cpu")
    assert k == 0 and batch.s.shape == (64, 3, 4, 4)
    vis.extend(cut_transitions(g.traj, False, "negamax") * 50)  # as many as own: p = 0.5
    ks = [finetune.mixed_batch(own, vis, 64, rng, True, "cpu")[1] for _ in range(200)]
    assert 30 < np.mean(ks) < 34
    batch, k = finetune.mixed_batch(own, vis, 64, rng, False, "cpu")
    assert batch.a.shape == (64,) and batch.mask2.shape == (64, 17)


def test_gate_decision():
    """Arguments: the mean against the published version, the mean against the original, positional for
    the copy and the published version, positional's games."""
    g = finetune.gate_decision(0.56, 0.57, 0.90, 0.90, 400)
    assert g["passed"] and g["positional_floor"] == pytest.approx(0.90 - 2 * np.sqrt(2 * 0.09 / 400))
    assert finetune.gate_decision(0.55, 0.55, 0.90, 0.90, 400)["passed"]  # the bar itself passes
    assert not finetune.gate_decision(0.549, 0.60, 0.90, 0.90, 400)["passed"]  # short against the published
    assert not finetune.gate_decision(0.60, 0.549, 0.90, 0.90, 400)["passed"]  # short against the original
    assert not finetune.gate_decision(0.60, 0.60, 0.85, 0.90, 400)["passed"]  # positional fell too far
    assert finetune.gate_decision(0.60, 0.60, 0.87, 0.90, 400)["passed"]  # within 2 SE (≈ 0.042)


def _images(s) -> set:
    """A position and its 8 symmetric images, as exact states."""
    from othello_rl.engine import transform_state

    return {transform_state(s, k) for k in range(8)}


@pytest.fixture(scope="module")
def sets_8x8():
    return {**finetune.gate_sets(8), "test": finetune.testing_bank(8)}


@pytest.mark.parametrize(("name", "size"), [("second", 200), ("third", 200), ("test", 600)])
def test_the_other_sets_share_nothing_with_the_gates(sets_8x8, name, size):
    """No opening of the second, third or test set is a gate opening, a play API opening, or (even
    mirrored) a position two plies on from a gate opening, which every 12-disc position a gate game
    reaches is. Checked by brute force over exact states, not with the module's own symmetry key."""
    bank, gate = sets_8x8[name], sets_8x8["gate"]
    assert gate == finetune.gate_bank(8) and sets_8x8["second"] == finetune.confirm_bank(8)
    again = finetune.testing_bank(8) if name == "test" else finetune.gate_sets(8)[name]
    assert len(bank) == size and again == bank  # the same every night
    assert all((s.me | s.opp).bit_count() == 12 and not is_terminal(s) for s in bank)
    images = [_images(s) for s in bank]
    assert all(not (a & b) for i, a in enumerate(images) for b in images[:i])  # distinct up to symmetry
    every_image = set().union(*images)
    assert not every_image & set(gate)
    two_on = {
        step(s1, int(b))[0]
        for s in gate
        for a in np.flatnonzero(legal_mask(s))
        for s1 in [step(s, int(a))[0]]
        for b in np.flatnonzero(legal_mask(s1))
    }
    assert not every_image & two_on
    play = json.loads((ROOT / "collector" / "play_openings_8x8.json").read_text())["openings"]
    play_states = set()
    for seq in play:
        s = initial(8)
        for sq in seq:
            s = step(s, "abcdefgh".index(sq[0]) + 8 * (int(sq[1]) - 1))[0]
        play_states.add(s)
    assert not every_image & play_states


def test_the_third_set_shares_nothing_with_the_second(sets_8x8):
    """Not even mirrored (brute force over exact states). A 12-disc opening reaches no other 12-disc
    position, so this keeps every game on one set out of the other's."""
    second = set().union(*(_images(s) for s in sets_8x8["second"]))
    assert not second & set(sets_8x8["third"])
    assert sets_8x8["third"] != sets_8x8["second"] and len(set(sets_8x8["third"])) == 200


def test_the_test_set_shares_nothing_with_the_second_or_third(sets_8x8):
    """Not even mirrored, so no game on it is one the gate played (brute force over exact states)."""
    for name in ("second", "third"):
        assert not set().union(*(_images(s) for s in sets_8x8[name])) & set(sets_8x8["test"])


def test_reachable_keys_follow_passes():
    """A position two moves on through a pass in between (move, pass, move) counts too."""

    def moves(x) -> list[int]:  # placements only, no pass
        return [int(a) for a in np.flatnonzero(legal_mask(x)[: x.n * x.n])]

    rng = np.random.default_rng(0)
    found = None
    for _ in range(2000):  # random 4×4 games until a move leaves the opponent only a pass
        s = initial(4)
        while not is_terminal(s) and found is None:
            for a in moves(s):
                t = step(s, a)[0]
                if not is_terminal(t) and not moves(t):
                    found = (s, a, t)
                    break
            s = step(s, int(rng.choice(np.flatnonzero(legal_mask(s)))))[0]
        if found:
            break
    s, a, t = found
    discs = (s.me | s.opp).bit_count() + 2
    keys = finetune.reachable_keys([s], discs)
    after_pass = step(t, pass_action(4))[0]
    through_pass = {finetune.symmetry_key(step(after_pass, b)[0]) for b in moves(after_pass)}
    assert through_pass and through_pass <= keys


def test_gate_bank_extends_the_standard_bank():
    """The gate's 200 openings start with exactly data/openings_8x8.json's 100."""
    standard = evaluate.load_states(ROOT / "data" / "openings_8x8.json")
    bank = finetune.gate_bank(8)
    assert len(bank) == 200 and bank[:100] == standard and len(set(bank)) == 200


def test_state_round_trip(tmp_path):
    cfg = Config(board=4, channels=4, layers=1, replay_capacity=200)
    torch.manual_seed(0)
    ckpt = tmp_path / "w.pt"
    nets.save_checkpoint(ckpt, nets.build_net(cfg))
    state = finetune.fresh_state(cfg, ckpt)
    g = visitor.replay_record(_record(4, 1))
    state.buffer.extend(cut_transitions(g.traj, True, "env") * 40)
    loss = state.online(torch.ones(2, 3, 4, 4)).sum()
    loss.backward()
    state.opt.step()
    state.games, state.grad_steps, state.night = 1234, 56, 3
    finetune.save_state(state, tmp_path / "state")
    back = finetune.load_state(tmp_path / "state", cfg)
    assert (back.games, back.grad_steps, back.night) == (1234, 56, 3)
    for a, b in zip(state.online.state_dict().values(), back.online.state_dict().values()):
        assert torch.equal(a, b)
    assert back.opt.state_dict()["state"][0]["step"] == state.opt.state_dict()["state"][0]["step"]
    assert (back.buffer.size, back.buffer.ptr) == (state.buffer.size, state.buffer.ptr)
    assert np.array_equal(back.buffer.s[: back.buffer.size], state.buffer.s[: state.buffer.size])
    (tmp_path / "state" / "DONE").unlink()
    with pytest.raises(FileNotFoundError):
        finetune.load_state(tmp_path / "state", cfg)


# --- whole nights on 4×4 ------------------------------------------------------------------------


def _fake_source(root: Path, target: str, sampling: str, seed: int) -> Path:
    cfg = Config(
        exp="demo", board=4, channels=4, layers=1, games=40, eval_every=10, target=target, sampling=sampling,
        seed=seed, pool_groups=1, openings="data/openings_4x4.json", solver_table=None, runs_root=str(root),
        parallel_games=8, replay_capacity=400, batch_size=32, transitions_per_grad_step=4,
    )  # fmt: skip
    run = rundir.prepare_run_dir(cfg)
    for g in range(0, 41, 10):
        torch.manual_seed(g + seed)
        nets.save_checkpoint(rundir.checkpoint_path(run, g), nets.build_net(cfg))
    return run


@pytest.fixture
def setup(tmp_path):
    runs = tmp_path / "runs"
    _fake_source(runs, "env", "pool", 1)
    _fake_source(runs, "negamax", "naive", 2)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "agents": [
                    {"id": "a", "run": "demo/env-pool/seed1"},
                    {"id": "n", "run": "demo/negamax-naive/seed2"},
                ]
            }
        )
    )
    games = tmp_path / "games.jsonl"
    rows = [
        {"received_at": f"t{i:03d}", "record": _record(4, i, stop=None if i % 3 else 5, agent="an"[i % 2])}
        for i in range(40)
    ]
    games.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path, runs, manifest, games


def _night(setup, name, **kw):
    tmp, runs, manifest, games = setup
    kw.setdefault("warmup", 100)
    return finetune.run_night(
        name, 1.5 / 3600, root=tmp / "ft", device="cpu", games_file=games, openings=4, lievaart=False,
        manifest=manifest, runs_root=runs, **kw,
    )  # fmt: skip


def test_nights_continue_and_recover(setup):
    tmp = setup[0]
    d1 = _night(setup, "a-visitor")
    assert d1.name == "0001" and (d1 / "state" / "DONE").exists()
    m1 = json.loads((d1 / "meta.json").read_text())
    ev = json.loads((d1 / "eval.json").read_text())
    assert m1["seed"] == 1 and m1["training"]["games"] > 0 and m1["training"]["grad_steps"] > 0
    assert m1["training"]["visitor_rows"] > 0 and 0 < m1["training"]["visitor_share_mean"] < 1
    assert m1["visitor_games"]["train"] + m1["visitor_games"]["holdout"] == 40
    assert set(ev) >= {
        "vs_initial",
        "vs_positional",
        "vs_published",
        "published_vs_positional",
        "gate",
        "holdout",
        "vs_initial_sets",
        "vs_initial_mean",
        "vs_published_sets",
        "vs_published_mean",
    }
    assert ev["vs_initial_mean"]["games"] == 3 * 8 and set(ev["vs_initial_sets"]) == set(finetune.GATE_SETS)
    assert (
        ev["vs_published"] == ev["vs_initial"]
    )  # nothing published yet: the initial one is the published one
    assert ev["vs_initial"]["games"] == 8 and "lievaart" not in ev
    copy = json.loads((tmp / "ft" / "a-visitor" / "copy.json").read_text())
    assert copy["source"].endswith("demo/env-pool/seed1")

    d2 = _night(setup, "a-visitor")
    m2 = json.loads((d2 / "meta.json").read_text())
    assert d2.name == "0002" and m2["seed"] == 2
    assert m2["total_games"] == m1["total_games"] + m2["training"]["games"]
    assert m2["total_grad_steps"] == m1["total_grad_steps"] + m2["training"]["grad_steps"]
    assert not (d1 / "state").exists() and (d2 / "state" / "DONE").exists()  # only the latest keeps one

    # A night cut short: its folder (with a half-written state) is left as .partial.
    partial = d2.parent / "0003.partial"
    (partial / "state").mkdir(parents=True)
    (partial / "log.jsonl").write_text("")
    d3 = _night(setup, "a-visitor")
    m3 = json.loads((d3 / "meta.json").read_text())
    assert d3.name == "0003" and any("cut short" in n for n in m3["notes"])
    failed = list(d3.parent.glob("0003.failed-*"))
    assert len(failed) == 1 and not (failed[0] / "state").exists() and (failed[0] / "log.jsonl").exists()
    assert m3["total_games"] == m2["total_games"] + m3["training"]["games"]  # continued from night 2
    # August's pool: the source run's 5 checkpoints, plus one per complete night before this one.
    pools = [rundir._read_jsonl(d / "log.jsonl")[0]["pool_size"] for d in (d1, d2, d3)]
    assert pools == [5, 6, 7]


def test_control_has_no_visitor_data_and_no_gate(setup):
    d = _night(setup, "n-control")
    meta = json.loads((d / "meta.json").read_text())
    ev = json.loads((d / "eval.json").read_text())
    assert meta["training"]["visitor_rows"] == 0 and meta["training"]["visitor_share_mean"] == 0
    assert (
        "gate" not in ev and "vs_published" not in ev and "holdout" in ev
    )  # held-out metrics for all copies
    # Every copy plays the original on all three sets; a control plays nothing else.
    assert set(ev["vs_initial_sets"]) == set(finetune.GATE_SETS) and "vs_published_sets" not in ev
    # The start games against the published version are for every copy, controls included.
    assert set(ev["start_vs_published"]) == {"published", "as_black", "as_white"}


def test_start_games_are_one_greedy_game_per_colour_from_the_start():
    cfg = Config(board=4, channels=4, layers=1)
    torch.manual_seed(3)
    p = NetPlayer(nets.build_net(cfg), epsilon=0.0)
    games = evaluate.start_games(p, p, 4, np.random.default_rng(0))
    b, w = games["as_black"], games["as_white"]
    # The same deterministic net on both sides plays one game twice: the two records mirror each other.
    assert b["score"] == "-".join(reversed(w["score"].split("-")))
    assert {b["result"], w["result"]} in ({"win", "loss"}, {"draw"})
    mine, theirs = map(int, b["score"].split("-"))
    assert b["result"] == ("win" if mine > theirs else "loss" if mine < theirs else "draw")


def test_start_games_leave_the_other_evals_as_they_were(setup, monkeypatch):
    """They're played last, so the other matches' random draws (tie breaks) are what they were."""
    d = _night(setup, "a-visitor")
    info = finetune.copy_info(setup[0] / "ft", "a-visitor")
    cfg = rundir.load_run_config(d)
    initial_ckpt = rundir.list_checkpoints(info.source)[-1][1]
    data = visitor.VisitorData.load(setup[3], cfg.board, cfg.target)

    def evals() -> dict:
        net = nets.load_net(d / "ckpt.pt", cfg)
        rng = np.random.default_rng(0)
        out = finetune.evaluate_night(
            net, cfg, info, initial_ckpt, initial_ckpt, data, rng, openings=4, lievaart=False
        )
        return {k: v for k, v in out.items() if k != "start_vs_published"}

    with_start = evals()
    monkeypatch.setattr(finetune.evaluate, "start_games", lambda *args: {})
    assert evals() == with_start


def _eval_setup(setup):
    d = _night(setup, "a-visitor")
    info = finetune.copy_info(setup[0] / "ft", "a-visitor")
    cfg = rundir.load_run_config(d)
    return d, info, cfg, rundir.list_checkpoints(info.source)[-1][1]


def _same_net(player, ckpt: Path, cfg) -> bool:
    want = nets.load_net(ckpt, cfg).state_dict()
    return all(torch.equal(v.cpu(), want[k]) for k, v in player.net.state_dict().items())


@pytest.mark.parametrize(
    ("vs_published", "vs_original", "passed"),
    [
        ((0.60, 0.56, 0.52), (0.60, 0.56, 0.52), True),  # the means pass though the third set alone is short
        ((0.60, 0.56, 0.52), (0.58, 0.55, 0.50), False),  # short against the original (mean 0.543)
        ((0.56, 0.54, 0.53), (0.60, 0.60, 0.60), False),  # short against the published version (0.543)
    ],
)
def test_the_gate_plays_three_sets_against_the_live_version_and_the_original(
    setup, monkeypatch, vs_published, vs_original, passed
):
    """Each set once against each, and the decision is on the two means."""
    d, info, cfg, initial_ckpt = _eval_setup(setup)
    published = d / "ckpt.pt"  # a version other than the initial one is live
    sets = finetune.gate_sets(cfg.board, 4)
    played = []

    def fake_match(p1, p2, openings, rng):
        if not isinstance(p2, NetPlayer):  # positional: 0.9 for the copy and the published version
            score = 0.9
        else:
            name = next(n for n, s in sets.items() if list(openings) == s)
            who = "published" if _same_net(p2, published, cfg) else "original"
            assert who == "published" or _same_net(p2, initial_ckpt, cfg)
            played.append((who, name))
            score = dict(zip(finetune.GATE_SETS, vs_published if who == "published" else vs_original))[name]
        wins = round(score * 1000)
        return {"score": score, "games": 1000, "wins": wins, "draws": 0, "losses": 1000 - wins, "ci": [0, 1]}

    monkeypatch.setattr(finetune, "match", fake_match)
    net = nets.load_net(d / "ckpt.pt", cfg)
    out = finetune.evaluate_night(
        net, cfg, info, initial_ckpt, published, None, np.random.default_rng(0), openings=4, lievaart=False
    )
    assert sorted(played) == sorted((w, n) for w in ("original", "published") for n in finetune.GATE_SETS)
    assert out["gate"]["passed"] is passed
    assert out["gate"]["h2h"] == pytest.approx(np.mean(vs_published), abs=1e-3)
    assert out["gate"]["vs_original"] == pytest.approx(np.mean(vs_original), abs=1e-3)
    assert out["vs_initial_mean"]["games"] == 3000 and out["vs_published_mean"]["games"] == 3000


def test_with_nothing_published_the_original_is_played_once_per_set(setup, monkeypatch):
    d, info, cfg, initial_ckpt = _eval_setup(setup)
    nets_played = []
    real = finetune.match

    def counting(p1, p2, openings, rng):
        if isinstance(p2, NetPlayer):
            nets_played.append(p2)
        return real(p1, p2, openings, rng)

    monkeypatch.setattr(finetune, "match", counting)
    net = nets.load_net(d / "ckpt.pt", cfg)
    out = finetune.evaluate_night(
        net, cfg, info, initial_ckpt, initial_ckpt, None, np.random.default_rng(0), openings=4, lievaart=False
    )
    assert len(nets_played) == 3 and out["vs_published_sets"] == out["vs_initial_sets"]
    assert out["gate"]["h2h"] == out["gate"]["vs_original"] == out["vs_initial_mean"]["score"]


def test_the_other_sets_are_played_after_the_gate_sets_matches(setup, monkeypatch):
    """So the gate set's matches (and Lievaart's) draw from the generator what they always did. Checked
    by the order of the calls: the draws only matter on exact ties, which tiny test nets rarely make."""
    d, info, cfg, initial_ckpt = _eval_setup(setup)
    data = visitor.VisitorData.load(setup[3], cfg.board, cfg.target)
    sets = finetune.gate_sets(cfg.board, 4)
    order = []
    real = finetune.match

    def spy(p1, p2, openings, rng):
        order.append(next(n for n, s in sets.items() if list(openings) == s))
        return real(p1, p2, openings, rng)

    monkeypatch.setattr(finetune, "match", spy)
    net = nets.load_net(d / "ckpt.pt", cfg)
    finetune.evaluate_night(
        net,
        cfg,
        info,
        initial_ckpt,
        d / "ckpt.pt",
        data,
        np.random.default_rng(0),
        openings=4,
        lievaart=False,
    )
    # The gate set: vs the original, vs positional, vs the published version, the published vs positional.
    assert order[:4] == ["gate"] * 4 and sorted(order[4:]) == ["second", "second", "third", "third"]


def test_no_night_plays_the_test_set(setup, monkeypatch):
    """The test set is for the site's score once a version has passed, so nothing a night decides on,
    or even logs, comes from it."""
    d, info, cfg, initial_ckpt = _eval_setup(setup)
    data = visitor.VisitorData.load(setup[3], cfg.board, cfg.target)
    test = set(finetune.testing_bank(cfg.board, 4))
    played = []
    real = finetune.match

    def spy(p1, p2, openings, rng):
        played.extend(openings)
        return real(p1, p2, openings, rng)

    monkeypatch.setattr(finetune, "match", spy)
    control = finetune.CopyInfo("a-control", "a", "control", info.source)
    for copy in (info, control):
        net = nets.load_net(d / "ckpt.pt", cfg)
        rng = np.random.default_rng(0)
        finetune.evaluate_night(
            net, cfg, copy, initial_ckpt, d / "ckpt.pt", data, rng, openings=4, lievaart=False
        )
    assert played and not test & set(played)


def test_meta_records_the_code_the_night_started_with(setup, monkeypatch):
    """A commit made while the copy trains isn't the night's code."""
    repo = {"commit": "start", "dirty": False}
    monkeypatch.setattr(rundir, "git_info", lambda: dict(repo))
    train_night = finetune.train_night

    def train_then_commit(*args, **kwargs):
        out = train_night(*args, **kwargs)
        repo.update(commit="later", dirty=True)
        return out

    monkeypatch.setattr(finetune, "train_night", train_then_commit)
    meta = json.loads((_night(setup, "n-control") / "meta.json").read_text())
    assert (meta["commit"], meta["dirty"]) == ("start", False)


def test_the_report_notes_code_that_changed_during_the_night():
    code_changed = _nightly().code_changed
    start = {"commit": "6dd6c6a0", "dirty": False}
    assert code_changed(start, start) is None
    note = code_changed(start, {"commit": "93386aa0", "dirty": False})
    assert "6dd6c6a" in note and "93386aa" in note  # what the copies ran, and what's there now
    assert code_changed(start, {**start, "dirty": True})  # an uncommitted edit made mid-night
    assert code_changed({**start, "dirty": True}, {**start, "dirty": True}) is None  # dirty from the start


def test_restart_from_starts_afresh(setup):
    _night(setup, "n-visitor")
    source = setup[1] / "demo" / "negamax-naive" / "seed2"
    d = _night(setup, "n-visitor", restart_from=rundir.list_checkpoints(source)[-1][1])
    meta = json.loads((d / "meta.json").read_text())
    assert meta["restarted_from"] and meta["total_games"] == meta["training"]["games"]


def test_warmup_holds_back_gradient_steps(setup):
    """A fresh start plays without learning until its own buffer holds the warm-up's transitions
    (clamped to the buffer's capacity): far more than 1.5 s of 4×4 games make here."""
    d = _night(setup, "n-control", warmup=10**9, overrides={"replay_capacity": 10**6})
    t = json.loads((d / "meta.json").read_text())["training"]
    assert t["games"] > 0 and t["grad_steps"] == 0 and not t["warm"]
    assert t["warmup_transitions"] == t["transitions"] > 0


def test_steps_only_count_transitions_after_the_warmup(setup):
    """One step per transitions_per_grad_step (4 here) of the transitions collected after warming
    up, never a burst for the warm-up's own."""
    d = _night(setup, "n-control", warmup=350)  # ~3 rounds of 8 4×4 games
    t = json.loads((d / "meta.json").read_text())["training"]
    after = t["transitions"] - t["warmup_transitions"]
    assert t["warm"] and t["warmup_transitions"] >= 350 and after > 0
    assert after // 4 - 1 <= t["grad_steps"] <= after // 4


# --- scripts/nightly.py -------------------------------------------------------------------------


def test_ac_power_parsing():
    nightly = _nightly()
    assert nightly.on_ac_power("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged;")
    assert not nightly.on_ac_power("Now drawing from 'Battery Power'\n -InternalBattery-0\t80%; discharging;")
    assert not nightly.on_ac_power("")


def test_lock(tmp_path):
    nightly = _nightly()
    (tmp_path / "nightly.lock").write_text("999999999")  # no such process
    taken, note = nightly.take_lock(tmp_path)
    assert taken and "stale" in note
    taken, note = nightly.take_lock(tmp_path)  # this process holds it now
    assert not taken and "already running" in note


def _fake_nights(copy_dir: Path, scores, restarted=(), vs_initial=None, means=None):
    """Nights scoring `scores` against the published version on the gate's set, and `vs_initial`
    against the initial snapshot (by default the same: nothing published). With `means`, each night
    also has a mean over the three sets against the published version (None: a night before Dec 12)."""
    for i, s in enumerate(scores, start=1):
        d = copy_dir / "nights" / f"{i:04d}"
        d.mkdir(parents=True)
        initial = s if vs_initial is None else vs_initial[i - 1]
        ev = {"vs_initial": {"score": initial}, "vs_published": {"score": s}}
        if means is not None and means[i - 1] is not None:
            ev["vs_published_mean"] = {"score": means[i - 1]}
        (d / "eval.json").write_text(json.dumps(ev))
        (d / "meta.json").write_text(json.dumps({"restarted_from": "x" if i in restarted else None}))


def test_rollback_rule(tmp_path):
    nightly = _nightly()
    _fake_nights(tmp_path / "n-visitor", [0.5, 0.44, 0.40, 0.43])
    assert nightly.rollback_due(tmp_path, "n-visitor")
    _fake_nights(tmp_path / "a-visitor", [0.44, 0.40, 0.46])
    assert not nightly.rollback_due(tmp_path, "a-visitor")
    _fake_nights(tmp_path / "x-visitor", [0.40, 0.40, 0.40, 0.40], restarted=(3,))  # only nights 3-4 count
    assert not nightly.rollback_due(tmp_path, "x-visitor")


def test_rollback_uses_the_three_set_mean_where_a_night_has_one(tmp_path):
    """The mean over 1,200 games decides, not the gate's set alone; a night from before the mean
    existed counts by its gate set."""
    nightly = _nightly()
    _fake_nights(tmp_path / "n-visitor", [0.40, 0.40, 0.40], means=[0.44, 0.47, 0.44])  # one mean clears it
    assert not nightly.rollback_due(tmp_path, "n-visitor")
    _fake_nights(tmp_path / "a-visitor", [0.50, 0.50, 0.50], means=[0.44, 0.44, 0.44])
    assert nightly.rollback_due(tmp_path, "a-visitor")
    _fake_nights(tmp_path / "x-visitor", [0.44, 0.50, 0.50], means=[None, 0.44, 0.43])  # an old night first
    assert nightly.rollback_due(tmp_path, "x-visitor")
    _fake_nights(tmp_path / "y-visitor", [0.46, 0.40, 0.40], means=[None, 0.44, 0.43])
    assert not nightly.rollback_due(tmp_path, "y-visitor")


def test_rollback_is_measured_against_the_published_version(tmp_path):
    """After a publish, a copy that has lost the published version's gains rolls back even though it
    still beats the original; one that trails only the original doesn't."""
    nightly = _nightly()
    _fake_nights(tmp_path / "n-visitor", [0.44, 0.40, 0.43], vs_initial=[0.56, 0.52, 0.55])
    assert nightly.rollback_due(tmp_path, "n-visitor")
    _fake_nights(tmp_path / "a-visitor", [0.50, 0.52, 0.48], vs_initial=[0.44, 0.40, 0.43])
    assert not nightly.rollback_due(tmp_path, "a-visitor")


def test_a_control_rolls_back_with_its_visitor_copy_to_the_matching_checkpoint(tmp_path):
    nightly = _nightly()
    root = tmp_path / "ft"
    source = _fake_source(tmp_path / "runs", "env", "pool", 1)
    initial = rundir.list_checkpoints(source)[-1][1]
    _fake_nights(root / "a-visitor", [0.44, 0.40, 0.43])  # due
    _fake_nights(root / "a-control", [0.60, 0.60, 0.60])  # its own scores never matter
    for copy in ("a-visitor", "a-control"):
        (root / copy / "copy.json").write_text(
            json.dumps({"name": copy, "agent": "a", "arm": copy[2:], "source": str(source)})
        )
    both = ["a-visitor", "a-control"]

    # Nothing published: both go back to the original, level again.
    assert nightly.restarts(root, both) == {"a-visitor": initial, "a-control": initial}
    # After a publish: the visitor copy to the published version, its control to the control's
    # checkpoint saved with it.
    published = {"checkpoint": "ft/a-visitor/nights/0001/ckpt.pt"}
    published["control_checkpoint"] = "ft/a-control/nights/0001/ckpt.pt"
    (root / finetune.PUBLISHED_FILE).write_text(json.dumps({"a": published}))
    assert nightly.restarts(root, both) == {
        "a-visitor": Path(published["checkpoint"]),
        "a-control": Path(published["control_checkpoint"]),
    }
    # A control runs in step with its visitor copy: it doesn't roll back on a night its visitor copy
    # doesn't run, and nothing rolls back when the visitor copy isn't due.
    assert set(nightly.restarts(root, ["a-control"])) == set()
    assert set(nightly.restarts(root, ["a-visitor"])) == {"a-visitor"}
    _fake_nights(root / "n-visitor", [0.50, 0.50, 0.50])
    assert nightly.restarts(root, ["n-visitor", "n-control"]) == {}


def _row(text: str, title: str, label: str) -> list[str]:
    """The cells of a report table's row (columns are 3+ spaces apart)."""
    section = text.split(title, 1)[1].split("\n\n", 1)[0]
    line = next(x for x in section.splitlines() if x.strip().startswith(label))
    return [c.strip() for c in re.split(r"\s{3,}", line.strip())]


def test_report(setup, tmp_path):
    nightly = _nightly()
    _night(setup, "a-visitor")
    _night(setup, "n-control")
    root = setup[0] / "ft"
    args = argparse.Namespace(
        hours=5.0,
        device="mps",
        copies=["a-visitor", "n-control", "n-visitor"],
        games_file=setup[3],
        root=root,
    )
    path = nightly.write_report(
        root,
        "2026-12-20",
        ["collector health: ok"],
        {"a-visitor": 0, "n-control": 0, "n-visitor": 1},
        {"n-visitor": tmp_path / "none.log"},
        args,
    )
    text = path.read_text()
    meta = json.loads((root / "a-visitor" / "nights" / "0001" / "meta.json").read_text())
    ev = json.loads((root / "a-visitor" / "nights" / "0001" / "eval.json").read_text())
    train = _row(text, "Training", "August + visitors")
    assert train[1] == "1" and train[3] == f"{meta['training']['games']:,}"
    assert _row(text, "Training", "Nash control")[6] == "–"  # no visitor data for a control
    # Against the original: the mean over the three sets.
    assert _row(text, "Evaluation", "August + visitors")[1].startswith(
        f"{ev['vs_initial_mean']['score']:.3f}"
    )
    for label, copy in (("August + visitors", "a-visitor"), ("Nash control", "n-control")):
        sp = json.loads((root / copy / "nights" / "0001" / "eval.json").read_text())["start_vs_published"]
        cells = _row(text, "From the start", label)[1:]
        assert cells == [f"{sp[c]['result']} {sp[c]['score']}" for c in ("as_black", "as_white")]
    gate = _row(text, "Gate", "August + visitors")
    assert gate[1] == "the original"  # nothing published: the gate played the copy's source
    sets = ev["vs_published_sets"]
    assert gate[2:5] == [f"{sets[s]['score']:.3f}" for s in ("gate", "second", "third")]
    assert gate[5] == f"{ev['gate']['h2h']:.3f}" and gate[6] == f"{ev['gate']['vs_original']:.3f}"
    assert gate[-1] in ("PASSED", "not passed")
    assert "Nash control" not in text.split("Gate", 1)[1].split("\n\n", 1)[0]  # controls have no gate
    assert "FAILED: Nash + visitors (exit 1)" in text and "collector health: ok" in text
    # make morning renders the same report from the saved data.
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        nightly.report(argparse.Namespace(root=root))
    assert out.getvalue() == text
    assert nightly.write_report(root, "2026-12-20", [], {}, {}, args).name == "2026-12-20-2.md"
    assert (root / "reports" / "latest.txt").read_text() == "2026-12-20-2.md"


def _report_with_gate(setup, **gate) -> str:
    """The report of a night of a-visitor whose eval.json gate is changed by `gate`."""
    nightly = _nightly()
    d = _night(setup, "a-visitor")
    ev = json.loads((d / "eval.json").read_text())
    ev["gate"].update(gate)
    ev["gate"] = {k: v for k, v in ev["gate"].items() if v is not None}
    (d / "eval.json").write_text(json.dumps(ev))
    root = setup[0] / "ft"
    args = argparse.Namespace(hours=5.0, device="mps", copies=["a-visitor"], games_file=setup[3], root=root)
    return nightly.write_report(root, "2026-12-20", [], {"a-visitor": 0}, {}, args).read_text()


def test_report_lists_a_three_set_pass_as_a_candidate(setup):
    text = _report_with_gate(setup, passed=True, h2h=0.5612, vs_original=0.5701)
    gate = _row(text, "Gate", "August + visitors")
    assert gate[5:7] == ["0.561", "0.570"] and gate[-1] == "PASSED"
    assert "August + visitors: " in text.split("Publish candidates", 1)[1]


def test_report_shows_an_old_two_check_gate_without_making_it_a_candidate(setup):
    """A night gated before Dec 12 (re-rendered by make morning): its two checks, and make publish
    no longer takes it, so it isn't listed as a candidate."""
    text = _report_with_gate(
        setup, passed=True, h2h=0.58, first_passed=True, confirm=0.5612, vs_original=None, sets=None
    )
    gate = _row(text, "Gate", "August + visitors")
    assert gate[2:7] == ["0.580", "0.561", "–", "–", "–"] and gate[-1].startswith("PASSED")
    assert gate[-1] != "PASSED"  # marked as the old rule
    assert "Publish candidates" not in text


def test_report_names_a_published_night_as_the_gates_opponent(setup):
    nightly = _nightly()
    d = _night(setup, "a-visitor")
    root = setup[0] / "ft"
    ev = json.loads((d / "eval.json").read_text())
    ev["published"] = str(root / "a-visitor" / "nights" / "0008" / "ckpt.pt")
    (d / "eval.json").write_text(json.dumps(ev))
    args = argparse.Namespace(hours=5.0, device="mps", copies=["a-visitor"], games_file=setup[3], root=root)
    text = nightly.write_report(root, "2026-12-20", [], {"a-visitor": 0}, {}, args).read_text()
    assert _row(text, "Gate", "August + visitors")[1] == "night 8"


def test_reports_from_before_tables_are_rendered_from_their_notes(setup):
    nightly = _nightly()
    _night(setup, "a-visitor")
    root = setup[0] / "ft"
    old = root / "reports" / "2026-12-01.md"
    old.parent.mkdir(parents=True)
    old.write_text(
        "# Night of 2026-12-01\n\n5.0 h of training per copy on mps.\n\n- visitor games: pulled 27 games\n"
        "- collector health: ok\n\n## a-visitor: August, with visitor games\n- night 1: trained ...\n"
        "\n## n-visitor: Nash, with visitor games\nFAILED (exit 2); its last complete state is kept.\n"
    )
    doc = nightly.doc_from_markdown(old)
    assert doc["notes"] == ["visitor games: pulled 27 games", "collector health: ok"]
    assert doc["codes"] == {"a-visitor": 0, "n-visitor": 2} and doc["hours"] == "5.0"
    text = nightly.render(root, doc)
    assert (
        _row(text, "Training", "August + visitors")[1] == "1" and "FAILED: Nash + visitors (exit 2)" in text
    )


def test_the_report_summarises_play_api_games_by_key_and_day(tmp_path):
    nightly = _nightly()

    def api(seed, opening, bot_black, human, agent, day="2026-12-03"):
        r = {
            **_record(4, seed),
            "site": "api/boss",
            "opening": opening,
            "human": "black" if bot_black else "white",
        }
        r["score"] = {"human": human, "agent": agent}
        return {"received_at": f"{day}T05:00:00+00:00", "record": r}

    rows = [api(1, 4, True, 10, 6), api(2, 4, False, 3, 13), api(3, 0, True, 9, 7), api(4, 0, False, 8, 8)]
    rows.append({"received_at": "2026-12-03T05:00:00+00:00", "record": _record(4, 5)})  # a visitor's game
    path = tmp_path / "g.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = {r["record"]["id"] for r in rows}
    (row,) = nightly.play_api_summary(path, ids)
    # day, key, agent, openings, won, lost, drawn, from the start as Black, as White, model
    assert row[:9] == ["2026-12-03", "boss", "Nash", "2", "1", "1", "0", "win 9-7", "draw 8-8"]
    assert nightly.play_api_summary(path, set()) == []  # nothing new since the last night


def test_new_games_are_new_since_the_last_night_however_often_they_are_pulled(tmp_path):
    nightly = _nightly()
    root, games = tmp_path / "ft", tmp_path / "g.jsonl"
    night = root / "a-visitor" / "nights" / "0001"
    night.mkdir(parents=True)
    (night / "meta.json").write_text(json.dumps({"started": "2026-12-02T05:00:00+00:00", "night": 1}))
    rows = [
        {"received_at": "2026-12-02T04:00:00+00:00", "record": {**_record(4, 1)}},  # before night 1
        {"received_at": "2026-12-02T09:00:00+00:00", "record": {**_record(4, 2)}},  # after it started
    ]
    games.write_text("".join(json.dumps(r) + "\n" for r in rows))
    old_id, new_id = rows[0]["record"]["id"], rows[1]["record"]["id"]
    # No saved ids yet: what the newest night had when it started.
    assert nightly.previous_ids(root, games, ["a-visitor"]) == {old_id}
    # Once a night has saved what its pull saw, that's the answer, whatever is pulled later.
    (root / nightly.PULLED).write_text(json.dumps([old_id, new_id]))
    assert nightly.previous_ids(root, games, ["a-visitor"]) == {old_id, new_id}
    assert nightly.previous_ids(tmp_path / "none", games, ["a-visitor"]) == set()  # no night yet


def test_visitor_results_counts_fine_tuned_versions_only(tmp_path):
    nightly = _nightly()
    win = {**_record(4, 1), "model": "models/n/ft-2026-12-20.onnx", "score": {"human": 3, "agent": 13}}
    loss = {**_record(4, 2), "model": "models/n/ft-2026-12-20.onnx", "score": {"human": 10, "agent": 6}}
    bot = {**win, "site": "api/boss"}  # a play API game is tallied apart from people's
    path = tmp_path / "g.jsonl"
    path.write_text("".join(json.dumps({"record": r}) + "\n" for r in (win, loss, _record(4, 3), bot)))
    rows = nightly.visitor_results(path)
    # [model, source, games, visitor won, agent won, drawn]; the original's game (no ft- model) isn't counted
    assert rows == [
        ["models/n/ft-2026-12-20.onnx", "api/boss", "1", "0", "1", "0"],
        ["models/n/ft-2026-12-20.onnx", "the site", "2", "1", "1", "0"],
    ]
