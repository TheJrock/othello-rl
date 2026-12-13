"""The nightly fine-tuning run and its morning report (spec §5.6). Use the make targets:

    make nightly     start a night in a detached tmux session (5 h of training, then the evals)
    make morning     print the latest report

    python scripts/nightly.py run --hours 5 --device mps --server oracle
    python scripts/nightly.py report
    python scripts/nightly.py pull --server oracle      (what `make visitor-games` runs)

A night: checks (AC power, free disk, no other night running), pulls the visitors' games from the
server (or uses the last pull if it can't be reached), checks the collector, applies the rollback
rule, trains the four copies in parallel (othello_rl.finetune), and writes the report. A copy that
fails stops alone; the others carry on, and the report says so.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from othello_rl import finetune, rundir
from othello_rl.visitor import GAMES_FILE

MIN_FREE_GB = 20
HEALTH_URL = "https://othello-api.johnnygoodlad.dev/health"
QUERY = (
    "SELECT jsonb_build_object('received_at', received_at, 'record', record) FROM games ORDER BY received_at"
)
LABELS = {"a": "August", "n": "Nash"}


# --- checks -------------------------------------------------------------------------------------


def on_ac_power(pmset_output: str) -> bool:
    """From `pmset -g batt`: its first line says "Now drawing from 'AC Power'" or "'Battery Power'"."""
    return "AC Power" in pmset_output.splitlines()[0] if pmset_output.strip() else False


def preflight(root: Path, allow_battery: bool = False) -> list[str]:
    """Reasons not to start; empty when it's safe to."""
    problems = []
    if platform.system() == "Darwin" and not allow_battery:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
        if not on_ac_power(out):
            problems.append("the laptop isn't on AC power; plug it in")
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < MIN_FREE_GB:
        problems.append(f"only {free_gb:.0f} GB free; a night needs {MIN_FREE_GB} GB")
    return problems


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def take_lock(root: Path) -> tuple[bool, str]:
    """(taken, note). Refuses while another night's process is alive; clears a stale lock."""
    lock = root / "nightly.lock"
    note = ""
    if lock.exists():
        pid = int(lock.read_text().strip() or 0)
        if pid and pid_alive(pid):
            return False, f"a night is already running (pid {pid})"
        note = f"cleared a stale lock from pid {pid}"
    lock.write_text(str(os.getpid()))
    return True, note


# --- visitor games ------------------------------------------------------------------------------


PULLED = "pulled_ids.json"  # in the fine-tuning root: the game ids the last night's pull saw


def previous_ids(root: Path, games_file: Path, copies: list[str]) -> set[str]:
    """The games the previous night already had, so the report's "new" means new since that night,
    however often the games are pulled in between (make game-stats, make visitor-games). It's the ids
    the last night's pull saw, saved in root; before that file existed, the games received before the
    newest night started."""
    path = root / PULLED
    if path.exists():
        return set(json.loads(path.read_text()))
    starts = [datetime.fromisoformat(m["started"]) for c in copies if (m := last_meta(root, c))]
    if not starts or not games_file.exists():
        return set()
    started = max(starts)
    rows = (json.loads(line) for line in games_file.read_text().splitlines() if line.strip())
    return {r["record"]["id"] for r in rows if datetime.fromisoformat(r["received_at"]) < started}


def game_ids(path: Path, api_only: bool = False) -> set[str]:
    """The stored games' ids; with api_only, just the play API's (site "api/<name>", collector/play.py)."""
    if not path.exists():
        return set()
    records = (json.loads(line)["record"] for line in path.read_text().splitlines() if line.strip())
    return {r["id"] for r in records if not api_only or r["site"].startswith("api/")}


def pull(server: str, path: Path = GAMES_FILE) -> tuple[bool, str]:
    """Copy every stored game from the server's database to `path` (replaced atomically). On any
    failure the old file stays, and the message says why."""
    remote = f'docker exec postgres psql -U postgres -d othello -Atc "{QUERY}"'
    try:
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", server, remote],
            capture_output=True, text=True, timeout=300, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"couldn't reach {server}: {e}"
    if out.returncode != 0:
        return False, f"pull from {server} failed: {out.stderr.strip()[-300:]}"
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    try:
        for line in lines:
            json.loads(line)["record"]["id"]
    except (ValueError, KeyError, TypeError) as e:
        return False, f"pull from {server} returned something unexpected: {e}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(line + "\n" for line in lines))
    tmp.replace(path)
    return True, f"{len(lines)} games"


def collector_health(url: str = HEALTH_URL) -> str:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.read().decode().strip() or f"HTTP {r.status}"
    except OSError as e:
        return f"unreachable ({e})"


# --- the night ----------------------------------------------------------------------------------


def last_meta(root: Path, copy: str) -> dict[str, Any] | None:
    nights = finetune.night_dirs(root / copy)
    return json.loads((nights[-1] / "meta.json").read_text()) if nights else None


def rollback_due(root: Path, copy: str) -> bool:
    """The rollback rule (spec §5.6): a visitor copy below ROLLBACK_SCORE against the published
    version (the gate's head to head: its mean over the three sets since Dec 12, the gate's set alone
    before; the initial snapshot until something is published) for ROLLBACK_NIGHTS complete nights
    running. Each night is scored against what was live that night. Only nights since the last restart
    count, so one rollback can't trigger the next."""
    nights = finetune.night_dirs(root / copy)
    restarts = [
        i for i, d in enumerate(nights) if json.loads((d / "meta.json").read_text()).get("restarted_from")
    ]
    window = nights[restarts[-1] :] if restarts else nights
    if len(window) < finetune.ROLLBACK_NIGHTS:
        return False
    evals = [json.loads((d / "eval.json").read_text()) for d in window[-finetune.ROLLBACK_NIGHTS :]]
    scores = [ev.get("vs_published_mean", ev["vs_published"])["score"] for ev in evals]
    return all(s < finetune.ROLLBACK_SCORE for s in scores)


def restarts(root: Path, copies: list[str]) -> dict[str, Path]:
    """Tonight's rollbacks: each copy that restarts, and from which checkpoint. A visitor copy that
    meets the rule restarts from the published version (the original until a publish). Its control
    restarts with it, from the control checkpoint saved with that version (the original until a
    publish), so the pair start level again and differ only in visitor data from there. A control
    runs in step with its visitor copy, so it follows only when both run tonight."""
    out: dict[str, Path] = {}
    for copy in copies:
        if not (copy.endswith("-visitor") and rollback_due(root, copy)):
            continue
        agent = copy.split("-")[0]
        initial = rundir.list_checkpoints(finetune.copy_info(root, copy).source)[-1][1]
        out[copy] = finetune.published_checkpoint(root, agent, initial)
        if f"{agent}-control" in copies:
            out[f"{agent}-control"] = finetune.published_control_checkpoint(root, agent, initial)
    return out


def code_changed(start: dict[str, Any], end: dict[str, Any]) -> str | None:
    """A note for the report when the code changed while the copies trained. Each night's meta.json
    records the code as it was when the night started, so the report says what came after."""
    began = str(start["commit"])[:7]
    if end["commit"] != start["commit"]:
        return (
            f"code: a commit was made during the night (now {str(end['commit'])[:7]}); "
            f"the copies started on {began}, which their meta.json records"
        )
    if end["dirty"] and not start["dirty"]:
        return f"code: uncommitted changes were made during the night; the copies started on {began}, clean"
    return None


def run(args: argparse.Namespace) -> int:
    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    notes: list[str] = []
    taken, note = take_lock(root)
    if not taken:
        print(f"Not starting: {note}.")
        return 1
    if note:
        notes.append(note)
    try:
        problems = preflight(root, args.allow_battery)
        if problems:
            write_report(root, stamp, [f"Not started: {p}." for p in problems], {}, {}, args)
            return 1

        before = previous_ids(root, args.games_file, args.copies)
        if args.skip_pull:
            notes.append("visitor games: pull skipped (--skip-pull); using the last pulled file")
        else:
            ok, msg = pull(args.server, args.games_file)
            notes.append(
                f"visitor games: pulled {msg}" if ok else f"visitor games: {msg}; using the last pulled file"
            )
        after = game_ids(args.games_file)
        (root / PULLED).write_text(json.dumps(sorted(after)) + "\n")
        api, new = game_ids(args.games_file, api_only=True), after - before
        notes.append(
            f"visitor games: {len(after)} stored, {len(new)} new since the last night "
            f"(play API games among them: {len(api)} stored, {len(api & new)} new)"
        )
        notes.append(f"collector health: {collector_health()}")

        git = rundir.git_info()
        previous = [m for c in args.copies if (m := last_meta(root, c))]
        if git["dirty"]:
            notes.append(
                "code: the working tree has uncommitted changes (recorded in each night's meta.json)"
            )
        if previous and any(m.get("commit") != git["commit"] for m in previous):
            notes.append(f"code: changed since the last night (now {str(git['commit'])[:7]})")

        logs = root / "logs"
        logs.mkdir(exist_ok=True)
        procs: dict[str, tuple[subprocess.Popen, Path]] = {}
        restarting = restarts(root, args.copies)
        for copy in args.copies:
            cmd = [
                sys.executable, "-m", "othello_rl.finetune", "--copy", copy, "--hours", str(args.hours),
                "--root", str(root), "--device", args.device, "--games-file", str(args.games_file),
                "--warmup", str(args.warmup), "--openings", str(args.openings),
            ]  # fmt: skip
            if args.no_lievaart:
                cmd.append("--no-lievaart")
            if (restart := restarting.get(copy)) is not None:
                cmd += ["--restart-from", str(restart)]
                why = (
                    "rollback rule met" if copy.endswith("-visitor") else "rolling back with its visitor copy"
                )
                notes.append(f"{copy}: {why}; restarting from {restart}")
            log = logs / f"{stamp}-{copy}.log"
            env = {**os.environ, "PYTHONPATH": str(ROOT_DIR / "src")}
            with log.open("w") as out:  # the child keeps its own handle
                procs[copy] = (
                    subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT_DIR, env=env),
                    log,
                )
            print(f"started {copy} (log: {log})", flush=True)
        codes = {copy: p.wait() for copy, (p, _) in procs.items()}
        if note := code_changed(git, rundir.git_info()):
            notes.append(note)
        write_report(root, stamp, notes, codes, {c: log for c, (_, log) in procs.items()}, args, new)
        return 0 if all(c == 0 for c in codes.values()) else 2
    finally:
        (root / "nightly.lock").unlink(missing_ok=True)


# --- the report ---------------------------------------------------------------------------------


def _ci(m: dict[str, Any] | None) -> str:
    """A score with its 95% interval, e.g. "0.444 [0.40, 0.49]"."""
    if not m:
        return "–"
    lo, hi = m["ci"]
    return f"{m['score']:.3f} [{lo:.2f}, {hi:.2f}]"


def _hms(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h {m % 60:02d}m"


def copy_label(copy: str) -> str:
    """ "August + visitors" for a-visitor, "Nash control" for n-control."""
    agent, arm = copy.split("-")
    return f"{LABELS.get(agent, agent)} {'+ visitors' if arm == 'visitor' else 'control'}"


def opponent_label(published: str | None) -> str:
    """Who a gate played: "night 8" for a published night's checkpoint (…/nights/0008/ckpt.pt), "the
    original" for anything else (the copy's source checkpoint, the gate's opponent until a publish)."""
    if not published:
        return "–"
    p = Path(published)
    return f"night {int(p.parent.name)}" if p.parent.parent.name == "nights" else "the original"


def table(title: str, header: list[str], rows: list[list[str]], note: str = "") -> list[str]:
    """Fixed-width columns, sized to fit (like make game-stats): the first left-aligned, the rest right."""
    if not rows:
        return []
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        first, *rest = (str(c) for c in cells)
        return "  " + f"{first:<{widths[0]}}" + "".join(f"   {c:>{w}}" for c, w in zip(rest, widths[1:]))

    return [title, line(header), *map(line, rows), *([f"  ({note})"] if note else []), ""]


def night_data(
    root: Path, copy: str, night: str | None
) -> tuple[Path, dict[str, Any], dict[str, Any]] | None:
    """The copy's night (by name, or its latest): its folder, meta.json and eval.json."""
    nights = finetune.night_dirs(root / copy)
    d = next((x for x in nights if x.name == night), None) if night else (nights[-1] if nights else None)
    if d is None:
        return None
    return d, json.loads((d / "meta.json").read_text()), json.loads((d / "eval.json").read_text())


def visitor_results(path: Path) -> list[list[str]]:
    """Visitors' finished games against fine-tuned versions (models in ft- files), so far: one row per
    model and source (the site, or a play API key), from the visitor's side."""
    if not path.exists():
        return []
    tally: dict[tuple[str, str], Counter] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)["record"]
        if "/ft-" not in r["model"] or r["end"] != "finished":
            continue
        s = r["score"]
        result = "agent" if s["agent"] > s["human"] else "visitor" if s["human"] > s["agent"] else "draw"
        source = r["site"] if r["site"].startswith("api/") else "the site"
        tally.setdefault((r["model"], source), Counter())[result] += 1
    return [
        [model, source, str(sum(c.values())), str(c["visitor"]), str(c["agent"]), str(c["draw"])]
        for (model, source), c in sorted(tally.items())
    ]


def _play():
    """collector/play.py, for its summaries (it isn't part of the training package). Registered in
    sys.modules before it runs: its dataclasses look their module up there."""
    if "collector_play" in sys.modules:
        return sys.modules["collector_play"]
    spec = importlib.util.spec_from_file_location("collector_play", ROOT_DIR / "collector" / "play.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["collector_play"] = module
    spec.loader.exec_module(module)
    return module


def play_api_summary(path: Path, new_ids: set[str]) -> list[list[str]]:
    """The play API's finished games new since the last night, per day (UTC, when each finished), key
    and agent: random openings played, won, lost and drawn by the program, and its two games from the
    start (its discs first)."""
    if not path.exists() or not new_ids:
        return []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        r = row["record"]
        if r["id"] not in new_ids or not r["site"].startswith("api/") or r["end"] != "finished":
            continue
        groups.setdefault((str(row.get("received_at", ""))[:10], r["site"][len("api/") :]), []).append(
            {
                "agent": r["agent"],
                "opening": r.get("opening", 0),
                "bot_black": r["human"] == "black",
                "you": r["score"]["human"],
                "agent_score": r["score"]["agent"],
                "model": r["model"],
            }
        )
    if not groups:
        return []
    play = _play()

    def start(g: dict[str, Any] | None) -> str:
        return f"{g['result']} {g['score']}" if g else "–"

    rows = []
    for (day, name), games in sorted(groups.items()):
        for a in play.summarize(games, LABELS).values():
            o, s = a["openings"], a["from_the_start"]
            rows.append([day, name, a["name"], str(o["played"]), str(o["won"]), str(o["lost"]), str(o["drawn"]),
                         start(s["as_black"]), start(s["as_white"]), ", ".join(a["models"])])  # fmt: skip
    return rows


def render(root: Path, doc: dict[str, Any]) -> str:
    """The morning report, from what the night saved (write_report) and its copies' meta and eval files."""
    lines = [f"Night of {doc['stamp']}: {doc['hours']} h of training per copy on {doc['device']}", ""]
    lines += [f"  {n}" for n in doc["notes"]] + [""]
    done: dict[str, tuple[Path, dict[str, Any], dict[str, Any]]] = {}
    failed = []
    for copy in doc["copies"]:
        if copy not in doc["codes"]:
            continue
        data = night_data(root, copy, doc.get("nights", {}).get(copy))
        if doc["codes"][copy] == 0 and data:
            done[copy] = data
        else:
            failed.append(copy)

    train_rows, eval_rows, gate_rows, holdout_rows, candidates, copy_notes = [], [], [], [], [], []
    start_rows = []
    for copy, (d, meta, ev) in done.items():
        t, label = meta["training"], copy_label(copy)
        visitor = copy.endswith("-visitor")
        train_rows.append([
            label, str(meta["night"]), _hms(t["seconds"]) + ("" if t["warm"] else " *"), f"{t['games']:,}",
            f"{meta['total_games']:,}", f"{t['grad_steps']:,}",
            f"{meta['visitor_transitions']:,}" if visitor else "–",
            f"{meta['visitor_games']['train']} (+{meta['visitor_games']['holdout']})" if visitor else "–",
            f"{t['visitor_share_mean']:.2%}" if visitor else "–",
        ])  # fmt: skip
        lv = ev.get("lievaart")
        # Against the original: the mean over the three opening sets, or the gate's set alone before Dec 12.
        eval_rows.append([
            label, _ci(ev.get("vs_initial_mean") or ev.get("vs_initial")), _ci(ev.get("vs_positional")),
            _ci(lv["bank"]) if lv else "–",
            f"{lv['start']['wins']}-{lv['start']['draws']}-{lv['start']['losses']}" if lv else "–",
        ])  # fmt: skip
        if sp := ev.get("start_vs_published"):
            start_rows.append(
                [label, *(f"{sp[c]['result']} {sp[c]['score']}" for c in ("as_black", "as_white"))]
            )
        if g := ev.get("gate"):
            if "vs_original" in g:  # the three-set gate (Dec 12 on)
                sets = [f"{ev['vs_published_sets'][s]['score']:.3f}" for s in finetune.GATE_SETS]
                mean, original, result = f"{g['h2h']:.3f}", f"{g['vs_original']:.3f}", ""
            else:  # gated before Dec 12 by two checks: the gate's set, then the second
                second = "–" if g.get("confirm") is None else f"{g['confirm']:.3f}"
                sets, mean, original, result = [f"{g['h2h']:.3f}", second, "–"], "–", "–", " (2 checks)"
            gate_rows.append([
                label, opponent_label(ev.get("published")), *sets, mean, original, f"{g['h2h_bar']}",
                f"{g['positional']:.3f}", f"{g['positional_published']:.3f}", f"{g['positional_floor']:.3f}",
                ("PASSED" if g["passed"] else "not passed") + result,
            ])  # fmt: skip
            if g["passed"] and "vs_original" in g:  # make publish takes only the three-set gate's passes
                candidates.append(f"  {label}: {d / 'ckpt.pt'}")
        if ho := ev.get("holdout"):
            rate = (
                "–"
                if ho["repeat_rate"] is None
                else f"{ho['repeat_rate']:.1%} of {ho['lost_games_positions']}"
            )
            resid = "–" if ho["residual"] is None else f"{ho['residual']:.4f}"
            holdout_rows.append([label, str(ho["games"]), resid, rate])
        copy_notes += [f"  {label}: {n}" for n in meta.get("notes", [])]

    games = next((ev["vs_initial"]["games"] for _, _, ev in done.values() if ev.get("vs_initial")), "?")
    mean_games = next(
        (ev["vs_initial_mean"]["games"] for _, _, ev in done.values() if ev.get("vs_initial_mean")), None
    )
    lv_level = next((ev["lievaart"]["level"] for _, _, ev in done.values() if ev.get("lievaart")), 3)
    lines += table(
        "Training",
        [
            "",
            "night",
            "trained",
            "games",
            "in all",
            "grad steps",
            "visitor transitions",
            "visitor games",
            "share p",
        ],
        train_rows,
        "visitor games: for training (+ held out); share p: the visitor share of each batch, on average"
        + (
            "; * still filling the buffer: no gradient steps yet"
            if any("*" in r[2] for r in train_rows)
            else ""
        ),
    )
    lines += table(
        "Evaluation",
        [
            "",
            "vs the original",
            "vs positional",
            f"vs Lievaart L{lv_level}",
            "Lievaart from the start (W-D-L)",
        ],
        eval_rows,
        (
            f"score [95% interval]; vs the original over the gate's three opening sets, {mean_games:,} games,"
            f" vs positional on the gate's set, {games} games"
            if mean_games
            else f"score [95% interval], {games} games each"
        )
        + "; Lievaart 200 games, measured and never used for a decision",
    )
    lines += table(
        "From the start against the published version (the original until a publish)",
        ["", "as Black", "as White"],
        start_rows,
        "one greedy game per colour, so the agents' own openings; the copy's discs first; measured, never"
        " used for a decision",
    )
    lines += table(
        "Gate: goes live if its mean over three opening sets is at least the bar against the published version"
        " and against the original, and it isn't clearly worse against positional",
        [
            "",
            "against",
            "gate set",
            "second set",
            "third set",
            "mean",
            "vs the original",
            "bar",
            "vs positional",
            "published's",
            "floor",
            "result",
        ],
        gate_rows,
        "the gate's 200 openings, then two sets of 200 that no game from them reaches (8 plies in), 400 games"
        " each; mean over all 1,200; vs the original: its mean too"
        + (
            "; 2 checks: gated before Dec 12, by the gate's set then the second against the published version"
            " alone"
            if any(r[-1].endswith("(2 checks)") for r in gate_rows)
            else ""
        ),
    )
    if candidates:
        lines += ["Publish candidates (make publish puts them on the site):", *candidates, ""]
    lines += table(
        "Held-out visitor games",
        ["", "games", "TD residual", "repeat rate"],
        holdout_rows,
        "repeat rate: how often the copy still plays its moves from held-out games it lost",
    )
    for copy in failed:
        log = doc.get("logs", {}).get(copy)
        lines += [f"FAILED: {copy_label(copy)} (exit {doc['codes'][copy]}); its last complete state is kept."]
        if log and Path(log).exists():
            lines += [
                f"  last lines of {log}:",
                *(f"    {x}" for x in Path(log).read_text().splitlines()[-15:]),
            ]
        lines.append("")
    if copy_notes:
        lines += ["Notes", *copy_notes, ""]
    games_file = Path(doc.get("games_file", GAMES_FILE))
    lines += table(
        "Visitors against the fine-tuned versions (so far)",
        ["model", "source", "games", "visitor won", "agent won", "drawn"],
        visitor_results(games_file),
    )
    lines += table(
        "Play API (games since the last night)",
        [
            "day",
            "key",
            "agent",
            "openings",
            "won",
            "lost",
            "drawn",
            "from start as Black",
            "as White",
            "model",
        ],
        play_api_summary(games_file, set(doc.get("new_ids", []))),
        "the program's results; scores are its discs first",
    )
    return "\n".join(lines).rstrip() + "\n"


def write_report(
    root: Path,
    stamp: str,
    notes: list[str],
    codes: dict[str, int],
    logs: dict[str, Path],
    args: argparse.Namespace,
    new_ids: set[str] | None = None,
) -> Path:
    """Save the night's report data (reports/<name>.json, which `make morning` renders) and the report
    as text (reports/<name>.md), and print it."""
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    path = reports / f"{stamp}.md"
    k = 2
    while path.exists():
        path = reports / f"{stamp}-{k}.md"
        k += 1
    nights = {}
    for copy, code in codes.items():
        if code == 0 and (data := night_data(root, copy, None)):
            nights[copy] = data[0].name
    doc = {
        "stamp": stamp,
        "hours": args.hours,
        "device": args.device,
        "notes": notes,
        "copies": list(args.copies),
        "codes": codes,
        "nights": nights,
        "logs": {c: str(p) for c, p in logs.items()},
        "games_file": str(args.games_file),
        "new_ids": sorted(new_ids or ()),
    }
    path.with_suffix(".json").write_text(json.dumps(doc, indent=1) + "\n")
    text = render(root, doc)
    path.write_text(text)
    (reports / "latest.txt").write_text(path.name)
    print(text)
    return path


def doc_from_markdown(path: Path) -> dict[str, Any]:
    """The report data, recovered from a report written before reports saved their data (night 1): its
    stamp, hours, device and notes, and which copies failed. Each copy's numbers come from its night."""
    text = path.read_text().splitlines()
    stamp = text[0].removeprefix("# Night of ").strip()
    m = re.match(r"([\d.]+) h of training per copy on (\S+?)\.?$", text[2]) if len(text) > 2 else None
    hours, device = (m.group(1), m.group(2)) if m else ("?", "?")
    notes, copies, codes, current = [], [], {}, None
    for line in text[3:]:
        if line.startswith("## "):
            name = line[3:].split(":")[0]
            current = name if name in finetune.COPIES else None
            if current:
                copies.append(current)
                codes[current] = 0
        elif current is None and line.startswith("- ") and not copies:
            notes.append(line[2:])
        elif current and (f := re.search(r"FAILED \(exit (-?\d+)\)", line)):
            codes[current] = int(f.group(1))
    return {
        "stamp": stamp,
        "hours": hours,
        "device": device,
        "notes": notes,
        "copies": copies,
        "codes": codes,
    }


def report(args: argparse.Namespace) -> int:
    reports = args.root / "reports"
    latest = reports / "latest.txt"
    if not latest.exists():
        print("No nights yet: start one with `make nightly`.")
        return 1
    path = reports / latest.read_text().strip()
    data = path.with_suffix(".json")
    doc = json.loads(data.read_text()) if data.exists() else doc_from_markdown(path)
    print(render(args.root, doc), end="")
    lock = args.root / "nightly.lock"
    if lock.exists() and pid_alive(int(lock.read_text().strip() or 0)):
        print("\n(A night is running right now: `tmux attach -t nightly` to watch it.)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="one night: checks, pull, four copies, report")
    r.add_argument("--hours", type=float, default=5.0)
    r.add_argument("--device", default="mps" if platform.system() == "Darwin" else "cpu")
    r.add_argument("--server", default="oracle")
    r.add_argument("--root", type=Path, default=finetune.ROOT)
    r.add_argument("--games-file", type=Path, default=GAMES_FILE)
    r.add_argument("--copies", nargs="+", default=list(finetune.COPIES), choices=finetune.COPIES)
    r.add_argument("--warmup", type=int, default=finetune.WARMUP_TRANSITIONS)
    r.add_argument("--openings", type=int, default=finetune.GATE_OPENINGS)
    r.add_argument("--no-lievaart", action="store_true")
    r.add_argument("--skip-pull", action="store_true", help="use the last pulled games (for testing)")
    r.add_argument(
        "--allow-battery", action="store_true", help="skip the AC power check (short test runs only)"
    )
    p = sub.add_parser("report", help="print the latest morning report")
    p.add_argument("--root", type=Path, default=finetune.ROOT)
    q = sub.add_parser("pull", help="copy the stored visitor games from the server")
    q.add_argument("--server", required=True)
    q.add_argument("--games-file", type=Path, default=GAMES_FILE)
    args = parser.parse_args(argv)
    os.chdir(ROOT_DIR)
    if args.command == "run":
        return run(args)
    if args.command == "report":
        return report(args)
    ok, msg = pull(args.server, args.games_file)
    print(f"{msg} -> {args.games_file}" if ok else msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
