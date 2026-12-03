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
    """The rollback rule (spec §5.6): a visitor copy below ROLLBACK_SCORE against its initial
    snapshot for ROLLBACK_NIGHTS complete nights running. Only nights since the last restart count,
    so one rollback can't trigger the next."""
    nights = finetune.night_dirs(root / copy)
    restarts = [
        i for i, d in enumerate(nights) if json.loads((d / "meta.json").read_text()).get("restarted_from")
    ]
    window = nights[restarts[-1] :] if restarts else nights
    if len(window) < finetune.ROLLBACK_NIGHTS:
        return False
    scores = [
        json.loads((d / "eval.json").read_text())["vs_initial"]["score"]
        for d in window[-finetune.ROLLBACK_NIGHTS :]
    ]
    return all(s < finetune.ROLLBACK_SCORE for s in scores)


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
        api = game_ids(args.games_file, api_only=True)
        notes.append(
            f"visitor games: {len(after)} stored, {len(after - before)} new since the last night "
            f"(of those, {len(api)} and {len(api & (after - before))} from the play API)"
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
        for copy in args.copies:
            cmd = [
                sys.executable, "-m", "othello_rl.finetune", "--copy", copy, "--hours", str(args.hours),
                "--root", str(root), "--device", args.device, "--games-file", str(args.games_file),
                "--warmup", str(args.warmup), "--openings", str(args.openings),
            ]  # fmt: skip
            if args.no_lievaart:
                cmd.append("--no-lievaart")
            if copy.endswith("-visitor") and rollback_due(root, copy):
                agent = copy.split("-")[0]
                info = finetune.copy_info(root, copy)
                initial = rundir.list_checkpoints(info.source)[-1][1]
                restart = finetune.published_checkpoint(root, agent, initial)
                cmd += ["--restart-from", str(restart)]
                notes.append(f"{copy}: rollback rule met; restarting from {restart}")
            log = logs / f"{stamp}-{copy}.log"
            env = {**os.environ, "PYTHONPATH": str(ROOT_DIR / "src")}
            with log.open("w") as out:  # the child keeps its own handle
                procs[copy] = (
                    subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT_DIR, env=env),
                    log,
                )
            print(f"started {copy} (log: {log})", flush=True)
        codes = {copy: p.wait() for copy, (p, _) in procs.items()}
        write_report(
            root, stamp, notes, codes, {c: log for c, (_, log) in procs.items()}, args, after - before
        )
        return 0 if all(c == 0 for c in codes.values()) else 2
    finally:
        (root / "nightly.lock").unlink(missing_ok=True)


# --- the report ---------------------------------------------------------------------------------


def _score(m: dict[str, Any] | None) -> str:
    if not m:
        return "–"
    lo, hi = m["ci"]
    return f"{m['score']:.3f} [{lo:.2f}, {hi:.2f}] ({m['games']} games)"


def _hms(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h {m % 60:02d}m"


def copy_section(root: Path, copy: str, code: int | None, log: Path | None) -> list[str]:
    agent, arm = copy.split("-")
    title = f"## {copy}: {LABELS.get(agent, agent)}, {'with visitor games' if arm == 'visitor' else 'self-play only (control)'}"
    nights = finetune.night_dirs(root / copy)
    if code not in (0, None) or not nights:
        lines = [title, f"FAILED (exit {code}); its last complete state is kept. Last lines of {log}:", "```"]
        if log and log.exists():
            lines += log.read_text().splitlines()[-15:]
        return [*lines, "```"]
    d = nights[-1]
    meta = json.loads((d / "meta.json").read_text())
    ev = json.loads((d / "eval.json").read_text())
    t = meta["training"]
    lines = [
        title,
        f"- night {meta['night']}: trained {_hms(t['seconds'])}, {t['games']:,} games "
        f"({meta['total_games']:,} in all), {t['grad_steps']:,} gradient steps"
        + ("" if t["warm"] else " (still warming up the buffer: no gradient steps yet)"),
    ]
    if arm == "visitor":
        lines.append(
            f"- visitor data: {meta['visitor_transitions']:,} transitions from {meta['visitor_games']['train']} games "
            f"({meta['visitor_games']['holdout']} held out); mean share p = {t['visitor_share_mean']:.2%}, "
            f"{t['visitor_rows']:,} visitor rows drawn"
        )
    lines += [
        f"- vs the initial {LABELS.get(agent, agent)}: {_score(ev['vs_initial'])}",
        f"- vs positional: {_score(ev['vs_positional'])}",
    ]
    if lv := ev.get("lievaart"):
        lines.append(
            f"- vs Lievaart level {lv['level']} (measured, never used for a decision): {_score(lv['bank'])}; "
            f"from the start {lv['start']['wins']}W {lv['start']['draws']}D {lv['start']['losses']}L"
        )
    if ho := ev.get("holdout"):
        resid = "–" if ho["residual"] is None else f"{ho['residual']:.4f}"
        rate = (
            "–"
            if ho["repeat_rate"] is None
            else f"{ho['repeat_rate']:.1%} of {ho['lost_games_positions']} moves"
        )
        lines.append(f"- held-out visitor games ({ho['games']}): TD residual {resid}; repeat rate {rate}")
    if g := ev.get("gate"):
        verdict = "PASSED" if g["passed"] else "not passed"
        lines.append(
            f"- gate: {verdict}: head to head vs the published version {g['h2h']:.3f} (bar {g['h2h_bar']}); "
            f"positional {g['positional']:.3f} vs {g['positional_published']:.3f} (floor {g['positional_floor']:.3f})"
        )
        if g["passed"]:
            lines.append(f"  a publish candidate: {d / 'ckpt.pt'}")
    for n in meta.get("notes", []):
        lines.append(f"- note: {n}")
    return lines


def visitor_results(path: Path) -> list[str]:
    """Visitors' finished games against fine-tuned versions (records whose model is an ft- file)."""
    if not path.exists():
        return []
    tally: dict[str, Counter] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)["record"]
        if "/ft-" not in r["model"] or r["end"] != "finished":
            continue
        s = r["score"]
        result = "agent" if s["agent"] > s["human"] else "visitor" if s["human"] > s["agent"] else "draw"
        source = r["site"] if r["site"].startswith("api/") else "the site"
        tally.setdefault(f"{r['model']} ({source})", Counter())[result] += 1
    return [
        f"- {m}: the agent won {c['agent']}, the visitor won {c['visitor']}, {c['draw']} drawn"
        for m, c in sorted(tally.items())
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


def play_api_summary(path: Path, new_ids: set[str]) -> list[str]:
    """The play API's finished games new since the last pull, summarised per key and day (UTC, when
    each game finished): random openings won, lost and drawn, and the two games from the start."""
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
        groups.setdefault((r["site"][len("api/") :], str(row.get("received_at", ""))[:10]), []).append(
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
    lines = []
    for (name, day), games in sorted(groups.items()):
        for a in play.summarize(games, LABELS).values():
            lines.append(
                f"- {day}, {name}: {play.summary_text(a, who=name)} Model: {', '.join(a['models'])}."
            )
    return lines


def write_report(
    root: Path,
    stamp: str,
    notes: list[str],
    codes: dict[str, int],
    logs: dict[str, Path],
    args: argparse.Namespace,
    new_ids: set[str] | None = None,
) -> Path:
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    path = reports / f"{stamp}.md"
    k = 2
    while path.exists():
        path = reports / f"{stamp}-{k}.md"
        k += 1
    lines = [f"# Night of {stamp}", "", f"{args.hours} h of training per copy on {args.device}.", ""]
    lines += [f"- {n}" for n in notes] + [""]
    for copy in args.copies:
        if copy in codes:
            lines += [*copy_section(root, copy, codes[copy], logs.get(copy)), ""]
    if results := visitor_results(args.games_file):
        lines += ["## Visitors against the fine-tuned versions", *results, ""]
    if api := play_api_summary(args.games_file, new_ids or set()):
        lines += ["## Play API (games since the last night)", *api, ""]
    path.write_text("\n".join(lines))
    (reports / "latest.txt").write_text(path.name)
    print("\n".join(lines))
    return path


def report(args: argparse.Namespace) -> int:
    reports = args.root / "reports"
    latest = reports / "latest.txt"
    if not latest.exists():
        print("No nights yet: start one with `make nightly`.")
        return 1
    path = reports / latest.read_text().strip()
    print(path.read_text())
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
