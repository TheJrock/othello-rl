"""Visitors' games on the demo, by setting: how many were abandoned, won, lost and drawn, and how
the finished ones ended (the board full, a wipeout, or blocked with squares still empty).

    make game-stats                       # pulls the latest games from the server first (read-only)
    python scripts/game_stats.py          # the last pulled copy, data/cache/visitor_games.jsonl

Wins, losses and draws are the visitor's, out of finished games; an abandoned game is one the visitor
left (a new game, or the page closed). The settings a game records are the agent, its version (the
Original's training stage, or Learning), the visitor's colour, whether the move hints ("Show the
moves … would pick") were on for any of the visitor's moves, and, since Dec 3, whether "Show legal
moves" was off for any of their moves and whether they took any move back (undo). Games from before
Dec 3 have neither, and count as "not recorded". Play API games (site "api/<name>") are counted
apart, per key.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GAMES_FILE = ROOT / "data" / "cache" / "visitor_games.jsonl"
MANIFEST = ROOT / "web" / "public" / "data" / "manifest.json"
STAGES = {
    "untrained": "Untrained",
    "early": "Early",
    "mid": "Midway",
    "final": "Final",
    "learning": "Learning",
}
ORDER = list(STAGES)


def load(path: Path) -> list[tuple[str, dict[str, Any]]]:
    if not path.exists():
        return []
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [(r.get("received_at", ""), r["record"]) for r in rows]


def outcome(rec: dict[str, Any]) -> str:
    """From the visitor's side: abandoned, won, lost or drawn."""
    if rec["end"] != "finished":
        return "abandoned"
    you, agent = rec["score"]["human"], rec["score"]["agent"]
    return "won" if you > agent else "lost" if you < agent else "drawn"


ENDINGS = ("board full", "blocked", "visitor wiped out the agent", "agent wiped out the visitor")


def ending(rec: dict[str, Any]) -> str | None:
    """How a finished game ended: the board full; one side wiped out (no discs left); or blocked, with
    squares still empty but neither side able to move. None for an abandoned game."""
    if rec["end"] != "finished":
        return None
    you, agent = rec["score"]["human"], rec["score"]["agent"]
    if agent == 0:
        return "visitor wiped out the agent"
    if you == 0:
        return "agent wiped out the visitor"
    return "board full" if you + agent == rec.get("n", 8) ** 2 else "blocked"


def endings_table(
    title: str,
    records: Iterable[dict[str, Any]],
    key: Callable[[dict[str, Any]], str],
    order: list[str] | None = None,
) -> list[str]:
    """Finished games per setting, by how they ended, with each kind's median length in moves."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if ending(rec):
            groups.setdefault(key(rec), []).append(rec)
    head = "".join(f"{e:>{max(len(e), 12) + 2}}" for e in ENDINGS)
    lines = [title, f"  {'':<22} {'finished':>8}{head}"]
    for name in sorted(
        groups, key=lambda k: (order.index(k) if order and k in order else len(order or []), k)
    ):
        recs = groups[name]
        cells = []
        for e in ENDINGS:
            lengths = sorted(len(r["moves"]) for r in recs if ending(r) == e)
            cell = f"{len(lengths)} (~{lengths[len(lengths) // 2]} mv)" if lengths else "0"
            cells.append(f"{cell:>{max(len(e), 12) + 2}}")
        lines.append(f"  {name:<22} {len(recs):>8}" + "".join(cells))
    return [*lines, "  (~N mv: the median length of those games, in moves including passes)", ""]


def agent_names(manifest: Path = MANIFEST) -> dict[str, str]:
    try:
        return {a["id"]: a["label"] for a in json.loads(manifest.read_text())["agents"]}
    except (OSError, ValueError, KeyError):
        return {}


def _pct(c: Counter, k: str, of: int) -> str:
    return f"{c[k]} ({c[k] / of:.0%})" if of else f"{c[k]}"


def table(title: str, groups: dict[str, Counter]) -> list[str]:
    """One row per setting: games, abandoned (share of all), then won/lost/drawn (shares of finished)."""
    lines = [
        title,
        f"  {'':<22} {'games':>5} {'abandoned':>13} {'finished':>8}   {'won':>11} {'lost':>11} {'drawn':>6}",
    ]
    for name, c in groups.items():
        n = sum(c.values())
        done = n - c["abandoned"]

        lines.append(
            f"  {name:<22} {n:>5} {_pct(c, 'abandoned', n):>13} {done:>8}   {_pct(c, 'won', done):>11} "
            f"{_pct(c, 'lost', done):>11} {c['drawn']:>6}"
        )
    return [*lines, ""]


def group(
    records: Iterable[dict[str, Any]], key: Callable[[dict[str, Any]], str], order: list[str] | None = None
):
    groups: dict[str, Counter] = {}
    for rec in records:
        groups.setdefault(key(rec), Counter())[outcome(rec)] += 1
    names = sorted(groups, key=lambda k: (order.index(k) if order and k in order else len(order or []), k))
    return {k: groups[k] for k in names}


NOT_RECORDED = "not recorded"  # games from before Dec 3


def legal_moves(rec: dict[str, Any]) -> str:
    if "legal_hidden" not in rec:
        return NOT_RECORDED
    return "legal moves hidden" if rec["legal_hidden"] else "legal moves shown"


def take_backs(rec: dict[str, Any]) -> str:
    if "undos" not in rec:
        return NOT_RECORDED
    return "took moves back" if rec["undos"] else "no take-backs"


def report(rows: list[tuple[str, dict[str, Any]]], names: dict[str, str] | None = None) -> list[str]:
    names = names or {}
    site = [rec for _, rec in rows if not rec["site"].startswith("api/")]
    api = [rec for _, rec in rows if rec["site"].startswith("api/")]
    if not site and not api:
        return ["No games yet."]
    agent = lambda r: names.get(r["agent"], r["agent"])
    stage = lambda r: STAGES.get(r["snapshot"], r["snapshot"])
    out = [f"Visitors' games on the site: {len(site)} (and {len(api)} from the play API)", ""]
    if site:
        stage_order = [f"{a} {STAGES[s]}" for a in sorted(set(map(agent, site))) for s in ORDER]
        out += table("All", {"all games": Counter(map(outcome, site))})
        out += table("By agent", group(site, agent))
        out += table(
            "By version", group(site, lambda r: "Learning" if r["snapshot"] == "learning" else "Original")
        )
        out += table("By agent and stage", group(site, lambda r: f"{agent(r)} {stage(r)}", stage_order))
        out += endings_table(
            "How finished games ended, by agent and stage",
            site,
            lambda r: f"{agent(r)} {stage(r)}",
            stage_order,
        )
        out += table("By the visitor's colour", group(site, lambda r: f"visitor as {r['human']}"))
        out += table("By the move hints", group(site, lambda r: "hints on" if r["hints"] else "hints off"))
        out += table(
            'By "Show legal moves" (hidden: off for any of the visitor\'s moves; not recorded before Dec 3)',
            group(site, legal_moves, ["legal moves shown", "legal moves hidden", NOT_RECORDED]),
        )
        out += table(
            "By take-backs (undo; not recorded before Dec 3)",
            group(site, take_backs, ["no take-backs", "took moves back", NOT_RECORDED]),
        )
        trained = [r for r in site if r["snapshot"] in ("final", "learning")]
        out += table(
            "Against the trained agents (Final or Learning), by colour and hints",
            group(trained, lambda r: f"as {r['human']}, hints {'on' if r['hints'] else 'off'}"),
        )
        days = Counter()
        for received, rec in rows:
            if not rec["site"].startswith("api/") and received:
                days[datetime.fromisoformat(received).astimezone().date().isoformat()] += 1
        out += ["Games a day (local time): " + ", ".join(f"{d} {n}" for d, n in sorted(days.items())), ""]
        moves = sorted(len(r["moves"]) for r in site if r["end"] != "finished")
        if moves:
            out += [
                f"Abandoned games stopped after {moves[len(moves) // 2]} moves (median; a game that fills the board takes ~60, a wipeout can take 10)",
                "",
            ]
    if api:
        out += table("Play API, by key and agent", group(api, lambda r: f"{r['site'][4:]} vs {agent(r)}"))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--file", type=Path, default=GAMES_FILE)
    args = p.parse_args(argv)
    print("\n".join(report(load(args.file), agent_names())).rstrip())


if __name__ == "__main__":
    main()
