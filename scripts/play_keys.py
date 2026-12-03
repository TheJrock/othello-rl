"""Play API keys (collector/play.py, PLAY_API.md), managed from the laptop over ssh; no restart needed.

    make play-key NAME=boss       # a new key: printed once, only its hash goes to the server
    make play-keys                # every key, with its games so far and today
    make revoke-key NAME=boss     # turn a key off at once (its games stay); the name can be reissued

The key is made here and never leaves this terminal except as you send it to the player. The server's
play_keys table (created by the collector at startup) holds only its SHA-256 hash, reached the way the
nightly pull reaches the database: ssh, then psql in the platform's postgres container.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = "https://github.com/TheJrock/othello-rl/blob/main/collector/PLAY_API.md"


def _play():
    spec = importlib.util.spec_from_file_location("collector_play", ROOT / "collector" / "play.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("collector_play", module)
    spec.loader.exec_module(module)
    return module


play = _play()


@dataclass(frozen=True)
class Target:
    """Where the database is: over ssh to `server`, or (local, for testing) a container on this machine."""

    server: str = "oracle"
    container: str = "postgres"
    db_user: str = "postgres"
    db: str = "othello"
    local: bool = False


Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _run(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)


def sql(statement: str, target: Target, run: Runner = _run) -> list[list[str]]:
    """Run one statement; its rows as lists of fields. RuntimeError with psql's message if it fails."""
    # -q: no "INSERT 0 1" / "UPDATE 0" status lines, which would read as rows
    psql = ["docker", "exec", target.container, "psql", "-U", target.db_user, "-d", target.db,
            "-v", "ON_ERROR_STOP=1", "-qAt", "-F", "|", "-c", statement]  # fmt: skip
    argv = psql if target.local else [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", target.server, " ".join(map(shlex.quote, psql)),
    ]  # fmt: skip
    out = run(argv)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or f"exit {out.returncode}")
    return [line.split("|") for line in out.stdout.splitlines() if line.strip()]


def _explain(err: RuntimeError, name: str = "") -> str:
    msg = str(err)
    if 'relation "play_keys" does not exist' in msg:
        return (
            "the server's collector doesn't have keys yet: deploy the updated collector first, then try again"
        )
    if "play_keys_active_name" in msg:
        return f"{name!r} already has an active key; revoke it first (make revoke-key NAME={name}) or pick another name"
    if "ssh" in msg.lower() or "could not resolve" in msg.lower() or "connection" in msg.lower():
        return f"couldn't reach the server: {msg}"
    return msg


def add(name: str, target: Target, run: Runner = _run) -> list[str]:
    play.check_key_name(name)
    token, digest = play.new_key()
    sql(f"INSERT INTO play_keys (name, key_hash) VALUES ('{name}', '{digest}') RETURNING id", target, run)
    return [
        f"Key for {name}: {token}",
        "",
        "Send them the key and the guide; the key isn't stored anywhere, so this is the only copy.",
        f"  {GUIDE}",
        f"Their games will be tagged api/{name}. It works now; no restart needed.",
    ]


def revoke(name: str, target: Target, run: Runner = _run) -> list[str]:
    play.check_key_name(name)
    rows = sql(
        f"UPDATE play_keys SET revoked_at = now() WHERE name = '{name}' AND revoked_at IS NULL RETURNING name",
        target,
        run,
    )
    if not rows:
        return [f"No active key named {name!r}."]
    return [f"Revoked {name}'s key: it stops working now. Their games so far stay in the data."]


LIST = """
SELECT k.name, to_char(k.created_at, 'YYYY-MM-DD'), coalesce(to_char(k.revoked_at, 'YYYY-MM-DD'), ''),
  (SELECT count(*) FROM play_games g WHERE g.key_name = k.name AND g.status = 'finished'
     AND g.created_at >= k.created_at AND (k.revoked_at IS NULL OR g.created_at < k.revoked_at)),
  (SELECT count(*) FROM play_games g WHERE g.key_name = k.name AND g.status = 'finished'
     AND g.day = (now() AT TIME ZONE 'utc')::date AND g.created_at >= k.created_at AND k.revoked_at IS NULL)
FROM play_keys k ORDER BY k.created_at
"""


def listing(target: Target, run: Runner = _run) -> list[str]:
    rows = sql(LIST, target, run)
    if not rows:
        return ["No keys yet: make play-key NAME=..."]
    out = [f"{'name':<20} {'created':<11} {'status':<19} {'games':>6} {'today':>6}"]
    for name, created, revoked, games, today in rows:
        status = f"revoked {revoked}" if revoked else "active"
        out.append(f"{name:<20} {created:<11} {status:<19} {games:>6} {today if not revoked else '':>6}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["add", "list", "revoke"])
    p.add_argument("name", nargs="?")
    p.add_argument("--server", default="oracle", help="ssh host of the server (default: oracle)")
    p.add_argument("--local", action="store_true", help="testing: a postgres container on this machine")
    p.add_argument("--container", default="postgres")
    p.add_argument("--db-user", default="postgres")
    p.add_argument("--db", default="othello")
    args = p.parse_args(argv)
    target = Target(args.server, args.container, args.db_user, args.db, args.local)
    if args.command in ("add", "revoke") and not args.name:
        p.error(f"{args.command} needs a NAME")
    try:
        if args.command == "add":
            lines = add(args.name, target)
        elif args.command == "revoke":
            lines = revoke(args.name, target)
        else:
            lines = listing(target)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(_explain(e, args.name or ""), file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
