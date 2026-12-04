"""The visitor-game collector (spec §5.6): the demo POSTs each visitor's game here, and it's stored in
the server platform's Postgres after games.check_record replays it. Nothing here trains.

    POST /games    one record (JSON, sent as text/plain so browsers skip the CORS preflight)
                   → 204 stored (or already stored), 400 invalid, 403 wrong origin, 413 too big,
                     429 rate limited
    GET  /health   → 200 "ok" when the database answers

The play API (play.py; PLAY_API.md is the players' guide), each call with "Authorization: Bearer <key>":
    POST /play/games              start the key's next scheduled game → 201 the game
    GET  /play/games/{id}         → the game
    POST /play/games/{id}/move    {"move": "d3"} → the game after the agent's reply
    GET  /play/today              what's left of today's games, the nets being played, and a summary
    GET  /play/summary?day=…      a day's summary (default today): the random openings won, lost and
                                  drawn, and the two games from the start
Finished games are stored in `games` like visitors', with site "api/<key name>". Keys are rows in
play_keys (hashes only), added and revoked from the laptop with `make play-key` / `make revoke-key`
(scripts/play_keys.py), and take effect at once.

Configuration, from the environment (collector/.env on the server):
    DATABASE_URL            from the platform's new-db.sh
    ALLOWED_ORIGINS         comma-separated; default https://othello.johnnygoodlad.dev
    PLAY_SITE               where the manifest and models come from; default https://othello.johnnygoodlad.dev/
    PLAY_OPENINGS_PER_DAY   default 50: 100 games a day per key and agent

Runs behind Caddy as its own compose stack (collector/compose.yml). No IP address is stored: the
rate limiter sees the client's address in memory only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date

import play
from games import MAX_BYTES, Invalid, RateLimit, check_record
from psycopg import errors as pg_errors
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from othello_rl import engine

log = logging.getLogger("collector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "https://othello.johnnygoodlad.dev").split(",")
    if o.strip()
]
SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    id          uuid PRIMARY KEY,
    received_at timestamptz NOT NULL DEFAULT now(),
    record      jsonb NOT NULL
)
"""
# The demo can send a game more than once (the tab hidden mid-game, then finished), with the same id.
# Keep the latest copy, and only from the page session that started it. Moves only grow, except that
# a take-back shortens them and adds an undo, so the latest copy is the one with the most undos, then
# the most moves (games.py). Records from before undos have none.
UPSERT = """
INSERT INTO games AS g (id, record) VALUES (%s, %s)
ON CONFLICT (id) DO UPDATE SET record = EXCLUDED.record, received_at = now()
WHERE (COALESCE((EXCLUDED.record->>'undos')::int, 0), jsonb_array_length(EXCLUDED.record->'moves'))
    > (COALESCE((g.record->>'undos')::int, 0), jsonb_array_length(g.record->'moves'))
  AND EXCLUDED.record->>'session' = g.record->>'session'
RETURNING (xmax = 0) AS inserted
"""

pool = AsyncConnectionPool(os.environ.get("DATABASE_URL", ""), min_size=1, max_size=4, open=False)
# Generous per address: a game can arrive up to ~3 times, and friends on one network share an IP.
limit = RateLimit(per_key=300, total=3000)

# --- the play API ---------------------------------------------------------------------------------

PER_DAY = int(os.environ.get("PLAY_OPENINGS_PER_DAY", play.PER_DAY))
models = play.Models(os.environ.get("PLAY_SITE", "https://othello.johnnygoodlad.dev/"))
bank = play.load_openings()
play_limit = RateLimit(per_key=3600, total=20_000)  # requests an hour per key: one a second on average

PLAY_SCHEMA = [
    # Players' keys, as SHA-256 hashes. A name can be reissued after its key is revoked, so its games
    # stay under one "api/<name>" tag.
    """
    CREATE TABLE IF NOT EXISTS play_keys (
        id          bigserial PRIMARY KEY,
        name        text NOT NULL,
        key_hash    text NOT NULL UNIQUE,
        created_at  timestamptz NOT NULL DEFAULT now(),
        revoked_at  timestamptz
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS play_keys_active_name ON play_keys (name) WHERE revoked_at IS NULL",
    """
    CREATE TABLE IF NOT EXISTS play_games (
        id             uuid PRIMARY KEY,
        key_name       text NOT NULL,
        agent          text NOT NULL,
        day            date NOT NULL,
        slot           integer NOT NULL,
        bot_black      boolean NOT NULL,
        opening        integer NOT NULL,
        model          text NOT NULL,
        run            text NOT NULL,
        snapshot_games integer NOT NULL,
        moves          jsonb NOT NULL,
        status         text NOT NULL,
        score_you      integer,  -- disc counts once finished, for the summaries
        score_agent    integer,
        created_at     timestamptz NOT NULL DEFAULT now(),
        updated_at     timestamptz NOT NULL DEFAULT now()
    )
    """,
    # One game per scheduled slot a day; an abandoned game frees its slot.
    """
    CREATE UNIQUE INDEX IF NOT EXISTS play_games_slot ON play_games (key_name, agent, day, slot)
    WHERE status <> 'abandoned'
    """,
]
KEY_NAME = "SELECT name FROM play_keys WHERE key_hash = %s AND revoked_at IS NULL"
ACTIVE_KEYS = "SELECT count(*) FROM play_keys WHERE revoked_at IS NULL"
# Starts for one key and agent take turns, so the in-progress count and the free slot they see are
# current (held to the end of the transaction).
LOCK_PLAYER = "SELECT pg_advisory_xact_lock(hashtext(%s))"
ABANDON_STALE = """
UPDATE play_games SET status = 'abandoned', updated_at = now()
WHERE key_name = %s AND agent = %s AND status = 'playing' AND updated_at < now() - %s
"""
COUNT_ACTIVE = "SELECT count(*) FROM play_games WHERE key_name = %s AND agent = %s AND status = 'playing'"
TAKEN = (
    "SELECT slot FROM play_games WHERE key_name = %s AND agent = %s AND day = %s AND status <> 'abandoned'"
)
INSERT_PLAY = """
INSERT INTO play_games (id, key_name, agent, day, slot, bot_black, opening, model, run, snapshot_games, moves, status)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""
GAME_COLUMNS = "id, key_name, agent, bot_black, model, run, snapshot_games, opening, moves, status, day"
UPDATE_PLAY = """
UPDATE play_games SET moves = %s, status = %s, score_you = %s, score_agent = %s, updated_at = now()
WHERE id = %s
"""
DAY_FINISHED = """
SELECT agent, opening, bot_black, score_you, score_agent, model FROM play_games
WHERE key_name = %s AND day = %s AND status = 'finished' ORDER BY agent, slot
"""
STORE_FINISHED = "INSERT INTO games (id, record) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING"
TODAY = """
SELECT agent, status, count(*) FROM play_games WHERE key_name = %s AND day = %s AND status <> 'abandoned'
GROUP BY agent, status
"""


class TooLarge(Exception):
    pass


async def _body(request: Request) -> bytes:
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BYTES:
            raise TooLarge
        chunks.append(chunk)
    return b"".join(chunks)


async def store_game(request: Request) -> Response:
    origin = request.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        return PlainTextResponse("origin not allowed", status_code=403)
    if not limit.allow(request.client.host if request.client else "unknown"):
        return PlainTextResponse("too many games; try again later", status_code=429)
    try:
        record = check_record(json.loads(await _body(request)))
    except TooLarge:
        return PlainTextResponse("too large", status_code=413)
    except (ValueError, Invalid) as e:  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        log.info("rejected: %s", e)
        return PlainTextResponse(f"invalid: {e}", status_code=400)
    async with pool.connection() as conn:
        row = await (await conn.execute(UPSERT, (record["id"], Jsonb(record)))).fetchone()
    action = "unchanged" if row is None else "stored" if row[0] else "updated"
    log.info("%s %s: %s %s as %s, %d moves, %s", action, record["id"], record["agent"], record["snapshot"],
             record["human"], len(record["moves"]), record["end"])  # fmt: skip
    return Response(status_code=204)


def _error(status: int, message: str, **extra: object) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=status)


def _game(row: tuple) -> tuple[play.Game, str, object]:
    gid, key_name, agent, bot_black, model, run, snapshot_games, opening, moves, status, day = row
    game = play.Game(str(gid), key_name, agent, bot_black, model, run, snapshot_games, opening, list(moves))
    return game, status, day


async def _summary(conn, name: str, day) -> dict[str, dict]:
    """The key's finished games on `day`, summarised per agent (play.summarize), each with a line of text."""
    rows = await (await conn.execute(DAY_FINISHED, (name, day))).fetchall()
    games = [
        {"agent": a, "opening": o, "bot_black": b, "you": y, "agent_score": s, "model": m}
        for a, o, b, y, s, m in rows
    ]
    labels = {}
    try:
        labels = {a: (await asyncio.to_thread(models.current, a)).label for a in {g["agent"] for g in games}}
    except (play.Unavailable, play.UnknownAgent):
        pass
    summary = play.summarize(games, labels)
    for a in summary.values():
        a["text"] = play.summary_text(a)
    return summary


Handler = Callable[[Request, str], Awaitable[Response]]


def player(handler: Handler) -> Callable[[Request], Awaitable[Response]]:
    """The play API's door: a key in play_keys that hasn't been revoked, within its request rate."""

    async def route(request: Request) -> Response:
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
        name = None
        if token:
            async with pool.connection() as conn:
                row = await (await conn.execute(KEY_NAME, (play.hash_key(token),))).fetchone()
            name = row[0] if row else None
        if name is None:
            return _error(401, "missing or unknown key: send 'Authorization: Bearer <key>'")
        if not play_limit.allow(name):
            return _error(429, "too many requests; slow down")
        try:
            return await handler(request, name)
        except play.Unavailable as e:
            log.warning("play: %s", e)
            return _error(503, "the agents' models can't be loaded right now; try again shortly")

    return route


async def _json_body(request: Request) -> dict:
    raw = await _body(request)
    body = json.loads(raw) if raw.strip() else {}
    if not isinstance(body, dict):
        raise Invalid("expected a JSON object")
    return body


async def start_play(request: Request, name: str) -> Response:
    try:
        agent = (await _json_body(request)).get("agent", "n")
    except TooLarge:
        return _error(413, "too large")
    except ValueError as e:
        return _error(400, f"invalid body: {e}")
    try:
        version = await asyncio.to_thread(models.current, agent)
    except play.UnknownAgent as e:
        return _error(400, str(e))
    net = await asyncio.to_thread(models.net, version.model)
    day = play.today()
    slots = play.day_slots(day, bank, PER_DAY)
    for _ in range(3):  # the lock makes a clash unlikely; the unique index refuses one if it happens
        try:
            async with pool.connection() as conn, conn.transaction():
                await conn.execute(LOCK_PLAYER, (f"play:{name}:{agent}",))
                await conn.execute(ABANDON_STALE, (name, agent, play.STALE))
                active = (await (await conn.execute(COUNT_ACTIVE, (name, agent))).fetchone())[0]
                if active >= play.MAX_ACTIVE:
                    return _error(
                        429, f"{active} games already in progress; finish one first (or wait an hour)"
                    )
                taken = [r[0] for r in await (await conn.execute(TAKEN, (name, agent, day))).fetchall()]
                index = play.next_slot(taken, len(slots))
                if index is None:
                    reset = play.next_reset().isoformat()
                    summary = (await _summary(conn, name, day)).get(agent)
                    return _error(
                        429,
                        f"today's {len(slots)} games are done; more at {reset}",
                        resets_at=reset,
                        summary=summary,
                    )
                slot = slots[index]
                game = play.Game(
                    str(uuid.uuid4()), name, agent, slot.bot_black, version.model, version.run, version.games,
                    len(slot.opening), play.start_moves(slot, net.choose),
                )  # fmt: skip
                await conn.execute(
                    INSERT_PLAY,
                    (game.id, name, agent, day, index, slot.bot_black, game.opening, game.model, game.run,
                     game.snapshot_games, Jsonb(game.moves), "playing"),
                )  # fmt: skip
        except pg_errors.UniqueViolation:
            continue
        log.info("play: %s started %s game %s (slot %d: opening %d, as %s) against %s",
                 name, agent, game.id, index, slot.opening_index, "black" if slot.bot_black else "white",
                 game.model)  # fmt: skip
        return JSONResponse(play.view(game, len(slots) - len(taken) - 1), status_code=201)
    return _error(503, "busy; try again")


async def get_play(request: Request, name: str) -> Response:
    try:
        gid = str(uuid.UUID(request.path_params["id"]))
    except ValueError:
        return _error(404, "no such game")
    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                f"SELECT {GAME_COLUMNS} FROM play_games WHERE id = %s AND key_name = %s", (gid, name)
            )
        ).fetchone()
    if row is None:
        return _error(404, "no such game")
    game, status, _ = _game(row)
    return JSONResponse({**play.view(game), "status": status})


async def move_play(request: Request, name: str) -> Response:
    try:
        gid = str(uuid.UUID(request.path_params["id"]))
    except ValueError:
        return _error(404, "no such game")
    try:
        move = play.parse_move((await _json_body(request)).get("move"))
    except TooLarge:
        return _error(413, "too large")
    except ValueError as e:
        return _error(400, str(e))
    async with pool.connection() as conn, conn.transaction():
        row = await (
            await conn.execute(
                f"SELECT {GAME_COLUMNS} FROM play_games WHERE id = %s AND key_name = %s FOR UPDATE",
                (gid, name),
            )
        ).fetchone()
        if row is None:
            return _error(404, "no such game")
        game, status, day = _game(row)
        if status != "playing":
            return _error(409, f"the game is {status}", game=play.view(game))
        net = await asyncio.to_thread(models.net, game.model)
        try:
            game.moves = play.play_move(game, move, net.choose)
        except play.IllegalMove as e:
            return _error(400, str(e), legal=e.legal)
        finished = engine.is_terminal(game.state())
        view = play.view(game)
        scores = (view["score"]["you"], view["score"]["agent"]) if finished else (None, None)
        await conn.execute(
            UPDATE_PLAY, (Jsonb(game.moves), "finished" if finished else "playing", *scores, gid)
        )
        if finished:
            record = check_record(play.record(game), api=True)
            await conn.execute(STORE_FINISHED, (game.id, Jsonb(record)))
            # The day's last game: the summary comes with it.
            summary = await _summary(conn, name, day)
            done = summary.get(game.agent)
            if done and done["openings"]["played"] + sum(1 for g in done["from_the_start"].values() if g) == (
                play.games_per_day(PER_DAY)
            ):
                view["day_summary"] = done
    if finished:
        log.info("play: %s finished %s game %s: %s %d-%d, %d moves", name, game.agent, game.id, view["result"],
                 view["score"]["you"], view["score"]["agent"], len(game.moves))  # fmt: skip
    return JSONResponse(view)


async def today_play(request: Request, name: str) -> Response:
    day = play.today()
    async with pool.connection() as conn:
        rows = await (await conn.execute(TODAY, (name, day))).fetchall()
        summary = await _summary(conn, name, day)
    counts: dict[str, dict[str, int]] = {}
    for agent, status, count in rows:
        counts.setdefault(agent, {})[status] = count
    total = play.games_per_day(PER_DAY)
    agents = {}
    for agent in await asyncio.to_thread(models.agents):
        version = await asyncio.to_thread(models.current, agent)
        c = counts.get(agent, {})
        agents[agent] = {
            "name": version.label,
            "model": version.model,
            "finished": c.get("finished", 0),
            "in_progress": c.get("playing", 0),
            "left": total - c.get("finished", 0) - c.get("playing", 0),
            "summary": summary.get(agent),
        }
    return JSONResponse(
        {
            "day": day.isoformat(),
            "resets_at": play.next_reset().isoformat(),
            "games_per_day": total,
            "agents": agents,
        }
    )


async def summary_play(request: Request, name: str) -> Response:
    raw = request.query_params.get("day")
    try:
        day = date.fromisoformat(raw) if raw else play.today()
    except ValueError:
        return _error(400, "day: expected YYYY-MM-DD")
    async with pool.connection() as conn:
        summary = await _summary(conn, name, day)
    return JSONResponse({"day": day.isoformat(), "agents": summary})


async def health(request: Request) -> Response:
    async with pool.connection() as conn:
        await conn.execute("SELECT 1")
    return PlainTextResponse("ok")


@asynccontextmanager
async def lifespan(app: Starlette):
    await pool.open(wait=True, timeout=30)
    async with pool.connection() as conn:
        await conn.execute(SCHEMA)
        for statement in PLAY_SCHEMA:
            await conn.execute(statement)
        keys = (await (await conn.execute(ACTIVE_KEYS)).fetchone())[0]
    log.info("ready; allowed origins: %s", ", ".join(ALLOWED_ORIGINS))
    log.info(
        "play API: %d active key(s), %d games a day each, agents from %s",
        keys,
        play.games_per_day(PER_DAY),
        models.site,
    )
    yield
    await pool.close()


app = Starlette(
    routes=[
        Route("/games", store_game, methods=["POST"]),
        Route("/health", health, methods=["GET"]),
        Route("/play/games", player(start_play), methods=["POST"]),
        Route("/play/games/{id}", player(get_play), methods=["GET"]),
        Route("/play/games/{id}/move", player(move_play), methods=["POST"]),
        Route("/play/today", player(today_play), methods=["GET"]),
        Route("/play/summary", player(summary_play), methods=["GET"]),
    ],
    middleware=[
        Middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["POST"], max_age=86400)
    ],
    lifespan=lifespan,
)
