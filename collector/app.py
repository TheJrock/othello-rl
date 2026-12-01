"""The visitor-game collector (spec §5.6): the demo POSTs each visitor's game here, and it's stored in
the server platform's Postgres after games.check_record replays it. Nothing here trains.

    POST /games    one record (JSON, sent as text/plain so browsers skip the CORS preflight)
                   → 204 stored (or already stored), 400 invalid, 403 wrong origin, 413 too big,
                     429 rate limited
    GET  /health   → 200 "ok" when the database answers

Configuration, from the environment (collector/.env on the server):
    DATABASE_URL       from the platform's new-db.sh
    ALLOWED_ORIGINS    comma-separated; default https://othello.johnnygoodlad.dev

Runs behind Caddy as its own compose stack (collector/compose.yml). No IP address is stored: the
rate limiter sees the client's address in memory only.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from games import MAX_BYTES, Invalid, RateLimit, check_record
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.routing import Route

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
# The demo can send a game more than once as it grows (the tab hidden mid-game, then finished), with
# the same id. Keep the copy with the most moves, and only from the page session that started it.
UPSERT = """
INSERT INTO games AS g (id, record) VALUES (%s, %s)
ON CONFLICT (id) DO UPDATE SET record = EXCLUDED.record, received_at = now()
WHERE jsonb_array_length(EXCLUDED.record->'moves') > jsonb_array_length(g.record->'moves')
  AND EXCLUDED.record->>'session' = g.record->>'session'
RETURNING (xmax = 0) AS inserted
"""

pool = AsyncConnectionPool(os.environ.get("DATABASE_URL", ""), min_size=1, max_size=4, open=False)
# Generous per address: a game can arrive up to ~3 times, and friends on one network share an IP.
limit = RateLimit(per_key=300, total=3000)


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


async def health(request: Request) -> Response:
    async with pool.connection() as conn:
        await conn.execute("SELECT 1")
    return PlainTextResponse("ok")


@asynccontextmanager
async def lifespan(app: Starlette):
    await pool.open(wait=True, timeout=30)
    async with pool.connection() as conn:
        await conn.execute(SCHEMA)
    log.info("ready; allowed origins: %s", ", ".join(ALLOWED_ORIGINS))
    yield
    await pool.close()


app = Starlette(
    routes=[Route("/games", store_game, methods=["POST"]), Route("/health", health, methods=["GET"])],
    middleware=[
        Middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["POST"], max_age=86400)
    ],
    lifespan=lifespan,
)
