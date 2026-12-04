/**
 * Recording visitors' games, to train future versions later (spec §5.6). The agents on the page
 * never change; the games go to the collector on the author's server (collector/app.py), which
 * replays each one before storing it.
 *
 * What's sent: the moves, which agent and training stage played, the visitor's colour, which of
 * their moves were made with the ranks showing or with legal moves hidden, how many times they took
 * back a move, and the result. No cookies, and the two ids are
 * random: one per game, one per page load. Nothing is sent unless the site was built with
 * VITE_GAMES_URL and the visitor leaves "Save my games" on.
 */

import type { Game } from "./game";
import type { AgentInfo, Snapshot } from "./types";

export const RECORD_VERSION = 1; // collector/games.py checks this; bump both together

// The fields and their meaning are documented in collector/games.py.
export interface GameRecord {
  v: number;
  id: string;
  session: string;
  site: string;
  n: number;
  agent: string;
  run: string;
  snapshot: string;
  snapshot_games: number;
  model: string;
  human: "black" | "white";
  moves: number[];
  hints: number[];
  legal_hidden: number[];
  undos: number;
  end: "finished" | "abandoned";
  score: { human: number; agent: number };
}

export interface Recording {
  url: string; // the collector's POST /games
  site: string; // the build's git commit, or "dev"
}

export interface RecordContext {
  id: string;
  session: string;
  site: string;
  agent: AgentInfo;
  snapshot: Snapshot;
  hints: Iterable<number>; // indices into game.history
  legalHidden: Iterable<number>; // indices into game.history: the visitor's moves with legal moves hidden
  undos: number; // take-backs so far
}

export function buildRecord(game: Game, ctx: RecordContext): GameRecord {
  return {
    v: RECORD_VERSION,
    id: ctx.id,
    session: ctx.session,
    site: ctx.site,
    n: game.n,
    agent: ctx.agent.id,
    run: ctx.agent.run,
    snapshot: ctx.snapshot.id,
    snapshot_games: ctx.snapshot.games,
    model: ctx.snapshot.model,
    human: game.humanIsBlack ? "black" : "white",
    moves: game.history.map((m) => m.action),
    hints: [...ctx.hints].sort((a, b) => a - b),
    legal_hidden: [...ctx.legalHidden].sort((a, b) => a - b),
    undos: ctx.undos,
    end: game.turn() === "over" ? "finished" : "abandoned",
    score: game.score(),
  };
}

/** What a take-back changes in the game's record: the marks on the removed moves go (a later move
 * takes their place in the history), and the count goes up. `length`: the history after it. */
export function recordUndo(
  played: { hints: Set<number>; legalHidden: Set<number>; undos: number },
  length: number,
): void {
  for (const marks of [played.hints, played.legalHidden]) {
    for (const i of [...marks]) if (i >= length) marks.delete(i);
  }
  played.undos++;
}

/**
 * Where a game's sends stand. A game can be sent more than once with the same id (the tab hidden
 * mid-game, then finished), and the collector keeps the copy with the most undos, then the most
 * moves. Both only grow over a game (a take-back shortens the moves but adds an undo), so the copy
 * kept is always the latest. A send is needed only when this has changed since the last one.
 */
export function sendKey(game: Game, undos: number): string {
  return `${undos}:${game.history.length}`;
}

/** Worth sending: the visitor made at least one move. */
export function worthSending(game: Game): boolean {
  return game.history.some((m) => m.by === "human");
}

/** A random lowercase UUID (crypto.randomUUID needs a secure context; this works anywhere). */
export function uuid(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

/**
 * Fire and forget. sendBeacon survives the page closing; text/plain keeps it a simple request, so
 * there's no CORS preflight. If the collector is down, the game is lost and the page doesn't care.
 */
export function sendRecord(url: string, record: GameRecord): void {
  const body = JSON.stringify(record);
  try {
    if (navigator.sendBeacon?.(url, new Blob([body], { type: "text/plain;charset=UTF-8" }))) return;
  } catch {
    // fall back to fetch
  }
  void fetch(url, { method: "POST", body, keepalive: true, headers: { "Content-Type": "text/plain;charset=UTF-8" } }).catch(
    () => {},
  );
}

// The visitor's "Save my games" choice, remembered in this browser only. Storage can be blocked
// (private windows); then the choice lasts for the page.
const OPT_OUT_KEY = "othello-rl:save-games";

export function savingAllowed(): boolean {
  try {
    return localStorage.getItem(OPT_OUT_KEY) !== "off";
  } catch {
    return true;
  }
}

export function rememberSaving(on: boolean): void {
  try {
    if (on) localStorage.removeItem(OPT_OUT_KEY);
    else localStorage.setItem(OPT_OUT_KEY, "off");
  } catch {
    // not remembered
  }
}
