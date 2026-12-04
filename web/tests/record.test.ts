import { describe, expect, it } from "vitest";
import { Game } from "../src/game";
import { buildRecord, RECORD_VERSION, recordUndo, sendKey, type GameRecord, uuid, worthSending } from "../src/record";
import type { AgentInfo, Snapshot } from "../src/types";
import fixture from "./fixtures/record.json";

// The record the demo sends (spec §5.6). fixtures/record.json is a whole 8×8 game with an agent pass;
// tests/test_collector.py checks the collector accepts the same file, so the two sides agree.
const expected = fixture as GameRecord;
const snapshot: Snapshot = {
  id: "final",
  label: "Final",
  games: 1_000_000,
  model: "models/n/final.onnx",
  score_vs_random: 1,
  score_vs_positional: 0.9,
};
const agent = { id: "n", run: "e6-8x8/negamax-naive/seed1", snapshots: [snapshot] } as AgentInfo;
const ctx = { id: expected.id, session: expected.session, site: "dev", agent, snapshot, legalHidden: [], undos: 0 };

function replay(moves: number[]): Game {
  const game = new Game(8, false); // the visitor plays White
  for (const a of moves) game.play(a);
  return game;
}

describe("buildRecord", () => {
  it("matches the fixture the collector accepts", () => {
    const game = replay(expected.moves);
    expect(game.turn()).toBe("over");
    expect(buildRecord(game, { ...ctx, hints: new Set([7, 1]), legalHidden: new Set([5, 3]), undos: 2 })).toEqual(expected);
    expect(RECORD_VERSION).toBe(expected.v);
  });

  it("marks a game in progress as abandoned, with the score so far", () => {
    const game = replay(expected.moves.slice(0, 4));
    const record = buildRecord(game, { ...ctx, hints: [1] });
    expect(record.end).toBe("abandoned");
    expect(record.moves).toEqual([19, 18, 17, 20]);
    expect(record.score).toEqual(game.score());
    expect(record.human).toBe("white");
  });

  it("is worth sending only once the visitor has moved", () => {
    const game = new Game(8, false);
    expect(worthSending(game)).toBe(false);
    game.play(19); // Black: the agent
    expect(worthSending(game)).toBe(false);
    game.play(18); // White: the visitor
    expect(worthSending(game)).toBe(true);
    expect(game.history.map((m) => m.by)).toEqual(["agent", "human"]);
  });
});

describe("take-backs in the record", () => {
  it("forget the marks on the moves taken back, and count each undo", () => {
    const played = { hints: new Set([1, 5, 7]), legalHidden: new Set([3, 7]), undos: 0 };
    recordUndo(played, 6); // the history is back to 6 moves: indices 6 and up are gone
    expect([...played.hints].sort()).toEqual([1, 5]);
    expect([...played.legalHidden]).toEqual([3]);
    expect(played.undos).toBe(1);
  });

  it("change the send key even when the game is back to the same length", () => {
    const game = replay(expected.moves.slice(0, 10));
    const before = sendKey(game, 0);
    game.undo(); // back to the visitor's turn at 9 moves
    game.play(expected.moves[9]);
    expect(game.history.length).toBe(10);
    expect(sendKey(game, 1)).not.toBe(before); // so the line after the take-back gets sent
  });
});

describe("uuid", () => {
  it("is a lowercase version-4 UUID, different every time", () => {
    const a = uuid();
    expect(a).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(uuid()).not.toBe(a);
  });
});
