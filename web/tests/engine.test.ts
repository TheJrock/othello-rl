import { describe, expect, it } from "vitest";
import * as E from "../src/engine";

// The exhaustive check is engine.parity.test.ts (every ply of Python's random games). These cover
// what those games can't: errors, parsing, and the display helpers.

describe("action conventions (same as engine.py)", () => {
  it("has n*n squares plus pass", () => {
    expect(E.actionSize(6)).toBe(37);
    expect(E.passAction(6)).toBe(36);
    expect(E.actionSize(4)).toBe(17);
  });
});

describe("initial position", () => {
  it("matches engine.initial on every size", () => {
    expect(E.toString(E.initial(4))).toBe("....\n.OX.\n.XO.\n....");
    expect(E.toString(E.initial(8)).split("\n")[3]).toBe("...OX...");
    expect(E.initial(6).blackToMove).toBe(true);
    expect(() => E.initial(5)).toThrow("board size");
  });

  it("has the four standard openings", () => {
    const legal = E.legalMask(E.initial(8)).flatMap((ok, i) => (ok ? [i] : []));
    expect(legal).toEqual([19, 26, 37, 44]);
    expect(E.discCounts(E.initial(8))).toEqual({ black: 2, white: 2 });
  });
});

describe("board strings", () => {
  it("round-trips and ignores whitespace", () => {
    const text = "X..O\n.OX.\n.XO.\n....";
    expect(E.toString(E.fromString(text))).toBe(text);
    expect(E.toString(E.fromString("  X..O .OX. \n.XO. ...."))).toBe(text);
    expect(E.fromString(text, false).blackToMove).toBe(false);
  });

  it("rejects bad input", () => {
    expect(() => E.fromString("X..")).toThrow("expected 16, 36 or 64 squares");
    expect(() => E.fromString(".".repeat(25))).toThrow("expected 16, 36 or 64 squares");
    expect(() => E.fromString("Z" + ".".repeat(15))).toThrow("unexpected character");
  });
});

describe("step", () => {
  // Positions and expected results computed with engine.py.
  it("flips, swaps perspective and colour", () => {
    const { next, reward, done } = E.step(E.initial(4), 1); // Black plays (0, 1), flipping (1, 1)
    expect(E.toString(next)).toBe(".O..\n.OO.\n.OX.\n....");
    expect([next.blackToMove, reward, done]).toEqual([false, 0, false]);
    expect(E.discCounts(next)).toEqual({ black: 4, white: 1 });
    expect(E.flips(E.initial(4), 1)).toEqual([5]);
  });

  it("refuses illegal moves and passes", () => {
    const s = E.initial(4);
    expect(() => E.step(s, 0)).toThrow("not a legal move");
    expect(() => E.step(s, 5)).toThrow("not a legal move"); // occupied
    expect(() => E.step(s, E.passAction(4))).toThrow("pass is only legal");
    expect(E.flips(s, 0)).toEqual([]);
  });

  it("handles a forced pass", () => {
    const s = E.fromString("....\nXXXO\n.XOO\n.OOO");
    expect(E.legalMask(s).flatMap((ok, i) => (ok ? [i] : []))).toEqual([E.passAction(4)]);
    expect(E.isTerminal(s)).toBe(false);
    const { next, reward, done } = E.step(s, E.passAction(4));
    expect(E.toString(next)).toBe("....\nOOOX\n.OXX\n.XXX");
    expect([next.blackToMove, reward, done]).toEqual([false, 0, false]);
    expect(E.legalMask(next).flatMap((ok, i) => (ok ? [i] : []))).toEqual([0, 1, 2, 8]);
  });

  it("ends a drawn game with reward 0, never -0", () => {
    const { next, reward, done } = E.step(E.fromString("OOOX\nOOOX\nOOOO\n.XXX"), 12);
    expect(E.toString(next)).toBe("XXXO\nXXOO\nXOXX\nOOOO");
    expect(done).toBe(true);
    expect(Object.is(reward, 0)).toBe(true);
    expect(E.outcome(next)).toBe(0);
    expect(E.isTerminal(next)).toBe(true);
    expect(E.legalMask(next).every((ok) => !ok)).toBe(true);
    expect(() => E.step(next, E.passAction(4))).toThrow("the game is over");
  });
});

describe("toPlanes", () => {
  it("is [side to move, other side, legal] in row-major order", () => {
    const planes = E.toPlanes(E.initial(4));
    expect(planes.length).toBe(48);
    expect(Array.from(planes.slice(0, 16)).flatMap((v, i) => (v ? [i] : []))).toEqual([6, 9]);
    expect(Array.from(planes.slice(16, 32)).flatMap((v, i) => (v ? [i] : []))).toEqual([5, 10]);
    expect(Array.from(planes.slice(32)).flatMap((v, i) => (v ? [i] : []))).toEqual([1, 4, 11, 14]);
  });
});
