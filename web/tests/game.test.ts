import { describe, expect, it } from "vitest";
import { greedy, RANK_TIE, rankMoves } from "../src/agent";
import * as E from "../src/engine";
import { Game, squareName, statusText } from "../src/game";

// The play view's rules (spec §5.1). Positions with passes are from engine.py's random games.
// The status line is checked for what it has to get right (the agent's square, telling one situation
// from another), not its exact wording, which can change freely in game.ts.
const MUST_PASS = "....\nXXXO\n.XOO\n.OOO"; // the side to move has no square, the other side does
const YOUR_MOVE = statusText(new Game(8, true)); // an ordinary turn, nothing else to report

describe("Game", () => {
  it("starts with Black to move", () => {
    const game = new Game(8, true);
    expect(game.turn()).toBe("human");
    expect(game.humanSquares()).toEqual([19, 26, 37, 44]);
    expect(new Game(8, false).turn()).toBe("agent");
    expect(new Game(8, false).humanSquares()).toEqual([]);
  });

  it("alternates turns and names the agent's move", () => {
    const game = new Game(8, true);
    const mine = game.play(19); // d3
    expect(mine).toEqual({ by: "human", action: 19, flipped: [27] });
    expect(game.turn()).toBe("agent");
    expect(statusText(game, true)).not.toBe(statusText(game, false));
    const reply = E.legalMask(game.state).indexOf(true);
    game.play(reply);
    expect(game.last?.by).toBe("agent");
    expect(statusText(game)).toContain(squareName(reply, 8));
    expect(game.score()).toEqual({ human: 3, agent: 3 });
  });

  it("makes the visitor press Pass themselves", () => {
    const game = new Game(4, true);
    game.state = E.fromString(MUST_PASS, true);
    expect(game.turn()).toBe("human");
    expect(game.mustPass()).toBe(true);
    expect(game.humanSquares()).toEqual([]);
    expect(statusText(game)).not.toBe(YOUR_MOVE);
    game.play(E.passAction(4));
    expect(game.turn()).toBe("agent");
    expect(game.last).toEqual({ by: "human", action: 16, flipped: [] });
  });

  it("announces the agent's pass", () => {
    const game = new Game(4, false);
    game.state = E.fromString(MUST_PASS, true); // Black (the agent) to move, with no square
    expect(game.turn()).toBe("agent");
    game.play(E.passAction(4));
    expect(game.turn()).toBe("human");
    expect(statusText(game)).not.toBe(YOUR_MOVE);
  });

  it("treats a single legal square as an ordinary turn", () => {
    const game = new Game(4, true);
    game.state = E.fromString("OOOX\nOOOX\nOOOO\n.XXX", true); // only square 12
    expect(game.mustPass()).toBe(false);
    expect(game.humanSquares()).toEqual([12]);
    expect(statusText(game)).toBe(YOUR_MOVE);
  });

  it("reports the result", () => {
    const game = new Game(4, true);
    game.state = E.fromString("XXXX\nXXXX\nXXXX\nXXXO", true);
    expect(game.turn()).toBe("over");
    expect(game.score()).toEqual({ human: 15, agent: 1 });
    const win = statusText(game);
    game.state = E.fromString("XXXX\nXXXX\nXXXX\nXXXO", false); // the same board with White to move
    expect(game.score()).toEqual({ human: 1, agent: 15 });
    const loss = statusText(game);
    game.state = E.fromString("XXXO\nXXOO\nXOXX\nOOOO", false);
    expect(game.score()).toEqual({ human: 8, agent: 8 });
    const draw = statusText(game);
    // A win, a loss and a draw each read differently, and not just in their numbers.
    const words = (text: string) => text.replace(/\d+/g, "#");
    expect(new Set([win, loss, draw, YOUR_MOVE].map(words)).size).toBe(4);
    expect(() => game.play(0)).toThrow("the game is over");
  });

  it("refuses illegal moves", () => {
    expect(() => new Game(8, true).play(0)).toThrow("not a legal move");
  });

  it("names the agent in every line about it, and not in the visitor's own", () => {
    const agentLines: [Game, boolean][] = [];
    const thinking = new Game(8, true);
    thinking.play(19);
    agentLines.push([thinking, true]); // thinking
    const replied = new Game(8, true);
    replied.play(19);
    replied.play(E.legalMask(replied.state).indexOf(true));
    agentLines.push([replied, false]); // played a square
    const passed = new Game(4, false);
    passed.state = E.fromString(MUST_PASS, true);
    passed.play(E.passAction(4));
    agentLines.push([passed, false]); // passed
    const lost = new Game(4, true);
    lost.state = E.fromString("XXXX\nXXXX\nXXXX\nXXXO", false);
    agentLines.push([lost, false]); // won
    for (const [game, isThinking] of agentLines) expect(statusText(game, isThinking, "Nash")).toContain("Nash");
    expect(statusText(new Game(8, true), false, "Nash")).not.toContain("Nash"); // an ordinary turn
  });
});

// A random 4×4 game where Black is forced to pass at moves 10 and 12.
const PASSING = [1, 8, 15, 11, 13, 2, 0, 12, 7, 3, 16, 4, 16, 14];

function replayed(n: number, humanIsBlack: boolean, moves: number[]): Game {
  const game = new Game(n, humanIsBlack);
  for (const a of moves) game.play(a);
  return game;
}

describe("undo", () => {
  it("takes back the visitor's disc and the agent's reply", () => {
    const game = replayed(8, true, [19, 18]); // d3, then the agent's c3
    expect(game.canUndo()).toBe(true);
    expect(game.undo()).toBe(2);
    expect(game.history).toEqual([]);
    expect(game.state).toEqual(new Game(8, true).state);
    expect(game.last).toBeNull();
    expect(game.turn()).toBe("human");
  });

  it("works while the agent is still to reply", () => {
    const game = replayed(8, true, [19]);
    expect(game.turn()).toBe("agent");
    expect(game.undo()).toBe(1);
    expect(game.turn()).toBe("human");
  });

  it("goes back one disc at a time to the visitor's first, then has nothing to take back", () => {
    const game = replayed(8, false, [19, 18, 17, 20, 21]); // the agent opens; the visitor is White
    expect(game.undo()).toBe(2);
    expect(game.history.map((m) => m.action)).toEqual([19, 18, 17]);
    expect(game.undo()).toBe(2);
    expect(game.history.map((m) => m.action)).toEqual([19]); // the agent's opening move stays
    expect(game.turn()).toBe("human");
    expect(game.canUndo()).toBe(false);
    expect(() => game.undo()).toThrow("nothing to take back");
  });

  it("skips the visitor's own forced pass, back to their last disc", () => {
    const game = replayed(4, true, PASSING.slice(0, 12)); // Black (the visitor) passed at move 10
    expect(game.mustPass()).toBe(true);
    expect(game.undo()).toBe(4); // their disc at move 8, the agent's reply, their pass, the agent's move
    expect(game.history.length).toBe(8);
    expect(game.humanSquares()).toContain(PASSING[8]);
  });

  it("takes back the agent's pass along with the visitor's disc before it", () => {
    const game = replayed(4, false, PASSING.slice(0, 11)); // Black (the agent) just passed
    expect(game.turn()).toBe("human");
    expect(game.undo()).toBe(2);
    expect(game.state).toEqual(replayed(4, false, PASSING.slice(0, 9)).state);
    expect(game.last?.action).toBe(PASSING[8]);
  });

  it("is over once the game is", () => {
    const game = replayed(4, false, PASSING);
    expect(game.turn()).toBe("over");
    expect(game.canUndo()).toBe(false);
    expect(() => game.undo()).toThrow("nothing to take back");
  });
});

describe("squareName", () => {
  it("uses column letters and row numbers from the top", () => {
    expect([squareName(0, 8), squareName(19, 8), squareName(63, 8), squareName(5, 6)]).toEqual(["a1", "d3", "h8", "f1"]);
  });
});

describe("greedy", () => {
  it("takes the best legal action and breaks exact ties at random", () => {
    const q = [0.5, 0.5, 0.2, 0.9];
    expect(greedy(q, [0, 1, 2], () => 0)).toBe(0);
    expect(greedy(q, [0, 1, 2], () => 0.99)).toBe(1); // 0.9 at action 3 is illegal here
    expect(greedy(q, [2, 3], () => 0.5)).toBe(3);
  });
});

describe("rankMoves", () => {
  const ranks = (...args: Parameters<typeof rankMoves>) => Object.fromEntries(rankMoves(...args));

  it("groups legal moves into the top three ranks", () => {
    expect(RANK_TIE).toBe(0.02);
    const q = [0.3, 0.1, 0.295, 0.25, 0.9, 0.24, 0.2, 0.05]; // 0.9 at action 4 is illegal
    const legal = [0, 1, 2, 3, 5, 6, 7];
    expect(ranks(q, legal)).toEqual({ 0: 1, 2: 1, 3: 2, 5: 2, 6: 3 });
    expect(ranks(q, [...legal].reverse())).toEqual(ranks(q, legal)); // order of `legal` doesn't matter
    expect(ranks(q, legal, RANK_TIE, 1)).toEqual({ 0: 1, 2: 1 });
  });

  it("anchors each rank to its best move, and a gap of exactly `tie` starts a new rank", () => {
    // Steps of 0.125 never reach the tie of 0.25, but chaining them would put all six in rank 1.
    const q = [1, 0.875, 0.75, 0.625, 0.5, 0.375];
    expect(ranks(q, [0, 1, 2, 3, 4, 5], 0.25)).toEqual({ 0: 1, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3 });
  });

  it("handles exact ties, a single move, and no moves", () => {
    expect(ranks([0.1, 0.1, 0.1], [0, 1, 2])).toEqual({ 0: 1, 1: 1, 2: 1 });
    expect(ranks([0.1, 0.2, -0.4], [2])).toEqual({ 2: 1 });
    expect(ranks([0.1], [])).toEqual({});
  });
});
