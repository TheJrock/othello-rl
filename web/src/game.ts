/**
 * One game of the play view (spec §5.1), without the DOM or the network: whose turn it is, what the
 * visitor may do, and what the status line says. ui/play.ts drives it and asks the agent for moves.
 *
 * Passes are never automatic for the visitor: with no legal square the status says so and the
 * visitor presses Pass. When the agent has to pass, the status says so too. A turn with a single
 * legal square is an ordinary turn.
 *
 * The visitor can take back moves (undo) until the game is over, one placed disc at a time, back to
 * their first.
 */

import { discCounts, flips, initial, isTerminal, legalMask, passAction, type State, step } from "./engine";

export type Side = "human" | "agent";
export type Turn = Side | "over";

export interface Move {
  by: Side;
  action: number; // a square, or passAction(n)
  flipped: number[];
}

export class Game {
  state: State;
  last: Move | null = null;
  readonly history: Move[] = []; // every move so far, both sides (record.ts sends it)

  constructor(
    readonly n: number,
    readonly humanIsBlack: boolean,
  ) {
    this.state = initial(n);
  }

  turn(): Turn {
    if (isTerminal(this.state)) return "over";
    return this.state.blackToMove === this.humanIsBlack ? "human" : "agent";
  }

  /** The squares the visitor may play now (empty when it isn't their turn or they must pass). */
  humanSquares(): number[] {
    if (this.turn() !== "human") return [];
    return legalMask(this.state).flatMap((ok, a) => (ok && a !== passAction(this.n) ? [a] : []));
  }

  /** True when it's the visitor's turn and passing is their only legal action. */
  mustPass(): boolean {
    return this.turn() === "human" && legalMask(this.state)[passAction(this.n)];
  }

  /** Play a legal action for whoever's turn it is. Throws for an illegal one, as engine.step does. */
  play(action: number): Move {
    const by = this.turn();
    if (by === "over") throw new Error("the game is over");
    const flipped = action === passAction(this.n) ? [] : flips(this.state, action);
    this.state = step(this.state, action).next;
    this.last = { by, action, flipped };
    this.history.push(this.last);
    return this.last;
  }

  /** True when the visitor has a disc to take back: the game isn't over and they've placed one. */
  canUndo(): boolean {
    return this.turn() !== "over" && this.undoPoint() !== null;
  }

  /**
   * Take back the visitor's last placed disc and everything after it (the agent's replies and any
   * passes), back to the position where they chose it, so it's their turn again. Returns how many
   * moves were removed. Throws when there's nothing to take back (see canUndo).
   */
  undo(): number {
    const at = this.undoPoint();
    if (at === null || this.turn() === "over") throw new Error("nothing to take back");
    const removed = this.history.length - at;
    this.history.splice(at);
    this.state = initial(this.n);
    for (const m of this.history) this.state = step(this.state, m.action).next;
    this.last = this.history.at(-1) ?? null;
    return removed;
  }

  /** The index of the visitor's last placed disc (not a pass), or null if they haven't placed one. */
  private undoPoint(): number | null {
    for (let i = this.history.length - 1; i >= 0; i--) {
      const m = this.history[i];
      if (m.by === "human" && m.action !== passAction(this.n)) return i;
    }
    return null;
  }

  /** Disc counts for each side. */
  score(): { human: number; agent: number } {
    const { black, white } = discCounts(this.state);
    return this.humanIsBlack ? { human: black, agent: white } : { human: white, agent: black };
  }
}

/** Standard Othello notation: column letter, then row number from the top ("d3"). */
export function squareName(a: number, n: number): string {
  return `${"abcdefgh"[a % n]}${Math.floor(a / n) + 1}`;
}

/** The status line under the board. `thinking`: the agent has been asked for a move. `name`: the
 * agent's name, e.g. "Nash" (it starts every sentence it's in). */
export function statusText(game: Game, thinking = false, name = "The agent"): string {
  const turn = game.turn();
  if (turn === "over") {
    const { human, agent } = game.score();
    if (human > agent) return `You win, ${human}–${agent}.`;
    if (agent > human) return `${name} wins, ${agent}–${human}.`;
    return `It's a draw, ${human}–${agent}.`;
  }
  if (turn === "agent") return thinking ? `${name} is thinking…` : `${name}'s move.`;
  const last = game.last;
  let before = "";
  if (last?.by === "agent") {
    before =
      last.action === passAction(game.n)
        ? `${name} has no legal moves and passes. `
        : `${name} played ${squareName(last.action, game.n)}. `;
  }
  if (game.mustPass()) return `${before}You have no legal moves: you must pass.`;
  return `${before}Your move.`;
}
