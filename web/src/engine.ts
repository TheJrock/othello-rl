/**
 * Port of src/othello_rl/engine.py. Same names, conventions and errors; the parity tests in
 * tests/engine.parity.test.ts replay Python-generated games on every board size (spec §5.4).
 *
 * Representation differs on purpose: an Int8Array of cells (+1 = side to move, -1 = other side,
 * 0 = empty), row-major with index = r * n + c. JS bitwise operators are 32-bit, so a 6×6 bitboard
 * would need BigInt; a cell array is simpler and plenty fast for one game in a browser.
 *
 * Conventions (as in engine.py):
 * - A State is seen from the side to move. `blackToMove` is bookkeeping for display; the rules never
 *   read it.
 * - Actions 0 .. n*n-1 place a disc on that square; action n*n is pass, legal only when no square is
 *   legal and the game is not over.
 * - Board strings: n rows of n characters joined by "\n"; X = side to move, O = other side,
 *   . = empty. fromString ignores whitespace.
 */

export interface State {
  n: number;
  cells: Int8Array;
  blackToMove: boolean;
}

export interface StepResult {
  next: State;
  reward: number; // for the player who just moved; non-zero only when done
  done: boolean;
}

export const SIZES = [4, 6, 8] as const;
export const actionSize = (n: number): number => n * n + 1;
export const passAction = (n: number): number => n * n;

const DIRECTIONS: readonly (readonly [number, number])[] = [
  [0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1],
];

function checkSize(n: number): void {
  if (!(SIZES as readonly number[]).includes(n)) {
    throw new Error(`board size must be one of ${SIZES.join(", ")}, got ${n}`);
  }
}

/** Standard start, Black to move. With c = n / 2: White on (c-1, c-1) and (c, c), Black on
 * (c-1, c) and (c, c-1). */
export function initial(n: number): State {
  checkSize(n);
  const c = n / 2;
  const cells = new Int8Array(n * n);
  cells[(c - 1) * n + c] = 1; // Black, the side to move
  cells[c * n + c - 1] = 1;
  cells[(c - 1) * n + c - 1] = -1;
  cells[c * n + c] = -1;
  return { n, cells, blackToMove: true };
}

export function fromString(text: string, blackToMove = true): State {
  const chars = text.replace(/\s+/g, "");
  const n = Math.round(Math.sqrt(chars.length));
  if (n * n !== chars.length || !(SIZES as readonly number[]).includes(n)) {
    throw new Error(`expected 16, 36 or 64 squares, got ${chars.length}`);
  }
  const cells = new Int8Array(n * n);
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (ch === "X") cells[i] = 1;
    else if (ch === "O") cells[i] = -1;
    else if (ch !== ".") throw new Error(`unexpected character ${JSON.stringify(ch)} in board string`);
  }
  return { n, cells, blackToMove };
}

/** Inverse of fromString: n lines of n characters, no trailing newline. */
export function toString(s: State): string {
  const rows: string[] = [];
  for (let r = 0; r < s.n; r++) {
    let row = "";
    for (let c = 0; c < s.n; c++) {
      const v = s.cells[r * s.n + c];
      row += v === 1 ? "X" : v === -1 ? "O" : ".";
    }
    rows.push(row);
  }
  return rows.join("\n");
}

/** The opponent discs that playing square `a` would flip, for side `me` (+1 = side to move, -1 =
 * the other side). Empty if `a` is not a legal square for that side. */
function flipsFor(s: State, a: number, me: 1 | -1): number[] {
  const { n, cells } = s;
  if (a < 0 || a >= n * n || cells[a] !== 0) return [];
  const r0 = Math.floor(a / n);
  const c0 = a % n;
  const flipped: number[] = [];
  for (const [dr, dc] of DIRECTIONS) {
    const line: number[] = [];
    let r = r0 + dr;
    let c = c0 + dc;
    while (r >= 0 && r < n && c >= 0 && c < n && cells[r * n + c] === -me) {
      line.push(r * n + c);
      r += dr;
      c += dc;
    }
    if (line.length && r >= 0 && r < n && c >= 0 && c < n && cells[r * n + c] === me) flipped.push(...line);
  }
  return flipped;
}

/** The opponent discs flipped by the side to move playing square `a` ([] if `a` is not legal). */
export function flips(s: State, a: number): number[] {
  return flipsFor(s, a, 1);
}

function hasMove(s: State, me: 1 | -1): boolean {
  for (let a = 0; a < s.n * s.n; a++) if (flipsFor(s, a, me).length) return true;
  return false;
}

/** Length n*n + 1; the pass entry is true only when no square is legal and the game is not over.
 * All false for a terminal state. */
export function legalMask(s: State): boolean[] {
  const size = s.n * s.n;
  const mask = new Array<boolean>(size + 1).fill(false);
  let any = false;
  for (let a = 0; a < size; a++) {
    if (flipsFor(s, a, 1).length) mask[a] = any = true;
  }
  if (!any && hasMove(s, -1)) mask[size] = true; // forced pass
  return mask;
}

/** True when neither side has a legal square. */
export function isTerminal(s: State): boolean {
  return !hasMove(s, 1) && !hasMove(s, -1);
}

/** Disc counts by colour, for display. */
export function discCounts(s: State): { black: number; white: number } {
  let mine = 0;
  let theirs = 0;
  for (const v of s.cells) {
    if (v === 1) mine++;
    else if (v === -1) theirs++;
  }
  return s.blackToMove ? { black: mine, white: theirs } : { black: theirs, white: mine };
}

/** For a terminal state: +1 / 0 / -1 for the side to move, by disc count. */
export function outcome(s: State): number {
  let diff = 0;
  for (const v of s.cells) diff += v;
  return Math.sign(diff);
}

/** The same board with the other side to move. */
function swap(s: State): State {
  return { n: s.n, cells: s.cells.map((v) => -v) as Int8Array, blackToMove: !s.blackToMove };
}

/**
 * Apply action `a` (a legal square or pass) and hand the move to the other side. `next` is from the
 * next mover's perspective and may be a forced-pass state; `done` = isTerminal(next); `reward` is for
 * the player who just moved: -outcome(next) if done, else 0. Throws for an illegal action, including
 * a pass while a square is legal or once the game is over.
 */
export function step(s: State, a: number): StepResult {
  const size = s.n * s.n;
  if (a === size) {
    if (hasMove(s, 1)) throw new Error("pass is only legal when no square is");
    const next = swap(s);
    if (!hasMove(next, 1)) throw new Error("the game is over; no action is legal");
    return { next, reward: 0, done: false };
  }
  const f = flips(s, a);
  if (!f.length) throw new Error(`square ${a} is not a legal move`);
  const next = swap(s);
  next.cells[a] = -1; // the mover's disc, now "the other side"
  for (const i of f) next.cells[i] = -1;
  const done = isTerminal(next);
  return { next, reward: done ? -outcome(next) || 0 : 0, done }; // `|| 0`: never -0
}

/** 3 * n * n floats, channel-major: [side to move, other side, legal squares]. Model input. */
export function toPlanes(s: State): Float32Array {
  const size = s.n * s.n;
  const planes = new Float32Array(3 * size);
  const mask = legalMask(s);
  for (let i = 0; i < size; i++) {
    if (s.cells[i] === 1) planes[i] = 1;
    else if (s.cells[i] === -1) planes[size + i] = 1;
    if (mask[i]) planes[2 * size + i] = 1;
  }
  return planes;
}
