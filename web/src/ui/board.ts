import type { State } from "../engine";
import { squareName } from "../game";

export interface BoardOptions {
  /** Squares the visitor may tap, usually Game.humanSquares(). */
  clickable: number[];
  /** The visitor's colour, for the hover preview of a move. */
  humanColor: "black" | "white";
  /** Optional ranks for the visitor's legal squares, from rankMoves: 1 is the agent's top choice. */
  ranks?: Map<number, number>;
  lastMove?: number;
  /** Animate this move: the placed disc pops in, the flipped ones turn over. Pass it only on the
   * render right after the move, so later renders don't replay it. */
  animate?: { placed: number; flipped: number[] };
  onMove?: (action: number) => void;
}

const SVG = "http://www.w3.org/2000/svg";
const CHOICE = ["", "top", "second", "third"]; // for the screen-reader label of a ranked square
const CELL = 100;
const GUTTER = 44; // top and left: room for the coordinates
const EDGE = 22; // bottom and right: just the frame

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  parent?: Element,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

function gradient(defs: SVGDefsElement, id: string, inner: string, outer: string): void {
  const g = el("radialGradient", { id, cx: "38%", cy: "32%", r: "75%" }, defs);
  el("stop", { offset: "0%", "stop-color": inner }, g);
  el("stop", { offset: "100%", "stop-color": outer }, g);
}

/** Draw the board as SVG into `container` (replacing what was there). It scales to the container's
 * width; at 360 px wide (spec §5.5) an 8×8 square is ~40 px, about a fingertip. */
export function renderBoard(container: HTMLElement, s: State, opts: BoardOptions): void {
  const { n } = s;
  const size = GUTTER + n * CELL + EDGE;
  const svg = el("svg", { viewBox: `0 0 ${size} ${size}`, class: "board", role: "group", "aria-label": `${n}×${n} Othello board` });
  const defs = el("defs", {}, svg);
  gradient(defs, "disc-black", "#4a4744", "#0a0908");
  gradient(defs, "disc-white", "#ffffff", "#cfd2d0");

  el("rect", { class: "frame", x: 0, y: 0, width: size, height: size, rx: 22 }, svg);
  el("rect", { class: "surface", x: GUTTER, y: GUTTER, width: n * CELL, height: n * CELL }, svg);
  for (let i = 0; i <= n; i++) {
    const p = GUTTER + i * CELL;
    el("line", { class: "grid", x1: p, y1: GUTTER, x2: p, y2: GUTTER + n * CELL }, svg);
    el("line", { class: "grid", x1: GUTTER, y1: p, x2: GUTTER + n * CELL, y2: p }, svg);
  }
  if (n === 8) {
    for (const [r, c] of [[2, 2], [2, 6], [6, 2], [6, 6]]) {
      el("circle", { class: "star", cx: GUTTER + c * CELL, cy: GUTTER + r * CELL, r: 7 }, svg);
    }
  }
  for (let i = 0; i < n; i++) {
    const mid = GUTTER + (i + 0.5) * CELL;
    el("text", { class: "coord", x: mid, y: GUTTER / 2 }, svg).textContent = "abcdefgh"[i];
    el("text", { class: "coord", x: GUTTER / 2, y: mid }, svg).textContent = String(i + 1);
  }

  const clickable = new Set(opts.clickable);
  const flipped = new Set(opts.animate?.flipped ?? []);
  const sideToMove = s.blackToMove ? "black" : "white";
  const other = s.blackToMove ? "white" : "black";

  for (let a = 0; a < n * n; a++) {
    const x = GUTTER + (a % n) * CELL;
    const y = GUTTER + Math.floor(a / n) * CELL;
    const cx = x + CELL / 2;
    const cy = y + CELL / 2;
    const cell = el("g", { class: "cell" }, svg);
    const v = s.cells[a];
    if (v !== 0) {
      const color = v === 1 ? sideToMove : other;
      const anim = opts.animate?.placed === a ? " placed" : flipped.has(a) ? " flipped" : "";
      el("circle", { class: `disc ${color}${anim}`, cx, cy, r: 40, fill: `url(#disc-${color})` }, cell);
      if (opts.lastMove === a) el("circle", { class: "last", cx, cy, r: 8 }, cell);
    } else if (clickable.has(a)) {
      cell.classList.add("legal");
      const rank = opts.ranks?.get(a);
      el("circle", { class: `preview ${opts.humanColor}`, cx, cy, r: 40, fill: `url(#disc-${opts.humanColor})` }, cell);
      if (rank === undefined) {
        el("circle", { class: "hint", cx, cy, r: 11 }, cell);
      } else {
        if (rank === 1) el("circle", { class: "rank-ring", cx, cy, r: 36 }, cell);
        el("text", { class: `rank${rank === 1 ? " top" : ""}`, x: cx, y: cy }, cell).textContent = String(rank);
      }
      const hit = el("rect", { class: "hit", x, y, width: CELL, height: CELL }, cell);
      const label = rank === undefined ? `Play ${squareName(a, n)}` : `Play ${squareName(a, n)}, the agent's ${CHOICE[rank] ?? `number ${rank}`} choice`;
      cell.setAttribute("role", "button");
      cell.setAttribute("tabindex", "0");
      cell.setAttribute("aria-label", label);
      hit.addEventListener("click", () => opts.onMove?.(a));
      cell.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          opts.onMove?.(a);
        }
      });
    }
  }
  container.replaceChildren(svg);
}
