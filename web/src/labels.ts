// Visitor-facing words for the project's conditions (spec §3 D1, D2), shared by the play view and
// the About section.

import type { AgentInfo } from "./types";
import { finalSnapshot, type Version } from "./versions";

export const TARGETS: Record<string, string> = {
  env: "Opponent-as-environment target",
  negamax: "Negamax target",
};

export const SAMPLING: Record<string, string> = {
  naive: "naive self-play against its latest self",
  pool: "a self-play pool of past checkpoints",
};

/** The caption under the agent picker, e.g. "Negamax target, trained with naive self-play (always
 * against its latest self). Seed 1." */
export function agentCaption(a: AgentInfo): string {
  const target = TARGETS[a.target] ?? a.target;
  const sampling = SAMPLING[a.sampling] ?? a.sampling;
  return `${target}, trained with ${sampling}.`;
}

export const pct = (x: number): string => `${Math.round(x * 100)}%`;

// The agents' pronouns, by id. Their names are AGENT_LABELS in src/othello_rl/export.py (they reach
// the page through the manifest); an agent with no entry here is "they".
export const PRONOUNS: Record<string, string> = { a: "she", n: "he" };

const pronoun = (a: AgentInfo): string => PRONOUNS[a.id] ?? "they";

/** The "What … is thinking" toggle in the play panel, in the selected agent's name and pronoun. */
export function overlayText(a: AgentInfo): { legend: string; label: string; caption: string } {
  const p = pronoun(a);
  const rates = p === "they" ? "rate" : "rates";
  return {
    legend: `What ${a.label} is thinking`,
    label: `Show the moves ${a.label} would pick`,
    caption: `The circled move is what ${p} would play in your place. Moves ${p} ${rates} almost equally share a number.`,
  };
}

/** "Dec 5" from "2026-12-05", the same date in every time zone. */
export function shortDate(iso: string): string {
  return new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
}

/** The caption under the version picker (spec §5.6), naming the agent that's selected. */
export function versionCaption(a: AgentInfo, version: Version): string {
  if (version === "original") {
    return `${a.label}, trained for the class project with just ${finalSnapshot(a).games.toLocaleString("en-US")} games.`;
  }
  const l = a.learning;
  if (!l) {
    return `${a.label} keeps training overnight, including visitors' games, and is updated only when a new version beats the current one. No update has passed yet, so for now Learning plays the same as the Original.`;
  }
  return `${a.label} keeps training overnight, including visitors' games. Updated ${shortDate(l.updated)}, when a new version beat the one before it. This version scores ${pct(l.score_vs_original)} against the Original.`;
}

/** The status line while a move is previewed, e.g. "Previewing d3: it flips 1 disc. Click d3 again
 * to play it, or anywhere else to cancel." */
export function previewText(square: string, flips: number): string {
  return `Previewing ${square}: it flips ${flips} disc${flips === 1 ? "" : "s"}. Click ${square} again to play it, or anywhere else to cancel.`;
}
