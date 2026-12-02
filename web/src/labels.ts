// Visitor-facing words for the project's conditions (spec §3 D1, D2), shared by the play view and
// the About section.

import type { AgentInfo } from "./types";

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
