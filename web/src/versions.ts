// The two versions of each agent (spec §5.6): the class project's Original, with its training-stage
// ladder, and the Learning version that keeps training nightly on its own and visitors' games.

import type { AgentInfo, Snapshot } from "./types";

export type Version = "original" | "learning";

export const LEARNING = "learning"; // the Learning version's snapshot id, as games record it

/** The original's final net: the top of its training-stage ladder. */
export function finalSnapshot(agent: AgentInfo): Snapshot {
  return agent.snapshots.find((s) => s.id === "final") ?? agent.snapshots[agent.snapshots.length - 1];
}

/**
 * The Learning version as a snapshot the play view can load and record: the published nightly net,
 * or, until one has passed its gate, the original's final net under the Learning id (so a visitor's
 * game says which version they chose, and its model says which net actually played).
 */
export function learningSnapshot(agent: AgentInfo): Snapshot {
  const final = finalSnapshot(agent);
  const l = agent.learning;
  if (!l) return { ...final, id: LEARNING, label: "Learning" };
  return {
    id: LEARNING,
    label: "Learning",
    games: l.games,
    model: l.model,
    score_vs_random: null,
    score_vs_positional: l.score_vs_positional,
  };
}
