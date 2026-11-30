import { describe, expect, it } from "vitest";
import { agentCaption, pct } from "../src/labels";
import type { AgentInfo } from "../src/types";

const agent = (target: string, sampling: string, seed: number) => ({ target, sampling, seed }) as AgentInfo;

describe("labels", () => {
  it("describes an agent's condition in words", () => {
    expect(agentCaption(agent("negamax", "naive", 1))).toBe(
      "Negamax target, trained with naive self-play (always against its latest self). Seed 1.",
    );
    expect(agentCaption(agent("env", "pool", 0))).toBe(
      "Opponent-as-environment target, trained with an opponent pool of its past checkpoints. Seed 0.",
    );
    expect(agentCaption(agent("other", "mix", 3))).toBe("other, trained with mix. Seed 3."); // unknown: as is
  });

  it("rounds to whole percents", () => {
    expect([pct(0.8442), pct(0.8548), pct(0.4955), pct(0), pct(1)]).toEqual(["84%", "85%", "50%", "0%", "100%"]);
  });
});
