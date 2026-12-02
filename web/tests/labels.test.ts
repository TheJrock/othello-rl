import { describe, expect, it } from "vitest";
import { agentCaption, overlayText, PRONOUNS, pct, SAMPLING, TARGETS } from "../src/labels";
import type { AgentInfo } from "../src/types";

const agent = (target: string, sampling: string, seed: number) => ({ target, sampling, seed }) as AgentInfo;

// These check that each agent is described by its own condition, not the exact wording, which can
// change freely in labels.ts.
describe("labels", () => {
  it("describes each agent by its own target and sampling", () => {
    for (const target of Object.keys(TARGETS)) {
      for (const sampling of Object.keys(SAMPLING)) {
        const caption = agentCaption(agent(target, sampling, 1));
        expect(caption).toContain(TARGETS[target]);
        expect(caption).toContain(SAMPLING[sampling]);
        for (const other of Object.keys(TARGETS)) if (other !== target) expect(caption).not.toContain(TARGETS[other]);
        for (const other of Object.keys(SAMPLING)) if (other !== sampling) expect(caption).not.toContain(SAMPLING[other]);
      }
    }
  });

  it("shows an unknown condition as it is", () => {
    const caption = agentCaption(agent("other", "mix", 3));
    expect(caption).toContain("other");
    expect(caption).toContain("mix");
  });

  it("words the thinking toggle for the selected agent, with its own pronoun", () => {
    for (const [id, label] of [["a", "August"], ["n", "Nash"]]) {
      const text = overlayText({ id, label } as AgentInfo);
      expect(text.legend).toContain(label);
      expect(text.label).toContain(label);
      for (const [other, p] of Object.entries(PRONOUNS)) {
        if (other !== id && p !== PRONOUNS[id]) expect(text.caption).not.toMatch(new RegExp(`\\b${p}\\b`, "i"));
      }
    }
    const unknown = overlayText({ id: "x", label: "Xavier" } as AgentInfo).caption;
    for (const p of Object.values(PRONOUNS)) expect(unknown).not.toMatch(new RegExp(`\\b${p}\\b`, "i"));
  });

  it("rounds to whole percents", () => {
    expect([pct(0.8442), pct(0.8548), pct(0.4955), pct(0), pct(1)]).toEqual(["84%", "85%", "50%", "0%", "100%"]);
  });
});
