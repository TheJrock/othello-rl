import { describe, expect, it } from "vitest";
import { shortDate, versionCaption } from "../src/labels";
import type { AgentInfo, Learning, Snapshot } from "../src/types";
import { finalSnapshot, LEARNING, learningSnapshot } from "../src/versions";

// The Original/Learning versions (spec §5.6). Captions are checked for what they must get right, not
// their wording.

const snap = (id: string, games: number): Snapshot => ({
  id,
  label: id,
  games,
  model: `models/a/${id}.onnx`,
  score_vs_random: 0.9,
  score_vs_positional: 0.8,
});

const agent = (learning: Learning | null) =>
  ({ id: "a", label: "August", snapshots: [snap("untrained", 0), snap("final", 1_000_000)], learning }) as AgentInfo;

const published: Learning = {
  model: "models/a/ft-0003.onnx",
  night: 3,
  updated: "2026-12-05",
  games: 1_400_000,
  score_vs_original: 0.58,
  score_vs_positional: 0.91,
};

describe("versions", () => {
  it("plays the original's final net as Learning until a nightly version is published", () => {
    const s = learningSnapshot(agent(null));
    expect(s.id).toBe(LEARNING); // the record says the visitor chose Learning…
    expect(s.model).toBe(finalSnapshot(agent(null)).model); // …and which net actually played
    expect(s.games).toBe(1_000_000);
  });

  it("plays the published net once there is one", () => {
    const s = learningSnapshot(agent(published));
    expect(s).toMatchObject({ id: LEARNING, model: published.model, games: published.games });
    expect(s.score_vs_positional).toBe(published.score_vs_positional);
  });

  it("captions each version and state differently, with the update's date", () => {
    const captions = [
      versionCaption(agent(null), "original"),
      versionCaption(agent(null), "learning"),
      versionCaption(agent(published), "learning"),
    ];
    expect(new Set(captions).size).toBe(3);
    for (const c of captions) expect(c).toContain("August"); // names the agent that's selected
    expect(versionCaption({ ...agent(null), label: "Nash" }, "learning")).toContain("Nash");
    expect(captions[2]).toContain(shortDate(published.updated));
    expect(captions[2]).toContain("0.58"); // the published version's score against the original
    expect(versionCaption(agent(published), "original")).toBe(captions[0]); // the original never changes
  });

  it("formats an update's date without shifting it a day in any time zone", () => {
    expect(shortDate("2026-12-05")).toMatch(/\b5\b/);
    expect(shortDate("2026-12-31")).toMatch(/\b31\b/);
    expect(shortDate("2027-01-01")).toMatch(/\b1\b/);
  });
});
