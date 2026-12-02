import { describe, expect, it } from "vitest";
import { topicId } from "../src/ui/nav";

describe("nav", () => {
  it("gives each heading a distinct, URL-safe id", () => {
    const headings = ["The game as a learning problem", "Training", "The two targets", "Why the board shows ranks, not percentages"];
    const ids = headings.map(topicId);
    expect(new Set(ids).size).toBe(headings.length);
    for (const id of ids) expect(id).toMatch(/^nerd-[a-z0-9]+(-[a-z0-9]+)*$/);
  });
});
