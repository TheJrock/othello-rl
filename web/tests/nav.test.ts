import { describe, expect, it } from "vitest";
import { overlaps, topicId } from "../src/ui/nav";

describe("nav", () => {
  it("gives each heading a distinct, URL-safe id", () => {
    const headings = ["The game as a learning problem", "Training", "The two targets", "Why the board shows ranks, not percentages"];
    const ids = headings.map(topicId);
    expect(new Set(ids).size).toBe(headings.length);
    for (const id of ids) expect(id).toMatch(/^nerd-[a-z0-9]+(-[a-z0-9]+)*$/);
  });

  it("tells when the menu button is over the game, with a margin", () => {
    // The ☰ button (top right of a 390 px phone) and the game scrolled to three places.
    const button = { top: 15, right: 375, bottom: 65, left: 325 };
    const game = (top: number) => ({ top, right: 374, bottom: top + 500, left: 16 });
    expect(overlaps(button, game(40))).toBe(true); // the scores under it
    expect(overlaps(button, game(-400))).toBe(true); // the board's bottom rows under it
    expect(overlaps(button, game(200))).toBe(false); // the heading under it, the game below
    expect(overlaps(button, game(70))).toBe(false); // 5 px clear...
    expect(overlaps(button, game(70), 8)).toBe(true); // ...but inside the margin
    expect(overlaps(button, game(-485))).toBe(false); // touching edges don't count
    expect(overlaps(button, { top: 0, right: 300, bottom: 900, left: 0 })).toBe(false); // beside it
  });
});
