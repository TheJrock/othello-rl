import { describe, expect, it } from "vitest";
import { previewText } from "../src/labels";
import { clickLegal } from "../src/preview";

describe("move preview", () => {
  it("plays at once with the preview off", () => {
    expect(clickLegal(false, null, 19)).toBe("play");
    expect(clickLegal(false, 26, 19)).toBe("play");
  });

  it("previews first, plays on a second click of the same square, and moves to another square", () => {
    expect(clickLegal(true, null, 19)).toBe("preview");
    expect(clickLegal(true, 19, 19)).toBe("play");
    expect(clickLegal(true, 19, 26)).toBe("preview");
  });

  it("names the square and how many discs it flips", () => {
    const text = previewText("d3", 3);
    expect(text).toContain("d3");
    expect(text).toMatch(/\b3\b/);
    expect(previewText("d3", 1)).not.toBe(previewText("d3", 2).replace("2", "1")); // singular, not "1 discs"
  });
});
