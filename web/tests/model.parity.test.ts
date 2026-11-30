import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import * as E from "../src/engine";
import type { ModelFixture } from "../src/types";

// Written by scripts/export_demo.py (export.write_model_fixtures) with PyTorch's Q-values for the
// exported final snapshot. Skipped until it exists.
const path = fileURLToPath(new URL("./fixtures/model.json", import.meta.url));
const fixture: ModelFixture | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

describe.skipIf(!fixture)("model parity with PyTorch (spec §5.4)", () => {
  it("builds the same input planes as engine.to_planes", () => {
    for (const c of fixture!.cases) {
      expect(Array.from(E.toPlanes(E.fromString(c.board, c.black_to_move)))).toEqual(c.planes);
    }
  });

  it("gets the same Q-values from onnxruntime-web, within 1e-4", async () => {
    // The same runtime and the same .onnx file the browser loads, here on its WebAssembly backend.
    const model = fileURLToPath(new URL(`../public/${fixture!.model}`, import.meta.url));
    const session = await ort.InferenceSession.create(readFileSync(model));
    const n = fixture!.n;
    const cases = fixture!.cases;
    const planes = new Float32Array(cases.length * 3 * n * n);
    cases.forEach((c, i) => planes.set(E.toPlanes(E.fromString(c.board, c.black_to_move)), i * 3 * n * n));
    const { q } = await session.run({ planes: new ort.Tensor("float32", planes, [cases.length, 3, n, n]) });
    expect(q.dims).toEqual([cases.length, n * n + 1]);
    const got = q.data as Float32Array;
    let worst = 0;
    cases.forEach((c, i) => c.q.forEach((want, a) => (worst = Math.max(worst, Math.abs(got[i * (n * n + 1) + a] - want)))));
    expect(worst).toBeLessThan(1e-4);
  });
});
