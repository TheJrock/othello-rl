import { defaultClientConditions } from "vite";
import { defineConfig } from "vitest/config";

// Served from the root of its own subdomain, https://othello.johnnygoodlad.dev/ (spec §5.5), so the
// base path is "/". It would only be "/othello-rl/" if the site were served from a repo subpath.
export default defineConfig({
  base: "/",
  resolve: {
    // onnxruntime-web's build that leaves its .wasm runtime out of the bundle: agent.ts loads it from
    // jsDelivr (spec §5.2), so the site doesn't ship 15 MB it never uses.
    conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions],
  },
  test: {
    include: ["tests/**/*.test.ts"],
  },
});
