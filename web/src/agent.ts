import type { InferenceSession } from "onnxruntime-web";
import { legalMask, type State, toPlanes } from "./engine";

/** A trained snapshot running in the browser with onnxruntime-web (spec §5.2). */
export interface Agent {
  /** Raw Q-values, length n*n + 1, in [-1, 1], for the side to move. Masking happens in chooseMove. */
  qValues(s: State): Promise<Float32Array>;
  /** Greedy masked argmax; exact ties broken at random (spec §5.2). Pass when it's the only action. */
  chooseMove(s: State): Promise<number>;
}

type Ort = typeof import("onnxruntime-web/wasm");
let ortPromise: Promise<Ort> | null = null;

/**
 * onnxruntime-web, loaded on first use: the CPU (WebAssembly) build only, 77 KB of JS. Its 15 MB
 * .wasm binary (~4 MB compressed) comes from jsDelivr, pinned to the installed version, so the site
 * doesn't host it. One thread: GitHub Pages can't send the headers multithreading needs, and the
 * nets are small (one forward pass is about a millisecond).
 */
function loadOrt(): Promise<Ort> {
  ortPromise ??= import("onnxruntime-web/wasm").then((ort) => {
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
    ort.env.wasm.numThreads = 1;
    return ort;
  });
  return ortPromise;
}

const sessions = new Map<string, Promise<Agent>>();

/** The snapshot at `modelUrl`, loaded once and cached, so switching back to it is instant. */
export function loadAgent(modelUrl: string): Promise<Agent> {
  let agent = sessions.get(modelUrl);
  if (!agent) {
    agent = createAgent(modelUrl);
    agent.catch(() => sessions.delete(modelUrl)); // let a failed load (e.g. offline) be retried
    sessions.set(modelUrl, agent);
  }
  return agent;
}

async function createAgent(modelUrl: string): Promise<Agent> {
  const ort = await loadOrt();
  const session: InferenceSession = await ort.InferenceSession.create(modelUrl);
  const qValues = async (s: State): Promise<Float32Array> => {
    const input = new ort.Tensor("float32", toPlanes(s), [1, 3, s.n, s.n]);
    const { q } = await session.run({ planes: input });
    return q.data as Float32Array;
  };
  return {
    qValues,
    async chooseMove(s: State): Promise<number> {
      const mask = legalMask(s);
      const legal = mask.flatMap((ok, a) => (ok ? [a] : []));
      if (legal.length === 0) throw new Error("no legal action: the game is over");
      if (legal.length === 1) return legal[0]; // includes a forced pass: no need to ask the net
      return greedy(await qValues(s), legal, Math.random);
    },
  };
}

/** The legal action with the highest Q, a uniformly random one among exact ties. */
export function greedy(q: ArrayLike<number>, legal: number[], random: () => number): number {
  let best = -Infinity;
  let ties: number[] = [];
  for (const a of legal) {
    if (q[a] > best) {
      best = q[a];
      ties = [a];
    } else if (q[a] === best) {
      ties.push(a);
    }
  }
  return ties[Math.floor(random() * ties.length)];
}
