// Data contracts between the Python exporter (src/othello_rl/export.py) and the demo (spec §5.2).

export interface Snapshot {
  id: string; // "untrained" | "early" | "mid" | "final", or "learning" (versions.ts)
  label: string;
  games: number;
  model: string; // path relative to the site base, e.g. "models/a/final.onnx"
  score_vs_random: number | null; // null for a Learning version: the nightly evals don't measure it
  score_vs_positional: number;
}

// The agent's Learning version (spec §5.6): the newest nightly fine-tuned net that passed its gate,
// written by `make publish` (src/othello_rl/publish.py).
export interface Learning {
  model: string; // e.g. "models/a/ft-0003.onnx"
  night: number;
  updated: string; // the night's date, e.g. "2026-12-05"
  games: number; // all its self-play games: the original's plus the nights'
  score_vs_original: number; // against the original's final net, on the test set (publish.testing_match)
  score_vs_positional: number;
}

// How the agent's final net's own estimates compare with its results against itself
// (evaluate.value_calibration): (Q + 1) / 2 of the moves it chose over the first third of the game.
export interface Calibration {
  black_estimate: number;
  white_estimate: number;
  black_score: number; // Black's actual score in the same games
  games: number;
}

// One exported run (spec §5.1 item 4): "a" for the A target (env), "n" for the N target (negamax).
export interface AgentInfo {
  id: string;
  label: string; // "August"
  target: string; // "env" | "negamax"
  sampling: string; // "naive" | "pool"
  condition: string; // e.g. "env-pool"
  seed: number;
  run: string; // e.g. "e6-8x8/env-pool/seed0"
  games: number; // the run's training budget
  snapshots: Snapshot[]; // the opponent ladder
  curves: string; // e.g. "data/a/curves.json"
  heatmaps: string;
  calibration: Calibration;
  learning: Learning | null; // null until a nightly version passes; Learning then plays the original
}

export interface Manifest {
  board_size: number;
  default_agent: string; // the id selected on load
  agents: AgentInfo[]; // in picker order
  teaching_positions: string[];
}

// web/public/data/<agent>/curves.json: one value per eval point, null where it lacks the metric
export interface Curves {
  games: number[];
  score_random: (number | null)[];
  score_greedy: (number | null)[];
  score_positional: (number | null)[];
  score_selfplay: (number | null)[];
}

// web/public/data/<agent>/heatmaps.json
export interface Heatmaps {
  checkpoints: number[];
  positions: {
    id: string;
    board: string;
    black_to_move: boolean;
    note: string;
    legal: number[];
    q: number[][]; // [checkpoint][legal move]
  }[];
}

// web/tests/fixtures/engine.json
export interface EngineFixturePly {
  board: string;
  black_to_move: boolean;
  legal: number[];
  action: number;
  next_board: string;
  next_black_to_move: boolean;
  reward: number;
  done: boolean;
}

export interface EngineFixtureGame {
  n: number;
  plies: EngineFixturePly[];
}

// web/tests/fixtures/model-<agent>.json
export interface ModelFixture {
  n: number;
  model: string;
  cases: { board: string; black_to_move: boolean; planes: number[]; q: number[] }[];
}
