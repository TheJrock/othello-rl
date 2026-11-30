import "./style.css";
import type { Manifest } from "./types";
import { mountPlayView } from "./ui/play";

// Views: play (ui/play.ts) now; "Watch it learn" (ui/learn.ts) to come (spec §5.1, timeline Dec 5).
// Demo data lives under `${BASE_URL}data/`, written by scripts/export_demo.py.

const CONDITIONS: Record<string, string> = {
  "env-naive": "the opponent-as-environment target with naive self-play (always against its latest self)",
  "env-pool": "the opponent-as-environment target with an opponent pool of its past checkpoints",
  "negamax-naive": "the negamax target with naive self-play (always against its latest self)",
  "negamax-pool": "the negamax target with an opponent pool of its past checkpoints",
};

function fill(name: string, text: string): void {
  for (const el of document.querySelectorAll<HTMLElement>(`[data-fill="${name}"]`)) el.textContent = text;
}

async function main(): Promise<void> {
  const base = import.meta.env.BASE_URL;
  const view = document.querySelector<HTMLElement>("#play-view")!;
  try {
    const response = await fetch(`${base}data/manifest.json`);
    if (!response.ok) throw new Error(`manifest.json: HTTP ${response.status}`);
    const manifest: Manifest = await response.json();
    const n = manifest.board_size;
    fill("board", `${n}×${n}`);
    fill("squares", String(n * n));
    fill("games", manifest.games.toLocaleString("en-US"));
    fill("run", `seed ${manifest.seed}`);
    fill("condition", CONDITIONS[manifest.condition] ?? manifest.condition);
    mountPlayView(view, manifest, base);
  } catch (e) {
    console.error(e);
    view.innerHTML = `<p class="status">The demo data didn't load. Try reloading the page.</p>`;
  }
}

void main();
