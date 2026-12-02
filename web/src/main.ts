import "./style.css";
import { pct } from "./labels";
import type { Recording } from "./record";
import type { Manifest } from "./types";
import { mountNav } from "./ui/nav";
import { mountPlayView } from "./ui/play";

// Views: play (ui/play.ts) now; "Watch it learn" (ui/learn.ts) to come (spec §5.1, timeline Dec 5).
// Demo data lives under `${BASE_URL}data/`, written by scripts/export_demo.py.

function fill(name: string, text: string): void {
  for (const el of document.querySelectorAll<HTMLElement>(`[data-fill="${name}"]`)) el.textContent = text;
}

/** The page text that comes from the export: board size, budget, and each agent's calibration
 * numbers (`<id>-black`, `<id>-white`, `<id>-score`). Text about an agent that wasn't exported
 * (`data-agent="<id>"`) is hidden. */
function fillPage(manifest: Manifest): void {
  const n = manifest.board_size;
  fill("board", `${n}×${n}`);
  fill("squares", String(n * n));
  fill("games", Math.max(...manifest.agents.map((a) => a.games)).toLocaleString("en-US"));
  for (const a of manifest.agents) {
    fill(`${a.id}-black`, pct(a.calibration.black_estimate));
    fill(`${a.id}-white`, pct(a.calibration.white_estimate));
    fill(`${a.id}-score`, pct(a.calibration.black_score));
  }
  const ids = new Set(manifest.agents.map((a) => a.id));
  for (const el of document.querySelectorAll<HTMLElement>("[data-agent]")) el.hidden = !ids.has(el.dataset.agent!);
}

/** Recording visitors' games (spec §5.6) is on only in builds given a collector URL. */
function recordingConfig(): Recording | undefined {
  const url = import.meta.env.VITE_GAMES_URL;
  const recording = url ? { url, site: (import.meta.env.VITE_COMMIT || "dev").toLowerCase() } : undefined;
  for (const el of document.querySelectorAll<HTMLElement>("[data-recording]")) el.hidden = !recording;
  return recording;
}

async function main(): Promise<void> {
  mountNav(); // first, so the menu works even if the demo data doesn't load
  const base = import.meta.env.BASE_URL;
  const view = document.querySelector<HTMLElement>("#play-view")!;
  try {
    const response = await fetch(`${base}data/manifest.json`);
    if (!response.ok) throw new Error(`manifest.json: HTTP ${response.status}`);
    const manifest: Manifest = await response.json();
    fillPage(manifest);
    mountPlayView(view, manifest, base, recordingConfig());
  } catch (e) {
    console.error(e);
    view.innerHTML = `<p class="status">The demo data didn't load. Try reloading the page.</p>`;
  }
}

void main();
