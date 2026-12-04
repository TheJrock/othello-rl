import { type Agent, greedy, loadAgent, rankMoves } from "../agent";
import { flips, passAction } from "../engine";
import { Game, type Move, squareName, statusText } from "../game";
import { agentCaption, overlayText, pct, previewText, versionCaption } from "../labels";
import {
  buildRecord,
  type Recording,
  recordUndo,
  rememberSaving,
  savingAllowed,
  sendKey,
  sendRecord,
  uuid,
  worthSending,
} from "../record";
import type { AgentInfo, Manifest, Snapshot } from "../types";
import { finalSnapshot, learningSnapshot, type Version } from "../versions";
import { clickLegal } from "../preview";
import { renderBoard } from "./board";

const AGENT_DELAY_MS = 400; // spec §5.2: the agent "thinks" at least this long, so its move is visible

function snapshotCaption(s: Snapshot): string {
  if (s.games === 0) return "Random weights, before any training.";
  return `Trained for ${s.games.toLocaleString("en-US")} games. Scores ${pct(s.score_vs_positional)} against a positional heuristic.`;
}

/**
 * The play view (spec §5.1 items 1, 2 and 4): pick an agent (A or N), its version (the Original,
 * with a stage of its training, or the Learning version that keeps training nightly, spec §5.6) and
 * a colour, play, and optionally see how the agent ranks your legal moves (1 = the move it would play
 * in your place). Ranks, not numbers: its Q-values aren't win chances (spec §5.3). Changing the
 * agent, version, stage or colour starts a new game; switching agents keeps the version and stage.
 *
 * With `recording`, each game the visitor moved in is sent when it ends or is abandoned (a new game,
 * or the page closing), and whenever the tab is hidden mid-game, unless they turn "Save my games"
 * off (spec §5.6, record.ts).
 */
export function mountPlayView(root: HTMLElement, manifest: Manifest, baseUrl: string, recording?: Recording): void {
  const n = manifest.board_size;
  const agents = manifest.agents;
  let info: AgentInfo = agents.find((a) => a.id === manifest.default_agent) ?? agents[0];
  let version: Version = "original";
  let stage: Snapshot = finalSnapshot(info); // the Original's training stage, kept while Learning is chosen
  let snapshot: Snapshot = stage; // the net being played: `stage`, or the Learning version
  const choose = (): void => {
    snapshot = version === "learning" ? learningSnapshot(info) : stage;
  };
  root.innerHTML = `
    <div class="play">
      <div class="play-board">
        <div class="scorebar" aria-live="off">
          <span class="score" data-side="human"><span class="chip"></span><span class="who">You</span><b>2</b></span>
          <span class="score" data-side="agent"><span class="chip"></span><span class="who">Agent</span><b>2</b></span>
        </div>
        <div class="board-wrap"></div>
        <div class="play-turn">
          <p class="status" role="status" aria-live="polite"></p>
          <div class="status-actions">
            <button type="button" class="btn btn-light" data-action="undo" hidden>Undo</button>
            <button type="button" class="btn btn-primary" data-action="pass" hidden>Pass</button>
            <button type="button" class="btn btn-primary" data-action="again" hidden>Play again</button>
          </div>
        </div>
      </div>
      <aside class="play-controls card">
        <fieldset data-group="agent-field" ${agents.length < 2 ? "hidden" : ""}>
          <legend>Agent</legend>
          <div class="segmented" data-group="agent">
            ${agents
              .map(
                (a) => `<label><input type="radio" name="agent" value="${a.id}" ${a.id === info.id ? "checked" : ""}><span>${a.label}</span></label>`,
              )
              .join("")}
          </div>
          <p class="caption" data-caption="agent"></p>
        </fieldset>
        <fieldset>
          <legend>Version</legend>
          <div class="segmented" data-group="version">
            <label><input type="radio" name="version" value="original" checked><span>Original</span></label>
            <label><input type="radio" name="version" value="learning"><span>Learning</span></label>
          </div>
          <p class="caption" data-caption="version"></p>
        </fieldset>
        <fieldset data-group="stage-field">
          <legend>Training stage</legend>
          <div class="segmented" data-group="snapshot"></div>
          <p class="caption" data-caption="snapshot"></p>
        </fieldset>
        <fieldset>
          <legend>You play</legend>
          <div class="segmented" data-group="color">
            <label><input type="radio" name="color" value="black" checked><span>Black</span></label>
            <label><input type="radio" name="color" value="white"><span>White</span></label>
          </div>
          <p class="caption">Black moves first.</p>
        </fieldset>
        <fieldset>
          <legend>Legal moves</legend>
          <label class="toggle"><input type="checkbox" data-action="legal" checked><span>Show legal moves</span></label>
        </fieldset>
        <fieldset>
          <legend>Move preview</legend>
          <label class="toggle"><input type="checkbox" data-action="preview"><span>Confirm moves</span></label>
          <p class="caption">One click to check the move, a second to play it.</p>
        </fieldset>
        <fieldset>
          <legend data-text="overlay-legend">${overlayText(info).legend}</legend>
          <label class="toggle"><input type="checkbox" data-action="overlay"><span data-text="overlay-label">${overlayText(info).label}</span></label>
          <p class="caption" data-text="overlay-caption">${overlayText(info).caption}</p>
        </fieldset>
        <fieldset ${recording ? "" : "hidden"}>
          <legend>Your games</legend>
          <label class="toggle"><input type="checkbox" data-action="save" ${savingAllowed() ? "checked" : ""}><span>Let the agents learn from my games</span></label>
          <p class="caption">With this on, your games will be used to train the Learning versions. No personal information is collected.</p>
        </fieldset>
        <button type="button" class="btn btn-dark btn-block" data-action="new">New game</button>
      </aside>
    </div>`;

  const q = <T extends Element>(sel: string): T => root.querySelector<T>(sel)!;
  const gameEl = q<HTMLElement>(".play-board");
  const boardEl = q<HTMLElement>(".board-wrap");
  const statusEl = q<HTMLElement>(".status");
  const passBtn = q<HTMLButtonElement>('[data-action="pass"]');
  const undoBtn = q<HTMLButtonElement>('[data-action="undo"]');
  const againBtn = q<HTMLButtonElement>('[data-action="again"]');
  const overlayBox = q<HTMLInputElement>('[data-action="overlay"]');
  const legalBox = q<HTMLInputElement>('[data-action="legal"]');
  const previewBox = q<HTMLInputElement>('[data-action="preview"]');
  const saveBox = q<HTMLInputElement>('[data-action="save"]');
  const ladderEl = q<HTMLElement>('[data-group="snapshot"]');
  const agentCaptionEl = q<HTMLElement>('[data-caption="agent"]');
  const overlayEls = {
    legend: q<HTMLElement>('[data-text="overlay-legend"]'),
    label: q<HTMLElement>('[data-text="overlay-label"]'),
    caption: q<HTMLElement>('[data-text="overlay-caption"]'),
  };
  const snapshotCaptionEl = q<HTMLElement>('[data-caption="snapshot"]');
  const versionCaptionEl = q<HTMLElement>('[data-caption="version"]');
  const stageField = q<HTMLElement>('[data-group="stage-field"]');

  let game = new Game(n, true);
  let generation = 0; // bumped by every new game and every undo, so a stale agent reply is dropped
  let thinking = false;
  let loading = false;
  let error: string | null = null;
  let notice: string | null = null; // "You can't play d3…", until the visitor taps elsewhere or moves
  let overlay: { state: Game["state"]; ranks: Map<number, number>; pick: number } | null = null;
  // The move being previewed (move preview on), for the position it was made in.
  let preview: { state: Game["state"]; action: number; flipped: number[] } | null = null;
  const previewed = () => (previewBox.checked && preview?.state === game.state ? preview : null);

  // The current game's record: who it's against is fixed when the game starts, because changing
  // the agent or stage updates `info`/`snapshot` before the old game is reported.
  const session = uuid();
  const freshRecord = () => ({
    id: uuid(),
    agent: info,
    snapshot,
    hints: new Set<number>(),
    legalHidden: new Set<number>(),
    undos: 0,
    sent: "", // sendKey at the last send
  });
  let played = freshRecord();

  /**
   * Send the current game if the visitor has moved in it, saving is on, and it has changed since the
   * last send (moves played or taken back). A game can go more than once (the tab hidden mid-game,
   * then finished): it keeps its id, and the collector keeps the latest copy (record.ts, sendKey).
   */
  function report(): void {
    const key = sendKey(game, played.undos);
    if (!recording || !saveBox.checked || !worthSending(game) || key === played.sent) return;
    played.sent = key;
    sendRecord(recording.url, buildRecord(game, { ...played, session, site: recording.site }));
  }

  const agentFor = (s: Snapshot): Promise<Agent> => loadAgent(`${baseUrl}${s.model}`);

  /** The training-stage buttons for the current agent (each agent has its own ladder). */
  function renderLadder(): void {
    ladderEl.innerHTML = info.snapshots
      .map(
        (s) => `<label><input type="radio" name="snapshot" value="${s.id}" ${s.id === stage.id ? "checked" : ""}><span>${s.label}</span></label>`,
      )
      .join("");
  }

  function render(move?: Move): void {
    const humanColor = game.humanIsBlack ? "black" : "white";
    const shown = overlayBox.checked && overlay?.state === game.state ? overlay : undefined;
    const pv = previewed();
    renderBoard(boardEl, game.state, {
      clickable: thinking || error ? [] : game.humanSquares(),
      humanColor,
      ranks: shown?.ranks,
      pick: shown?.pick,
      showLegal: legalBox.checked,
      lastMove: game.last && game.last.action !== passAction(n) ? game.last.action : undefined,
      animate: move && move.action !== passAction(n) ? { placed: move.action, flipped: move.flipped } : undefined,
      preview: pv && !thinking ? { placed: pv.action, flipped: pv.flipped } : undefined,
      onMove: humanClick,
      onIllegal: illegalMove,
    });
    const score = game.score();
    for (const side of ["human", "agent"] as const) {
      const el = q<HTMLElement>(`.score[data-side="${side}"]`);
      const color = (side === "human") === game.humanIsBlack ? "black" : "white";
      el.querySelector(".chip")!.className = `chip ${color}`;
      el.querySelector("b")!.textContent = String(score[side]);
      el.classList.toggle("to-move", game.turn() === side);
      el.querySelector(".who")!.textContent = `${side === "human" ? "You" : info.label} (${color})`;
    }
    const previewing = pv && !thinking ? previewText(squareName(pv.action, n), pv.flipped.length) : null;
    statusEl.textContent = error ?? notice ?? previewing ?? (loading && game.turn() === "agent" ? `Loading ${info.label}…` : statusText(game, thinking, info.label));
    passBtn.hidden = !!error || thinking || !game.mustPass();
    undoBtn.hidden = !!error || !game.canUndo(); // also while the agent thinks: its reply is dropped
    againBtn.hidden = game.turn() !== "over";
    agentCaptionEl.textContent = agentCaption(info);
    const overlayWords = overlayText(info); // in the selected agent's name and pronoun
    overlayEls.legend.textContent = overlayWords.legend;
    overlayEls.label.textContent = overlayWords.label;
    overlayEls.caption.textContent = overlayWords.caption;
    snapshotCaptionEl.textContent = snapshotCaption(stage);
    versionCaptionEl.textContent = versionCaption(info, version);
    stageField.hidden = version === "learning"; // the Learning version is one net, with no ladder
  }

  async function refreshOverlay(): Promise<void> {
    if (!overlayBox.checked || game.turn() !== "human" || game.humanSquares().length === 0) return;
    const state = game.state;
    try {
      const values = await (await agentFor(snapshot)).qValues(state);
      if (state !== game.state) return; // the game moved on
      const legal = game.humanSquares();
      // The ring goes on the move the agent itself would play here (its own greedy choice), so
      // only one square is ringed even when several share rank 1.
      overlay = { state, ranks: rankMoves(values, legal), pick: greedy(values, legal, Math.random) };
      render();
    } catch {
      // The status line reports load failures; the overlay just stays off.
    }
  }

  async function agentTurn(): Promise<void> {
    const mine = generation;
    thinking = true;
    loading = true;
    render();
    try {
      const agent = await agentFor(snapshot);
      loading = false;
      if (mine !== generation) return;
      render();
      const [action] = await Promise.all([
        agent.chooseMove(game.state),
        new Promise((resolve) => setTimeout(resolve, AGENT_DELAY_MS)),
      ]);
      if (mine !== generation) return;
      const move = game.play(action);
      thinking = false;
      render(move);
      if (game.turn() === "over") report();
      void refreshOverlay();
    } catch (e) {
      if (mine !== generation) return;
      console.error(e);
      thinking = loading = false;
      error = `Couldn't load ${info.label}. Check your connection, then press New game.`;
      render();
    }
  }

  /** A click on a legal square: play it, or (move preview on) preview it first. */
  function humanClick(action: number): void {
    if (thinking || game.turn() !== "human") return;
    if (clickLegal(previewBox.checked, previewed()?.action ?? null, action) === "play") {
      humanMove(action);
      return;
    }
    preview = { state: game.state, action, flipped: flips(game.state, action) };
    notice = null;
    render();
  }

  /** Cancel a move preview, and clear an illegal-move notice, so the status line is back to the game. */
  function dismiss(): void {
    if (preview || notice) {
      preview = null;
      notice = null;
      render();
    }
  }

  function humanMove(action: number): void {
    if (thinking || game.turn() !== "human") return;
    const hinted = overlayBox.checked && overlay?.state === game.state; // the ranks were showing
    notice = null;
    preview = null;
    const move = game.play(action);
    if (hinted) played.hints.add(game.history.length - 1);
    if (!legalBox.checked && action !== passAction(n)) played.legalHidden.add(game.history.length - 1);
    render(move);
    if (game.turn() === "agent") void agentTurn();
    else if (game.turn() === "over") report();
  }

  /** With legal moves hidden, a tap on an empty square that isn't one says so, rather than doing
   * nothing (an empty square is illegal exactly when it would flip no discs). */
  function illegalMove(action: number): void {
    if (thinking || game.turn() !== "human") return;
    preview = null;
    notice = `You can't play ${squareName(action, n)}: it wouldn't flip any discs.`;
    render();
  }

  /** Take back the visitor's last disc (and the agent's reply, if it came), so it's their turn again. */
  function undoMove(): void {
    if (error || !game.canUndo()) return;
    generation++; // the agent's reply, if it's still coming, is dropped
    thinking = loading = false;
    game.undo();
    recordUndo(played, game.history.length);
    notice = null;
    overlay = preview = null;
    render();
    void refreshOverlay();
  }

  function newGame(): void {
    report(); // the old game, as abandoned unless it was already sent as finished
    played = freshRecord();
    generation++;
    thinking = loading = false;
    error = notice = null;
    overlay = preview = null;
    const color = q<HTMLInputElement>('input[name="color"]:checked').value;
    game = new Game(n, color === "black");
    render();
    void agentFor(snapshot).catch(() => {}); // start loading now; errors surface on the agent's turn
    if (game.turn() === "agent") void agentTurn();
    else void refreshOverlay();
  }

  /** The New game button is at the bottom of the controls, which can leave the board off-screen
   * (above them on a phone, or scrolled past on a short laptop): bring it back, so the new game shows. */
  function showGame(): void {
    const { top } = gameEl.getBoundingClientRect();
    if (top < 0 || top > window.innerHeight) gameEl.scrollIntoView({ block: "start" });
  }

  passBtn.addEventListener("click", () => humanMove(passAction(n)));
  undoBtn.addEventListener("click", undoMove);
  againBtn.addEventListener("click", newGame);
  q('[data-action="new"]').addEventListener("click", () => {
    newGame();
    showGame();
  });
  overlayBox.addEventListener("change", () => {
    render();
    void refreshOverlay();
  });
  legalBox.addEventListener("change", () => {
    notice = null;
    render();
  });
  previewBox.addEventListener("change", () => {
    preview = null;
    render();
  });
  // A click or tap anywhere but a square that takes one (a legal move, or with legal moves hidden any
  // empty square, which answers for itself) cancels a preview and clears an illegal-move notice; so
  // does Escape. pointerup, not click: iPhones send no click to the page for a tap on something that
  // isn't clickable (the background, the status line), and a scroll ends in pointercancel instead, so
  // scrolling clears nothing.
  document.addEventListener("pointerup", (e) => {
    if (!(e.target instanceof Element && e.target.closest(".board .open"))) dismiss();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") dismiss();
  });
  saveBox.addEventListener("change", () => rememberSaving(saveBox.checked));
  // A phone may never fire pagehide for a tab that's switched away from and later discarded, but it
  // does fire visibilitychange, so a game in progress goes then too (and again if it continues).
  window.addEventListener("pagehide", report);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") report();
  });
  q('[data-group="agent"]').addEventListener("change", (e) => {
    info = agents.find((a) => a.id === (e.target as HTMLInputElement).value)!;
    // Keep the stage: Midway of A becomes Midway of N.
    stage = info.snapshots.find((s) => s.id === stage.id) ?? finalSnapshot(info);
    choose();
    renderLadder();
    newGame();
  });
  ladderEl.addEventListener("change", (e) => {
    stage = info.snapshots.find((s) => s.id === (e.target as HTMLInputElement).value)!;
    choose();
    newGame();
  });
  q('[data-group="version"]').addEventListener("change", (e) => {
    version = (e.target as HTMLInputElement).value as Version;
    choose();
    newGame();
  });
  for (const input of root.querySelectorAll<HTMLInputElement>('input[name="color"]')) {
    input.addEventListener("change", newGame);
  }
  renderLadder();
  newGame();
}
