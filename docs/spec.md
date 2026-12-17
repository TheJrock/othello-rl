# Othello Self-Play — Project Spec & Timeline

Companion to `docs/proposal.md` · Written Wed Nov 18, 2026 · Rev. 4 (2×2 design, MADRID-style checkpoint regret, repo scaffold; Nov 19: gated 8×8 add-on, D9 and §4.8; Nov 23: deeper opening banks, §4.7; a demo pass rule, §5.1; both sides' transitions stored, D2; Nov 24: debugging ladder results and 4×4 vs-random bars, §4.6; `eps_end` 0.1 and `target_update_every` 250 on all boards, §4.5, with E7 to compare; throughput on laptop and server, pilot budgets and gate 1, §4.8 and §6; the opponent pool and why training opponents explore, §4.6; E1 results, §4.8)

| Date | Milestone |
|---|---|
| Tue Nov 24 | 8×8 gate 1: throughput (§4.8) |
| **Wed Nov 25** | **M1** — 4×4 DQN learning under both target types and checked against the exact solver; 4×4 sweep and 6×6 pilot runs launched to run over Thanksgiving, plus the 8×8 pilot (gate 1 passed Nov 24), all on the laptop GPU |
| Thu Nov 26 – Sat Nov 28 | Thanksgiving: light days, no new code on the critical path |
| Mon Nov 30 | 8×8 gate 2: pilot review (§4.8). *Done early, Nov 25, once every pilot had finished: passed* |
| **Tue Dec 1** | **M2** — Experiment code frozen; final 6×6 runs launched (plus the 8×8 pair if gate 2 passed). *Pulled forward: E2 and E6 launch Nov 25 as one chain, and training code is frozen from then* |
| ~~Thu Dec 3~~ | ~~Presentation~~ *(moved up from Dec 10 by the instructor, Nov 30; moved again to Dec 16, Dec 1)* |
| **Sat Dec 5** | **M3** — All figures final; demo's play view live on your domain. *(The demo is live since Nov 30. Figures: E2's at 5 seeds and the 4×4 set by Dec 5; E9's by the Dec 12 slide cutoff)* |
| ~~Thu Dec 10~~ | ~~Presentation~~ *(moved to Dec 3)* |
| **Sat Dec 12** | **M4** — Report drafted; deck drafted and rehearsed once; slide cutoff for results *(added Dec 1)* |
| **Wed Dec 16** | **Presentation** *(moved from Dec 3, Dec 1)* |
| **Thu Dec 17** | Report due |

Sundays are left unscheduled as rest/buffer.

**Done by Dec 10 means:** (1) 4×4 and 6×6 results for the 2×2 design (target type × opponent sampling) across seeds, (2) the self-play-win-rate-vs-external-metric figure and the checkpoint-regret figure, (3) a rehearsed deck, (4) a playable demo on your portfolio domain. 8×8 is not part of this list. It is a gated Could (D9, §4.8).

**Revised Nov 30: the presentation is Thu Dec 3.** The instructor moved it up and said what an early presentation is judged on:
- It isn't expected to be a complete project.
- The criterion is that it **teaches the class about the project, the topic, and the RL concepts and foundations at its core**.
- Results and a complete demo are a bonus.

So for Dec 3, done means a rehearsed deck that teaches those foundations (§8). The bonus is already in hand: results on all three boards and a working demo. Items (1), (2) and (4) above become report goals (Dec 17). The demo deploy is no longer tied to the talk.

**Revised Dec 1: the presentation is Wed Dec 16,** the day before the report is due. What changes:
- **The criterion stays:** the talk teaches the project, the topic, and the RL foundations (§8 keeps its two-thirds teaching split). The instructor's "results are a bonus" was said about early slots. By Dec 16, plan on showing results and the demo, which exist anyway: all three boards, E2 at 5 seeds (E2+ finished Dec 1), E9 if it's run by Dec 12, and the live site.
- **Report first, then the deck.** The report is drafted Dec 7–9, and the deck is built from it Dec 10–12, reusing its figures and the formulation section's diagrams. A deck built first would be redone once the report settled the story.
- **Two deadlines in two days.** The talk and the report land Dec 16–17, so both are drafted by Sat Dec 12 (M4). Dec 14–15 are for rehearsing and revising, not for new writing. Dec 17 only folds in the talk's questions and submits.
- **Done by Dec 16 means:** a deck rehearsed at least twice, timed to the slot, with results, plus the demo (live or the backup video). Done by Dec 17 means items (1), (2) and (4) above, in the report.

---

## 1. Research question, design, hypotheses

**Question (from proposal):** Does training against a pool of past checkpoints produce stronger, more stable Othello agents than naive latest-vs-latest self-play, and does self-play win rate reveal the difference?

**Design: 2×2.** Two target formulations × two opponent-sampling schemes. Everything else is shared.

| | Naive (latest vs latest) | Pool (past checkpoints) |
|---|---|---|
| **Opponent-as-environment** targets | A-naive | A-pool |
| **Negamax** targets | N-naive | N-pool |

| | Hypothesis | Evidence | What would change my mind |
|---|---|---|---|
| H1 | Pool agents end stronger | Final score vs reference opponents (6×6); optimal-move accuracy (4×4) | Naive ≥ pool on most seeds under both target types |
| H2 | Pool agents are more stable | Smaller drawdowns after peak; fewer forgetting events; lower self-history regret (§4.7) | Naive curves as smooth as pool; earlier checkpoints rarely beat the final naive agent |
| H3 | Self-play win rate hides the difference | Self-play score stays roughly 45–65% in all conditions; weak correlation with external metrics; positions where earlier checkpoints beat the final agent are invisible to it | Self-play score tracks external score closely (Spearman ρ > 0.7) |
| **H4** | **The pool matters more under opponent-as-environment targets than under negamax** | Interaction: (pool − naive) gap is larger in the A row than the N row | Similar gaps in both rows. That would mean the pool helps through data diversity, which both rows share, rather than by fixing the opponent assumption |

A null result on H1/H2 is still a valid finding ("at this scale, naive self-play doesn't forget"). H3 and H4 make the presentation work either way.

---

## 2. Scope

| Tier | Items |
|---|---|
| **Must** (Dec 10) | Engine + tests · random/greedy/positional opponents · 4×4 exact solver · DQN with both target types · 2×2 on 4×4 (5 seeds) and 6×6 (3 seeds; fallback in §4.8) · external-metric and self-play curves · demo play view · deck |
| **Should** | MADRID-style checkpoint regret analysis (§4.7) · 6×6 endgame-accuracy metric · cross-play matrices · "Watch it learn" view (can slip into Dec 11–16) |
| **Could** | **8×8 A pair (A-naive vs A-pool, ~~1 seed~~ 2 seeds each since Nov 25), only if both gates pass (D9, §4.8)** · snapshot-vs-snapshot autoplay in the demo · ~~let demo visitors pick an A or N agent~~ (promoted to the demo plan Nov 29, §5.1) · 4×4 "perfect play" coach mode · replay-buffer-size ablation for A-naive (§3 D1) · pool-mix ablation (80/20) |
| **Won't** | Anything on 8×8 beyond the gated A pair: ~~the N row,~~ more seeds, regret, endgame accuracy (future work) · MAP-Elites/CMA-ME search. *(Nov 27: E3's cross-play now covers 8×8, and the N pair is planned as E8 because the schedule is ahead, §4.8.)* Small Othello position sets can be enumerated or sampled directly (§4.7). |

---

## 3. Design decisions (read before coding)

**D1. Run both target formulations. Your proposal already contains both.**
The proposal's MDP row ("opponent's policy is part of the environment") describes formulation A. Its Method section ("negamax targets") describes formulation N. They make different assumptions about the opponent, and that difference is what decides whether a pool should matter.

- **A — Opponent-as-environment.** The learner moves, then the opponent replies, and `s'` is the learner's next turn. The target is `r + max_a' Q(s', a')` with no sign flip. Q estimates value *against the opponents it trained with*, so the agent learns a **best response to its opponent distribution**.
  - Naive: the opponent is its latest self, so it chases a moving best response. That is the classic setup for cycling and forgetting.
  - Pool: the MDP becomes a slowly changing mixture over past checkpoints.
  - The replayed transitions were generated under *older opponents*, i.e. a different transition function (the proposal's Lectures 14–15 connection). Transitions are stochastic whenever the opponent is (ε-greedy or sampled from a pool).
- **N — Negamax.** `s'` is the opponent's turn, and the target is `−max_a' Q(s', a')`. Your own network stands in for the opponent's best reply, so the target is the game's minimax value whatever the real opponent does. The pool only changes *which positions reach the replay buffer*. The non-stationarity is the shifting state distribution plus bootstrapping from a moving network.
- **Prediction (H4):** the pool helps A more than N. The literature leans this way: AlphaGo's policy-gradient stage sampled past opponents, while AlphaZero's minimax-style value targets used only the latest network. On small Othello boards (fairly transitive games) the effect may be small. Either outcome is reportable.
- **Note for the analysis:** under A-naive, the replay buffer already holds transitions from recent past selves, so the buffer acts as an *implicit short-window pool*. With 1.28M transitions on 6×6 at the 400k-game pilot budget (both sides' moves, D2), that is roughly the last ~10% of training. Report this; never tune buffer size per condition. *(Nov 24: on 4×4, keeping all the data instead of the last ~27% (100k of ~370k transitions) adds ~3 points of accuracy and removes a post-peak decline under both targets, §4.8 E1 results.)*
- **If you could only run one,** run A. It is the formulation where the pool's mechanism actually operates, and it matches the proposal's MDP and course connection.

**D2. Store both sides' moves, in all four conditions.** *(Revised Nov 23 at the instructor's direction. It was "learner's moves only".)* In each game, one side is "the learner" (the current network: Black in half the games, White in the other half). The other side is the opponent the sampler chose. Every ply by either side becomes a transition from that side's own perspective (`selfplay.cut_transitions`, called once per color), and all of them enter replay. Q-learning is off-policy, so a move is valid training data whoever played it. Data volume stays identical across the 2×2 because every condition stores both sides, so the *only* differences are still the target and the opponent sampling.
- **What the opponent's transitions mean in each cell:**
  - **N:** the target doesn't depend on who moved, so the opponent's moves are plain extra data, as in AlphaZero-style training on both players' positions. Under the pool, the snapshots' moves are more off-policy data.
  - **A-naive:** the opponent is the learner itself, so its transitions come from the same MDP.
  - **A-pool:** the opponent's transitions have the *current learner* as their environment, not the pool.
- **Consequence for H1/H4 (report it):** in A-pool, past snapshots are now the environment for about **25%** of all transitions: the learner's side, in the half of games played against a past snapshot. With learner-only data that share was 50%. The other 75% have the current network as their environment, and in A-naive that's 100%. So the A-row contrast between pool and naive is weaker than the 50/50 mix suggests, which works against finding H1/H4 effects. `pool_p_latest` stays at 0.5 (decided Nov 23). It's fixed before E1 and never changed after seeing results.
- **Cost:** twice the transitions per game, so twice the gradient steps per game at a fixed `transitions_per_grad_step` (§4.8). Replay capacities are doubled so the buffer still spans ~10% of training (§4.5).

**D3. Passes.**
- **N:** action space = N² squares + 1 pass. Pass is legal **only** when no square is legal. A forced pass is a real transition, so the sign flips consistently.
- **A:** the environment step applies the learner's move, then lets the opponent play (including any forced passes on either side) until the learner has a legal square or the game ends. The learner never sees a pass state, so passes are absorbed into the dynamics. This contrast is good material for the "two views" slide.
- **Both:** terminal `r` = outcome for the learner (+1/0/−1). Mask illegal actions with `−1e9`, not `−inf`. Select the terminal target with `torch.where` so NaNs can't leak in.

**D4. Evaluation needs opening randomization.** Two deterministic greedy policies play exactly two distinct games (one per color). All evaluation games start from a fixed **opening bank**, and each opening is played with both colors.

**D5. "Self-play win rate" = current network vs. the previous checkpoint**, from the opening bank, greedy play. This is the number a practitioner would watch. (Latest vs itself is trivially 50%.)

**D6. Fairness.** All four conditions use identical hyperparameters, game budgets, and gradient-step budgets. Tune shared knobs only far enough that the **naive pilots learn**, and never tune per condition.

**D7. The demo is fully static: inference runs in the browser** (ONNX + `onnxruntime-web`, rules ported to TypeScript, hosted on GitHub Pages). **Your server is for training compute, not hosting.** *(Dec 1: the demo is still static and works without the server. The server now also runs the optional game collector, §5.6, which the demo sends finished games to.)*

**D8. Checkpoints have two jobs: training opponents (pool) and evaluation references (MADRID).** Keep every checkpoint from every run; they're ~0.5 MB each. Caveat: a pool agent was *trained against* its own checkpoints, so regret measured against its own history is biased in its favor. Always also report regret against a **common held-out reference set** (§4.7).

**D9. 8×8 is an add-on, not a third board in the design.** It asks one question: does the 6×6 A-row result (pool vs naive) still hold on the full board? It runs only the A pair, because A is where the pool's mechanism operates (D1). With two seeds per arm (one, until gate 2 on Nov 25) it is illustrative and never evidence for H1–H4 on its own. It runs only if it costs nothing on the critical path:
- It runs on hardware E2 doesn't use, such as the laptop GPU (`--device mps`).
- It needs no new code after M2, only `configs/8x8.yaml`.
- It never takes time from Dec 7–9. *(Nov 30: the deck days are now Dec 1–2. Dec 1: now Dec 10–12, with rehearsals Dec 14–15.)*

Two gates decide whether it runs at all (§4.8). Code costs almost nothing extra because the engine, players, network, and web engine are all size-generic. Compute is the limit.

*Revised Nov 27: the N pair joins 8×8 as E8 (§4.8).* The reasoning above picked the A pair for the pool question, which came out null on 6×6 (§4.8 E2, E3). Two results since then are about the target instead, and 8×8 had no N run to test them:
- **The target effect is the most consistent one so far.** N is ahead on optimal-move accuracy on 4×4 and endgame accuracy on 6×6, about 1 point ahead head-to-head on both boards, and well ahead from the starting position on 6×6 (0.647, permutation p = 0.015).
- **Every A run on 8×8 loses ground against the greedy player.** P8 fell from 0.92 to ~0.68, and so do all four E6 runs, pool or not: 0.88–0.93 at 40k–100k games, 0.64–0.71 over their last 10 eval points (820k–1M; final numbers, Nov 28). Meanwhile their score vs positional rises to 0.88–0.90. The pool doesn't prevent it.

The schedule is ahead and the GPU is free after E6, so the cost condition above still holds. The questions, the analyses and the role of each arm are fixed in E8's row before launch.

---

## 4. System spec

### 4.1 Repo layout (`othello-rl`)

```
othello-rl/
├── README.md
├── pyproject.toml             # package + deps; `pip install -e ".[dev]"`
├── Makefile                   # test / data / sweep-4x4 / sweep-6x6 / sweep-8x8 / figures / demo
├── .gitignore                 # runs/ *.pt .venv/ __pycache__/ node_modules/ web/dist/ docs/private/
├── docs/
│   ├── proposal.md
│   ├── spec.md                # this file
│   └── private/               # gitignored: course directions PDF, papers
├── src/othello_rl/
│   ├── engine.py              # rules only (no torch): bitboards, legal_mask, step, to_planes, D4 transforms
│   ├── players.py             # Player protocol; Random, Greedy, Positional, NetPlayer
│   ├── solver.py              # 4×4 full solve + π*; 6×6 endgame WLD solver
│   ├── nets.py                # conv Q-network
│   ├── replay.py              # buffer; random D4 transform at sample time
│   ├── targets.py             # Double-DQN target; `target` = env | negamax (the sign)
│   ├── selfplay.py            # batched games; cuts transitions per `target` (A: through opponent reply)
│   ├── pool.py                # opponent sampling: `sampling` = naive | pool; loads from the run's ckpt/
│   ├── train.py               # main loop: `python -m othello_rl.train --config ... --target ... --sampling ... --seed ...`
│   ├── evaluate.py            # opening banks, matches, score + Wilson CI, cross-play, permutation test
│   ├── regret.py              # MADRID-style position regret (§4.7)
│   ├── export.py              # ONNX, parity fixtures, demo JSON
│   ├── lievaart.py            # E9: port of Lievaart's 1987 IOCCC engine as a player. CC BY-SA 4.0, its own license (§4.8)
│   ├── config.py              # dataclass config; YAML + CLI overrides
│   └── rundir.py              # run dirs, meta.json, checkpoint paths, JSONL logs
├── configs/
│   ├── 4x4.yaml               # board-size defaults; target/sampling/seed come from the CLI
│   ├── 6x6.yaml
│   └── 8x8.yaml               # gated add-on (D9)
├── data/                      # fixed benchmarks: generated once by a seeded script, committed
│   ├── openings_4x4.json  openings_6x6.json  openings_8x8.json
│   ├── endgame6.jsonl
│   ├── regret_positions_6x6.json
│   ├── teaching_positions.json
│   └── cache/                 # gitignored: solve4x4.npz (cheap to rebuild); lievaart/ (the original C program, built by `make lievaart-check`)
├── scripts/                   # thin CLIs; logic lives in the package
│   ├── build_data.py          # solve 4×4; build openings / endgame / regret / teaching sets
│   ├── sweep.py               # launch the 2×2×seeds grid as parallel processes
│   ├── analyze.py             # runs/ → figures/ + tables/
│   ├── watch.py               # live progress bars for running experiments (read-only; `make watch`)
│   ├── backfill.py            # 6×6 endgame accuracy from checkpoints, for runs that trained without it
│   ├── crossplay.py           # E3: round robins within and across runs (`make crossplay`)
│   ├── regret.py              # E5: checkpoint regret of every final agent (`make regret`)
│   ├── e8_tests.py            # E8's pre-registered tests, run once (`make e8-tests`)
│   ├── q_calibration.py       # value-estimate calibration of every final net (`make calibration`, §5.3)
│   ├── lievaart_c.py          # E9: download + compile the original engine, check the port against it (`make lievaart-check`)
│   └── export_demo.py         # chosen runs (one agent each) → web/public/
├── tests/
│   ├── conftest.py            # NotImplementedError → "skipped: TODO" until Dec 1, so CI stays green
│   ├── test_infra.py          # config + run-dir plumbing
│   ├── test_engine.py         # perft, flips, passes, terminal, symmetry round-trip
│   ├── test_solver.py
│   ├── test_targets.py        # both modes: sign, forced pass, terminal, no NaNs
│   ├── test_selfplay.py       # A-mode step: opponent reply ends game, auto-pass
│   ├── test_lievaart.py       # E9 port: evaluation, the C program's quirks, recorded replies, parity (if built)
│   ├── test_collector.py      # §5.6: the collector's record check (shares web/tests/fixtures/record.json) and rate limit
│   └── test_export.py         # torch vs ONNX outputs
├── runs/                      # gitignored; rsync from the server
│   └── e2-6x6/env-pool/seed0/{config.yaml, meta.json, log.jsonl, stdout.log, ckpt/g0005000.pt …, backfill.jsonl?}
├── figures/  tables/          # written by analyze.py; committed (the report uses them)
├── web/
│   ├── package.json  vite.config.ts  index.html
│   ├── src/{main.ts, engine.ts, agent.ts, record.ts, ui/…}     # engine.ts mirrors engine.py's API names; record.ts: §5.6
│   ├── public/{models/*.onnx, data/*.json}         # written by export_demo.py, committed
│   └── tests/{engine.parity.test.ts, model.parity.test.ts, record.test.ts, fixtures/}
├── collector/                 # §5.6: stores visitors' games; app.py + games.py, Dockerfile, compose.yml (a stack on the server)
├── report/                    # main.tex (NeurIPS 2025 style) + references.bib; `make report`; notes.md (running list of findings to write up)
└── .github/workflows/
    ├── tests.yml              # pytest + vitest on push
    └── pages.yml              # build web/ and deploy to GitHub Pages
```

**Rules that keep this honest:**
- **Data flows one way.** package → `runs/` → `analyze.py` → `figures/`, `tables/`; and `runs/` → `export_demo.py` → `web/public/`. Training never plots and analysis never trains, so you can re-plot on the laptop after an `rsync` without touching the server.
- **The 2×2 lives in config, not in code forks.** `target` is read only in `selfplay.py` and `targets.py`; `sampling` is read only in `pool.py`. A grep then shows the conditions differ only there (useful in the report).
- **`data/` is the benchmark.** Every run evaluates on identical, committed positions. Never regenerate it mid-experiment.
- **Checkpoints are the pool.** `pool.py` loads snapshots from the run's own `ckpt/`, and `regret.py` uses the same files (D8). There is no separate storage.
- **`log.jsonl` is append-only and written only by training.** A metric computed later from the checkpoints goes in the run's `backfill.jsonl` (`scripts/backfill.py`, one row per eval point keyed by `games`). `rundir.read_log` merges it in, and a value training logged always wins. *(Added Nov 25 for the 6×6 pilots' endgame accuracy.)*
- **`meta.json`** per run: git commit hash, host, start time, torch version. Run directories are named `<exp>/<target>-<sampling>/seed<k>` (exp = `dev`, `e1-4x4`, `pilot-6x6`, `e2-6x6`, `pilot-8x8`, `e6-8x8`) so `analyze.py` can glob them.

### 4.2 Engine (`engine.py`)

- Board size N ∈ {4, 6, 8}. State = `(me_bits, opp_bits)` as Python ints, from the side-to-move perspective, plus a color flag (display only).
- Move generation by directional shifts with edge masks (±1, ±N, ±(N±1)).
- API: `initial(n)`, `legal_mask(s)`, `step(s, a) -> (s', r, done)`, `score(s)`, `to_planes(s) -> float32[3,N,N]` (mine, theirs, legal), `transform(planes, action, k)` for the 8 D4 symmetries (pass maps to pass).
- **Tests:** 8×8 perft from the start position (depths 1–6: 4, 12, 56, 244, 1396, 8200; confirm against a published table) · flips in all 8 directions · forced pass · double-pass terminal · symmetry round-trip · 10k random games without exceptions or illegal states.

### 4.3 Reference opponents (`players.py`)

| Player | Rule (ties broken uniformly at random) |
|---|---|
| Random | Uniform over legal moves |
| Greedy | Maximize discs flipped |
| Positional | Maximize square weight; ties → most flips |

```
6×6 weights                      4×4 weights
 100 -20  10  10 -20 100          100 -20 -20 100
 -20 -50  -2  -2 -50 -20          -20   0   0 -20
  10  -2   1   1  -2  10          -20   0   0 -20
  10  -2   1   1  -2  10          100 -20 -20 100
 -20 -50  -2  -2 -50 -20
 100 -20  10  10 -20 100

8×8 weights (the standard table; gated add-on, D9)
 100 -20  10   5   5  10 -20 100
 -20 -50  -2  -2  -2  -2 -50 -20
  10  -2  -1  -1  -1  -1  -2  10
   5  -2  -1  -1  -1  -1  -2   5
   5  -2  -1  -1  -1  -1  -2   5
  10  -2  -1  -1  -1  -1  -2  10
 -20 -50  -2  -2  -2  -2 -50 -20
 100 -20  10   5   5  10 -20 100
```

Sanity check: on 6×6 (and 8×8), positional ≫ random and greedy > random.

Measured Nov 23 on the `data/` opening banks (§4.7), each opening played from both sides; score of the first player with its 95% Wilson interval:

| | Games | greedy vs random | positional vs random | positional vs greedy |
|---|---|---|---|---|
| 4×4 | 240 | 48% [42–54] | 68% [61–73] | 70% [64–75] |
| 6×6 | 200 | 63% [56–69] | 82% [76–87] | 79% [73–84] |
| 8×8 | 200 | 66% [59–72] | 81% [75–86] | 90% [85–93] |

Both checks pass on 6×6 and 8×8. On 4×4, greedy is no better than random: grabbing discs mostly hands over edges and corners on a board that small. That's fine, because 4×4 is judged against the exact solver.

### 4.4 Solvers (`solver.py`)

- **4×4 full solve:** memoized negamax over win/loss/draw values for every reachable position, giving the value of every (position, move) pair and an optimal policy π\*. The start position should match the published result (4×4 and 6×6 are both reported as second-player wins; confirm the source).
  - *Confirmed Nov 23.* The solve covers all 58,533 reachable positions (0.45 s). It has no alpha-beta cutoffs, so every position the regret analysis might look up is in the table. V(start) = −1 for Black: White wins. A separate disc-margin solve gives exactly **3–11** under perfect play, with 2 squares left empty. This matches the published 4×4 result (White wins 3–11; Wikipedia, *Computer Othello*), and `tests/test_solver.py` now checks it.
- **4×4 eval set:** all reachable non-terminal positions with ≥2 legal moves whose moves don't all have the same value. Also compute **chance accuracy** (expected accuracy of a uniform-random mover) for a baseline line on plots.
  - *Measured Nov 23:* 7,912 positions; chance accuracy **49.4%**. A random player's measured accuracy matches it.
- **6×6 endgame solver:** alpha-beta WLD search with a null window, move ordering (corners first, then fewest opponent replies), and a transposition table.
- **6×6 endgame test set:** 500 positions with 10–12 empties, sampled from games between randomized reference players, filtered as above. Solve once with `multiprocessing` and cache to `data/endgame6.jsonl`.
  - *Implemented Nov 24, ahead of the Nov 30 slot* (`solver.solve_wld`, `endgame_child_values`, `build_endgame_set`; `evaluate.endgame_accuracy`).
    - **Solver:** fail-soft alpha-beta negamax. The transposition table stores (lower, upper) bounds, so null-window and full-window searches can share it. Solving every move of a 12-empty 6×6 position takes ~0.1 s, far faster than feared.
    - **Checks:** the solver matches the full 4×4 table, including null windows with one table shared across 1,500 positions, and a plain negamax on 6×6 positions with ≤ 7 empties. Its move values match `child_values` on 1,000 4×4 positions, forced passes included. Nine of ten planted bugs were caught; the tenth only removed a shortcut and left results exact.
    - **Sampling:** each game is played by two reference players drawn uniformly from random / greedy / positional, each making a random move with probability 0.2. A game yields its first position at a target number of empties, cycling 10 → 11 → 12, with ≥ 2 legal squares. Positions are distinct up to D4 symmetry. The output depends only on the seed, not the worker count (tested).
    - **The set** (`make data` step `build_data.py endgame6`, seed 0, 18 s with 4 workers): 167 / 180 / 153 positions at 10 / 11 / 12 empties, 5.76 legal moves on average, **chance accuracy 48.6%**.
    - **Every position is won (466) or drawn (34) for the side to move.** In a lost position every move loses, so the filter drops it. The metric therefore measures *keeping* a won or drawn result, never saving a lost one. Say so in the report.
    - *First reading (pilot checkpoints so far):* untrained 45.6%; 72–77% at 10k games; ~78–79% at 20k. The metric has headroom and separates checkpoints.

### 4.5 DQN (`nets.py`, `replay.py`, `targets.py`)

**Network** (small, ONNX-friendly, no batch norm): trunk of L conv layers (3×3, 64 channels, ReLU, same padding) → head: 1×1 conv to 2 channels → flatten → linear → N²+1 outputs → `tanh`. L = 3 for 4×4, L = 4 for 6×6, and L = 5 for 8×8. About 120k parameters (~0.5 MB); about 160k on 8×8.
- *Exact counts (Nov 23):* 76,339 (4×4), 115,407 (6×6), 158,019 (8×8).
- **No ReLU after the 1×1 head conv. This is deliberate.** With one there (as an early `nets.py` docstring had it), both head channels start out negative on every input in 15–25% of initializations. The output is then constant, no gradient reaches the trunk, and that seed never learns, which would look like an RL failure. Without the ReLU, the head is a linear read-out of the trunk and can't die. `tests/test_nets.py` checks 50 initialization seeds per board size.

**Loss (Double DQN, γ = 1).** The only line that differs between the two target types is the sign:
```
q_sa   = online(s)[a]
a_star = argmax_{a' legal in s'} online(s')[a']      # select with online net
q_next = target(s')[a_star]                          # evaluate with target net

# N (negamax):                 s' = opponent to move
y = where(done, r, -q_next)
# A (opponent-as-environment): s' = learner to move again, after the opponent's reply
y = where(done, r, +q_next)

loss = huber(q_sa, y)
```
Replay tuple: `(planes_s, a, r, planes_s', legal_mask_s', done)`. At sample time, apply one random D4 transform consistently to `s`, `a`, `s'`, and the mask.

**Why augment at sample time instead of storing 8 copies** *(the reasoning, written down Dec 1; the design is unchanged since Nov 23)*. The augmentation uses all 8 symmetries of the square: 4 rotations, each with or without a mirror. `replay.sample` picks one at random for each sampled transition.
- **The net sees the same data either way.** A uniform transition followed by a uniform symmetry has exactly the distribution of a uniform draw from a buffer holding all 8 copies.
  - Each transition is drawn about 16 times while it's in the buffer: a gradient step samples 256 every 16 new transitions (`batch_size` / `transitions_per_grad_step`).
  - With a fresh symmetry per draw, that's about 7 of its 8 versions on average (8 · (1 − (7/8)¹⁶) ≈ 7.1).
  - Stored copies would each be drawn about twice: the same total.
- **Copies would cost memory or shrink the buffer's history 8×.**
  - At the same capacity, the 6×6 buffer would remember the last ~5k games instead of ~40k. The buffer's history is part of the research question: it already acts as a mild opponent pool (D1), so shrinking it would change what naive vs pool compares.
  - At the same history, the 8×8 buffer would grow from 2.8 GB to ~22 GB per run, with four runs sharing the laptop.
- **Batches stay independent.** Stored copies can put several versions of one transition into the same batch, which carries less information per gradient step.
- **Why 8 and not just the 4 rotations.** The rules are unchanged by mirror images too, so all 8 versions of a position have the same value under them.
  - The standard start is itself symmetric under only 4 of the 8: the identity, the 180° rotation and the two diagonal mirrors. A 90° rotation or an edge mirror turns it into the start with the colours swapped, the position you'd get if White moved first.
  - So half the augmented positions may lie off the set real games reach. That data is still exact, since the rules are the same; the cost is some of the net's capacity. In exchange, the net learns to treat the board symmetrically.
  - *Not done:* averaging the net's Q over the 8 transforms at play time (test-time augmentation). It would make the agents exactly symmetric, at 8× the inference cost.
  - *Measured Dec 16 (scratch script, not in the repo; the user asked why the four first moves aren't rated equally):* the site's agents are only roughly symmetric.
    - **Black's four first moves** (d3, c4, f5, e6; the four symmetries that fix the start map them onto each other): August's final rates them within 0.010 and her live night 8 within 0.003; Nash's final within 0.034 and his live night 12 within 0.029. Greedy play always picks the same one: f5, except August's night 8 (d3).
    - **On 400 positions from each net's own play (ε = 0.2):** turning the board changes a legal move's Q by an SD of 0.04–0.05 on average (the chosen move's: 0.02–0.04, median), about the size of the median gap between the best and second-best move (0.02–0.04). So the greedy choice changes with the board's orientation in 51–71% of positions under the four symmetries that fix the start, and 63–81% under all eight.
    - **Why:** convolutions share weights across positions (translation), not across rotations or mirrors, and the final linear layer has its own weights for every square. Symmetry comes only from the augmentation, which pushes toward it without enforcing it. The first moves' spread is within that error, so it's noise, not a preference.
    - Test-time averaging would remove it. Whether it would make the agents stronger is untested.

**Target unit tests.**
- N: (1) a terminal winning move gives y = +1 for the mover; (2) across a forced-pass state, the sign flips twice correctly; (3) no NaNs when `s'` is terminal.
- A: (4) the opponent's reply ends the game → `r` is from the learner's perspective; (5) the opponent has no move → the learner moves again and `s'` is correct; (6) the learner has no move → the environment auto-passes.
- *Implemented Nov 23.* Tensor-level cases are in `tests/test_targets.py`. Cases (1)–(6) are checked end to end in `tests/test_selfplay.py` with the 4×4 solver's exact values standing in for a perfect Q:
  - **N:** every negamax target from random games equals the exact value of the move.
  - **A against a perfect opponent:** every env target also equals the exact value.
  - **A against a random opponent:** some env targets differ from the exact value. This is D1 in one test: A learns value against *its* opponents.
  - Each test also checks that its games contain the pass and terminal cases.

**4×4 Q-vs-solver MSE applies to N only.** A's Q estimates value against its training opponents, not the minimax value. Optimal-move accuracy applies to both.

**Starting hyperparameters** (shared by all four conditions):

| | 4×4 | 6×6 | 8×8 (gated, D9) |
|---|---|---|---|
| Training games | 30k | 400k for the pilots (Nov 24). E2: 400k (decided Nov 25 from the pilot curves) | 1M for P8 (gate 1, Nov 24). E6: 1M (gate 2, Nov 25) |
| Parallel games | 128 | 256 | 256 |
| Replay capacity | 100k transitions (~13 MB) | 1.28M transitions (≈ last 10% of training; ~340 MB) | 6M transitions (≈ last 10% of training; ~2.8 GB) |
| Batch / optimizer | 256 / Adam 3e-4 | same | same |
| Gradient steps | 1 per 16 new transitions, both sides (each sampled ≈ 16×) | same | same |
| Target net | Hard update every 250 gradient steps (1,000 before Nov 24) | same | same |
| Exploration | ε linear 1.0 → 0.1 over first 20% of games, then 0.1 (0.05 before Nov 24) | same | same |
| Loss / clipping | Huber, grad-norm clip 10 | same | same |
| Eval + checkpoint every | 1k games (31 points) | 10k games (41 points) | 20k games (51 points) |
| Seeds | 5 | 3 | 1 per arm |
| Device | GPU (`mps`) where available: ~2–5 min/run; a CPU gradient step is ~50 ms even here (§4.8) | GPU (CPU-only exceeds 6 h/run, §4.8) | GPU only (`--device mps` or `cuda`) |

Replay capacities were doubled on Nov 23, when D2 began storing both sides' moves. That keeps the 6×6 and 8×8 buffers at ≈ 10% of training's transitions. *(Correction, Nov 24: 4×4 games average ~12.4 plies, so a 30k-game run has ~370k transitions, and its 100k buffer holds ~27%, not 10%. E1 ran with this. Keeping all of them helps, §4.8 E1 results.)*

**Budget rule (Nov 24).** When a 6×6 or 8×8 budget changes, rescale the other two settings with it. Keep `replay_capacity` ≈ 10% of training's transitions (games × 32 on 6×6, × 60 on 8×8) and `eval_every` ≈ games / 40 on 6×6 or / 50 on 8×8. That keeps the buffer's reach and the pool's snapshot count the same at any budget. For example, E2 at 200k games means `replay_capacity: 640000` and `eval_every: 5000`.

**Settings change (Nov 24, before any experiment run).** `eps_end` went from 0.05 to 0.1 and `target_update_every` from 1,000 to 250, on all three boards and for all four conditions. The debugging ladder (§4.6) showed slow value propagation: with γ = 1, a value moves back one decision per target update, and a 4×4 run got only ~11–23 updates. It also showed narrow coverage under naive self-play. A one-seed rerun with both changes sped up early learning (N's 4×4 accuracy at 2k games went from 57% to 71%), raised late accuracy 2–3 points on the self-play rungs, and showed no instability. Neither change costs measurable time: a target update is a ~0.2 ms weight copy, which adds ≈ 0.3 s per 6×6 run and ≈ 1.6 s per 8×8 run, and ε doesn't change the number of forward passes or transitions. Target updates per run are now ≈ 92 on 4×4, ≈ 1,600 on 6×6 and ≈ 7,600 on 8×8. The evidence is from 4×4 only. 6×6 and 8×8 already got ~400 and ~1,900 updates per run at 1,000, so the change was applied there for consistency and is untested on those boards. **E7** (§4.8) reruns the old settings on the same code to measure the difference.

### 4.6 Training loop and opponent pool (`selfplay.py`, `pool.py`, `train.py`)

- Run B games in parallel. Each ply, batch every position needing a given network into **one forward pass**.
- The learner plays Black in half the games and White in the other half. Both sides play ε-greedy with the current ε. **Both sides' transitions are stored, each from its own perspective (D2).** For "mover", read "whichever side the transition belongs to":
  - **N transition:** one ply by the mover, `s → s'` (the other side to move, possibly a forced-pass state).
  - **A transition:** the mover's ply + the other side's reply + any forced passes, `s → s'` (the mover to move again with a legal square, or terminal).
- **Why the opponent explores too (Nov 24).** Training opponents are ε-greedy, not greedy, for three reasons:
  1. In naive play the opponent *is* the learner, and D2 stores its moves as training data. A greedy opponent side would leave half the data without exploration, and Q-learning only learns the value of moves it tries.
  2. Naive and pool should differ only in *who* the opponent is, not in how noisy it is. Greedy snapshots against an ε-greedy naive opponent would confound E1.
  3. Coverage is already the bottleneck: naive training reaches ~3% of the 4×4 eval positions (ladder results below). A greedy frozen snapshot plays the same move in a given position every time, so it would narrow coverage further.
  - *The cost, for the report:* A's target bootstraps through the opponent's actual reply, so A learns values against an opponent that plays a random move with probability ε (0.1 late in training), not against its best play. N's target takes the max over the replies, so the opponent's ε only changes which positions N sees. This is why A's loss is ~5× N's (ladder results below).
  - ε is separate from pool sampling. ε is rolled every move, for both sides. `pool_p_latest` is rolled once per group per round and picks which network plays. The untrained game-0 snapshot isn't a random player: its weights are random but fixed, so it plays the same arbitrary move in a given position every time.
  - Evaluation is greedy for every network (ε = 0, §4.7), and its variety comes from the opening bank. `learner_score` comes from training games with ε on, so it isn't an eval score.
- **Naive:** opponent = the current online network.
- **Pool:** add a frozen copy every checkpoint interval (keep all). Each round, split the B games into 8 groups. Each group's opponent is the latest network with p = 0.5, otherwise one drawn uniformly from past snapshots. (MADRID uses checkpoints only *after* training, so it doesn't prescribe a training-time sampling rule. This 50/50 mix is a common default; if you want a cited rule, check how the TiZero paper, its ref. [29], samples its self-play opponents.)
  - *Implemented Nov 24 (`pool.PoolSampler`).* Snapshots are loaded back from the checkpoint files (D8), so the pool is exactly the saved checkpoints, and they're frozen (eval mode, no gradients). They play with the learner's current ε. Two groups that draw the same snapshot get the same object, so their games share one forward pass. Each log row adds `pool_size` (snapshots available since the last eval point) and `opp_past_frac` (the fraction of groups that played a past snapshot, ≈ 1 − `pool_p_latest`). Tests cover the mix for p = 0, 0.5, 0.8 and 1, uniform draws, frozen weights, ε, and batching. Seven planted bugs were all caught, including "snapshot = the live network", which would silently turn the pool into naive play.
- Log one JSONL line per eval point: games, grad steps, wall time, ε, mean loss, mean max-Q, score vs each reference opponent (+ Wilson CI), self-play score (D5), 4×4 accuracy (+ Q-vs-solver MSE for N), 6×6 endgame accuracy.
  - *Implemented Nov 24* (`train.train`, `evaluate.evaluate_checkpoint`). Each row also has `buffer` (replay size), `pool_size` and `opp_past_frac` (pool runs), `grad_norm` (before clipping), `plies_per_game`, `transitions_per_game`, `learner_score` (training games), `mean_target`, and `q_corr_4x4`, the Pearson correlation of Q with the exact values. Unlike the MSE, it ignores scale, so it shows whether Q ranks moves correctly before its magnitudes are right. Training stats are means since the previous eval point. `epsilon` is the ε the learner actually used. Eval points land exactly on multiples of `eval_every` (the round before one is cut short), so `games`, `eval_every` and `parallel_games` must all divide by `pool_groups`.

**Debugging ladder.** Get each rung working before the next. Rung 1 is also a useful "stationary MDP" reference point for the talk.
1. A vs a **fixed random opponent**: plain single-agent DQN on a stationary MDP. It should beat random ≥ 95% quickly *from the start position* (see the bars below).
2. A-naive self-play.
3. N-naive self-play (check Q against solver values).
4. Pool sampling for both.

*Rung 1 setup (Nov 24).* `--sampling random` is a debug-only value (`config.DEBUG_SAMPLINGS`), never swept. Only the learner's moves are stored (`pool.FixedSampler.store_opponent_moves = False`). The fixed opponent's moves would be transitions whose environment is the learner, which keeps changing, so the MDP would no longer be stationary. The one network would also be fitting values against two different opponents. Rung 1 is A only: N needs both sides' moves, since its bootstrap states are the opponent's positions.

*Bars for 4×4, from an exact solve against random (Nov 24, `solver.solve_vs_random_4x4`, tests in `tests/test_solver.py`).* Against a random opponent the best policy is expectimax, not π\*. Exact expected scores, each start played from both sides:

| Player vs random | 4×4 bank | Start position |
|---|---|---|
| Random | 50.0% | 50.0% |
| π\* (minimax-perfect) | 77.8% | 88.1% |
| Best possible (expectimax) | **83.4%** | **98.0%** |

So "≥ 95% vs random" can only apply from the start position. On the 4×4 bank even the best possible player scores 83.4%: four random plies leave about four decisions per side, and many openings are lost however you play. The Tue Nov 24 bar "≥ 90% vs random" fails for π\* itself in both columns, so for rungs 2–3 it becomes "close to π\*". On 6×6 and 8×8 the ≥ 95% intuition is fine; random is far weaker there (§4.3).

*Results (Nov 24, 4×4, seed 0, 30k games, `mps`).* Logs are in `runs/ladder/`; `scripts/ladder_check.py` recomputes the exact columns from the final checkpoints. "Self-play positions" are the ~200 distinct positions with ≥ 2 legal moves that the final net reaches playing itself (ε = 0.05) from the start, i.e. where its training data comes from.

| | Rung 1: A vs random | Rung 2: A-naive | Rung 3: N-naive |
|---|---|---|---|
| Exact score vs random: start / bank | 96.7% / 74.2% | 95.2% / 71.8% | 91.8% / 70.3% |
| Minimax accuracy: self-play positions / all 7,912 (chance 49.4%) | 92.0% / 72.9% | **99.0%** / 72.6% | **97.9%** / 74.8% |
| Q corr with minimax values: self-play positions / all | 0.67 / 0.38 | **0.87** / 0.40 | **0.82** / 0.41 |
| Final TD loss | 0.022 | 0.015 | 0.003 |
| Wall time (rungs 2–3 ran at the same time) | 2¼ min | 5½ min | 5½ min |

- **Rung 1 passes.** From the start it scores 96.7% (best possible 98.0%). On the positions it reaches against random, it picks a best-vs-random move 94% of the time, and its Q matches the exact values of its MDP (corr 0.80).
- **Rungs 2–3 pass on the machinery.** Where their data comes from, both nets play the minimax move ~98–99% of the time, and Q correlates 0.82–0.87 with the exact values. The negamax target is right, and the D2 cutting is too.
- **The whole-set numbers are a coverage finding, not a bug.** Naive self-play at ε = 0.05 keeps replaying a few lines from the start: ~200 distinct decision positions out of 7,912. Off those lines Q is barely informative (corr ~0.4, MSE ~0.96, about what Q = 0 would score). So 4×4 accuracy plateaus around 73–75% by ~10k games. That's above chance, but far from the ~98% the nets reach on their own lines. This is H1–H2's narrow-distribution story in miniature. Pool sampling (rung 4) should widen coverage if anything does.
- **Value propagation is slow.** Mean Q in rung 1 rose from 0.25 at 11k games to 0.79 at 26k. With γ = 1, a value moves back one decision per target-net update, and a 4×4 run gets only ~11–23 updates (`target_update_every: 1000`). Changed to 250 on Nov 24, below and §4.5.
- A's loss is ~5× N's because A's targets include the opponent's ε-greedy reply, which is noise to the learner. N's target depends only on the position.

*Rerun with `eps_end: 0.1`, `target_update_every: 250` (Nov 24, `runs/ladder-tuned/`, seed 0).* Means over the last 10 eval points, baseline → rerun:

| | Accuracy, all 7,912 | Q corr, all | Score vs positional | Score vs random |
|---|---|---|---|---|
| Rung 1: A vs random | 74.3% → 73.9% | 0.39 → 0.39 | 58.5% → 57.3% | 72.6% → 72.6% |
| Rung 2: A-naive | 73.8% → 75.5% | 0.41 → 0.43 | 55.6% → 60.5% | 71.6% → 73.8% |
| Rung 3: N-naive | 75.8% → **78.5%** | 0.43 → 0.47 | 56.3% → 59.1% | 70.8% → 72.8% |

- **Faster early learning comes from `target_update_every`.** ε is nearly identical in both runs for the first 6k games (it decays to `eps_end` over the first 20%), so early gaps are the target update's doing. N's accuracy at 2k games went from 57% to 71%, and at 5k from 72% to 79%. Rung 1's mean Q at 5k went from 0.03 to 0.39, the faster value propagation predicted above. No instability: losses are similar, and nothing collapsed.
- **Late gains in the self-play rungs are modest (+2–3 points accuracy, +3–5 vs positional) and can't be split between the two knobs.** This is one seed, and within-run jitter is ~±1 point.
- **ε = 0.1 widens coverage only a little.** In 8,000 self-play games from the final nets, about one buffer's worth, the eval-set positions reached go from ~150 (1.9%) at ε = 0.05 to ~220–270 (2.8–3.4%) at ε = 0.1, before D4 augmentation. The narrowness is structural: one start position and a nearly deterministic policy. The knobs don't fix it; it stays a property of naive self-play for the pool comparison to address.
- **Decision (Nov 24): adopt both, on every board** (§4.5). `runs/ladder/` (old settings) vs `runs/ladder-tuned/` (new) is a one-seed preview of E7 on 4×4. Keep both directories: `runs/` is not in git. `make ladder` now writes to `runs/ladder-tuned/` and refuses to replace an existing run, so the baseline can't be overwritten by accident.

*Rung 4: pool sampling (Nov 24, current settings, `runs/ladder-tuned/`, seed 0), against rungs 2–3 rerun with the same settings.* Training-style coverage counts the eval-set positions reached in 8,000 games (about one buffer) from the final net at ε = 0.1. For naive that's the net against itself; for pool, half against itself and half against a uniformly drawn checkpoint of its own run.

| Last 10 eval points | A-naive | A-pool | N-naive | N-pool |
|---|---|---|---|---|
| Accuracy, all 7,912 | 75.5% | 75.4% | 78.5% | 77.9% |
| Q corr with minimax, all | 0.43 | 0.44 | 0.47 | 0.47 |
| Score vs positional | 60.5% | 59.3% | 59.1% | 60.7% |
| Minimax accuracy on own self-play positions (final net) | 97.7% | 96.6% | 96.4% | 97.6% |
| Training-style coverage of the eval set | 3.4% | **5.1%** | 2.8% | **4.0%** |
| `opp_past_frac` (target 0.5) | — | 0.501 | — | 0.491 |
| Wall time (two runs sharing the GPU) | 4¾ min | 5½ min | 5½ min | 5¾ min |

- **Rung 4 passes.** The pool behaves as designed: ~50% of groups play past snapshots, and the pool reached 30 snapshots by game 30k. Both pool runs learn their own positions as well as the naive runs do.
- **On one seed, pool ≈ naive on every 4×4 metric**, although pool training reaches ~1.4–1.5× more eval positions. The extra positions mostly come from games against weak early snapshots, and on 4×4 they don't buy accuracy. One seed can't separate the conditions (within-run jitter is ~±1 point). E1's 5 seeds will, and "more coverage without more accuracy" is worth watching for.
- `opp_past_frac` ≈ 0.5 confirms D2's dilution arithmetic. Half of A-pool's games are against past snapshots, and in each of those, only the learner's side has a snapshot as its environment, so ~25% of transitions do.
- The self-play score sits at 0.50 in all four conditions: F3's flat line, already visible on 4×4.


### 4.7 Evaluation protocol (`evaluate.py`, `regret.py`)

**Standard metrics**
- **Opening banks:** 4×4: all 120 distinct positions after 4 plies. 6×6 and 8×8: 100 distinct positions after 6 random plies (seed 0, saved in `data/`). Each is played with both colors; agents play greedy (ε = 0).
  - *Revised Nov 23 (was 2 plies on 4×4, 4 plies on 6×6/8×8).* Shallower banks have too few genuinely different openings. Mirror images and rotations of an opening are the same opening to a symmetric player, and a net trained with D4 augmentation is close to one. At 2 plies, 4×4 has 12 positions but only 3 up to symmetry, and its 24-game matches gave ±20-point intervals. At 4 plies, 6×6 and 8×8 have 236 positions (60 up to symmetry), and a 100-position sample held only 49 different ones. The revised banks hold 31 (4×4) and 97–99 (6×6/8×8) different openings. The cost is more random moves before the agents take over, which is harmless: every opening is played from both sides, so a lopsided opening favors each player once.
- **Score** = (wins + 0.5·draws) / games, with a 95% Wilson interval.
- **Randomness** *(noted Nov 26)*. One generator per run (`np.random.default_rng(seed)` in `train.seed_everything`) drives self-play and every eval point. Eval points continue the stream; nothing is reseeded. Eval uses it only to break ties and for the random player's moves. So net-only metrics (4×4 accuracy, endgame accuracy) are deterministic in practice: the backfill, with its own generator, reproduced them exactly. So are net-vs-net matches (the self-play score, cross-play): a 4×4 and a 6×6 within-run round robin came out identical under generators 0, 1 and 2 (Nov 27), so `crossplay.py`'s fixed seed 0 doesn't matter. Scores vs greedy and positional, whose players tie often, moved by up to 4–5 points across five generators on one 6×6 checkpoint (SD ≈ 0.02, the binomial noise of a 200-game match). Eval also consumes draws, so changing evaluation (the endgame set, the opening bank, another reference player) changes the training after it: a run reproduces only from the same seed, config and eval settings. A generator per eval point (`[seed, games]`, as `scripts/backfill.py` uses) would decouple the two, but switching now would break P8's reuse as E6's A-naive seed 0, so it stays.
- **Per-run summary:** final score (mean of the last 10 eval points; ~~3~~ until Nov 27) · peak · max drawdown after the peak · forgetting events (drops > 10 points below the running max) · Spearman ρ between self-play score and score vs positional.
  - *Implemented Nov 24* (`evaluate.summarize_run`, tested on hand-computed curves).
    - **Final: last 10 eval points, not 3** *(decided Nov 27, after E2; `evaluate.FINAL_POINTS`)*. The reason is noise, not which condition it favours. On E2's plateau one eval point varies with SD 0.020 (a 200-game match), so a 3-point mean has SE ≈ 0.012, more than the differences T1 compares, and it gave pool − naive the opposite sign from the 200k–400k means. A 10-point mean halves that (≈ 0.006). It applies to every board: 4×4 21k–30k games (the window E1's §4.8 table already used, so T1 and that table now agree exactly), 6×6 310k–400k, 8×8 820k–1M. The conclusions are the same either way. In the report, define final as the last 10 points and say it was changed after E2 for this reason.
    - **Max drawdown:** the peak minus the lowest value at or after it.
    - **Forgetting event:** each time the value falls strictly more than 10 points below its running max. A stretch spent below counts once; recovering and falling again counts again.
    - **Spearman ρ:** over the eval points that have a self-play score (so not game 0), minus the first of them. *(Decided Nov 25.)* That first point is always the first checkpoint (1k games on 4×4, 10k on 6×6) vs the untrained net. It scores ~0.97–0.99 while the external metric is at its lowest, so it says nothing about tracking strength, yet on its own it made ρ 0.05–0.09 more negative. Dropping it is the conservative choice for H3, and doesn't change H3's verdict (ρ is far below 0.7 either way).
    - **On 4×4 the metric is `accuracy_4x4`, not score vs positional.**
    - **Caveats for the report:** with noisy evals, "peak" is biased upward (it's the max of noisy points), so "max drawdown" is too. And a 10-point threshold never fires on 4×4 accuracy, which moves by ~3 points after the peak (E1: 0 events in all 20 runs).
- **Cross-play matrix:** 15 evenly spaced checkpoints per run, round robin over the opening bank.
  - *Two kinds of round robin (Nov 27), on every board (4×4 E1, 6×6 E2, 8×8 E6):*
    - **Within a run:** that run's 15 checkpoints. Does an earlier checkpoint beat the final one (H2), and did the self-play score miss it (H3)? On 4×4 this is where E1's post-peak accuracy decline would show up in play, if it does. 6×6 shows no decline, so there it tests for hidden non-transitivity. 8×8 also includes P8's question: does an early checkpoint beat the final one, given the fall vs greedy? *(Nov 27: the evenly spaced set already holds 20k, which scored the same vs greedy as 40k–80k (0.915 vs 0.907–0.917), so no extra checkpoint is needed.)*
    - **Across runs:** every run's final checkpoint in one round robin (E1: 20, E2: 12 or 20, E6: 4). This is a direct head-to-head between pool and naive agents (H1) and between A and N agents (the target effect). It's more sensitive than scores vs fixed references, which saturate on 6×6.
  - Cost (CPU, 1 thread): one 200-game 6×6 match takes ~0.4 s, so E2's across-run round robin takes under a minute, and the within-run ones ~40 s per run. 8×8 is ~2 s per match, so ~4 min per run. 4×4 takes seconds.
  - *Implemented Nov 27* (`evaluate.crossplay_matrix`, `scripts/crossplay.py`, `make crossplay EXPS=...`).
    - **Matrix:** `M[i, j]` = score of `i` against `j`, the `play_match` score over the eval opening bank (each opening once with each player moving first, greedy). Each pair plays once, and `M[j, i]` is the same games scored for the other side, so the two add to 1 exactly. The diagonal is NaN.
    - **Within-run checkpoints:** 15 evenly spaced from the first trained checkpoint to the final one; index `i·(n−1)/14` rounded half up in integers. The untrained net is left out: every checkpoint beats it, so it would waste a slot. E1: 1k, 3k, …, 13k, 16k, …, 30k. E2: 10k, 40k, 70k, 90k, …, 400k. E6: 20k, 100k, 160k, 240k, …, 1M.
    - **Outputs:** `runs/<exp>/<cond>/seed<k>/crossplay.json` (within) and `runs/<exp>/crossplay_finals.json` (across). Each records the players, with a hash of each checkpoint file. A file is recomputed only when its players change (a new seed, a retrained run), or with `--force`. Unfinished runs are skipped, and so is the across matrix while any run is unfinished. `--overwrite` on a run deletes its `crossplay.json`, like its backfill.
    - **No batching across pairs.** Sending every pair through one `play_games` call wouldn't help: on the CPU a forward pass costs the same per position at batch 100 as at 4,000, and 4 torch threads are no faster than 1. Parallelism is one process per round robin (`--jobs`, default 4).
    - **Start-position matrix** *(added Nov 27, file format 2)*. Each file also holds `"start"`: the same round robin played from `engine.initial` alone, `crossplay_matrix` with that one opening. The bank starts every game at ply 4 (4×4) or ply 6 (6×6, 8×8) after random moves, so it never tests a net's own opening, and the start-position games do.
      - **Two games a pair, so it averages over checkpoints.** From the start, greedy nets play one deterministic game per colour, and that game flips with tiny weight changes (§4.8 E3 results). Within a run, it uses the same 15 checkpoints at 2 games a pair, so single cells are noisy and only row means and averages are worth reading. Across runs, it is the mean of `--start-checkpoints` (default 5) round robins: every run's last checkpoint against the others' last, then second-to-last against second-to-last, and so on, so 10 games a pair. The untrained net is never used.
      - **Bookkeeping:** `"start"` records `players[k][i]`, player i's checkpoint in the k-th round robin, with hashes, plus `score` (the mean) and `games_per_pair`.
      - **Recomputing:** a file is also recomputed when those players change or its `format` isn't the script's `FORMAT`. Recomputing E1 and E2 for format 2 reproduced every bank matrix exactly (the games are deterministic).
      - **Board:** on 4×4 the across-run version carries almost no information. 4×4 is a White win and the late nets convert it, so White wins nearly every start-position game and E1's condition averages are 0.496–0.504. Within a run, early checkpoints don't convert it, so there the final checkpoint does score above 0.5.
    - **Tests:** `tests/test_crossplay.py` and the cross-play tests in `tests/test_evaluate.py`. Twelve planted bugs were all caught: an unmirrored cell, self-play on the diagonal, each pair played twice, the untrained net included, rounding down, no checkpoint hash, unfinished runs counted as finished, a tie counted as a win, the wrong final checkpoint, games per pair halved, a stale file surviving `--overwrite`, transposed blocks. For the start-position matrix (Nov 27), ten more were caught too:
      - start checkpoints shifted one back;
      - start games played through the bank;
      - only the last checkpoint used, not the average;
      - old formats or changed start players not recomputed;
      - within-run start using other checkpoints;
      - the untrained net included;
      - start condition averages read from the bank matrix;
      - the final checkpoint's start score taken from the wrong side;
      - start games per pair halved.

**Position-level checkpoint regret (adapted from MADRID, Samvelyan et al. 2024)**
MADRID uses 48 checkpoints saved during TiZero's training, plus 3 heuristic bots, as reference policies. It finds starting states ("levels") where swapping a reference policy in for the target does better against the target than the target does against itself. Their regret, `V(π_R, π_T) − V(π_T, π_T)`, is **cross-play minus self-play**, which is the same idea as H3. The Othello adaptation:

- **Level θ** = a board position with a side to move. `V^θ(X, T)` = final outcome (+1/0/−1) for the side to move when X plays that side and the target T plays the other. With greedy agents each V is a single deterministic game, so no repeats are needed (MADRID needed 4 because football is stochastic).
- **Regret** `reg_R(θ) = V^θ(R, T) − V^θ(T, T)` ∈ {−2,…,2}. It is positive when a reference R handles θ better than T does.
- **Reference sets** (D8):
  - **Self-history:** every checkpoint from T's own run. Positive regret means *T forgot how to handle θ*. This is the direct forgetting measure, but it is biased toward pool agents.
  - **Common held-out set:** the 3 heuristic players + every 5th checkpoint from all runs *except T's own*. This is the same set for every T and is the fair comparison across conditions.
- **Positions:**
  - 4×4: the full accuracy eval set (enumerable).
  - 6×6: 2,000 positions sampled from games among reference players and checkpoints, spread across game phases (8–28 empties).
  - No MAP-Elites search is needed at this scale. Keep MADRID's *grid* only for visualization: bin positions by (empties × disc differential).
- **4×4 bonus (something MADRID can't do):** you have the true π\*, so compute **true regret** `V^θ(π*, T) − V^θ(T, T)` and check how much of it the checkpoint references recover. This answers the question "are checkpoints a good proxy for the optimal policy?"
- **Summary numbers per final agent:** fraction of positions with any positive-regret reference · mean max-regret · regret by reference index.
- *`regret.py` implemented Nov 27* (the module; the E5 runner followed Nov 28, below; F7/F8 are next).
  - **Values and regret:** `position_values` plays one batched game per position, with X on the side to move. `regret_matrix` gives int8 regrets in −2..2 and can reuse a passed-in V^θ(T, T), so the reference sets share it. `true_regret_4x4` uses `solver.PerfectPlayer`.
  - **References, decided Nov 27:**
    - The untrained net is never a reference. It's an arbitrary fixed policy, not a point in training, and `crossplay.py` leaves it out too.
    - Self-history is every trained checkpoint before the final one. The final one is T itself, whose regret is 0 by definition.
    - "Every 5th" in the held-out set counts back from each run's final checkpoint, so every final is in. That's 30k, 25k, …, 5k on 4×4 and 400k, 350k, …, 50k on 6×6.
    - Per target: E1 has 29 self-history and 3 + 19 × 6 = 117 held-out references; E2 has 39 and 3 + 11 × 8 = 91.
    - The random player is the one stochastic reference, and its V is a single draw.
  - **6×6 positions** (`data/regret_positions_6x6.json`, built Nov 27 with `build_data.py regret-positions`): 2,000 distinct non-terminal positions, 95–96 at each empty count from 8 to 28. Disc differential runs from −20 to +16.
    - **Source:** games between pairs of random, greedy and positional players, with each move uniformly random with probability 0.25. Games continue until every level has its quota (at least 500 games), then each level's quota is drawn uniformly.
    - **No checkpoints, unlike the earlier plan,** so the set favours no run or condition.
  - **Summaries:** `summarize` gives frac_positive, mean_max and by_reference. The first two grow with the number of references, so compare them only at equal reference counts. `regret_grid` gives mean max-regret per (empties × disc differential) cell.
  - **Cost (CPU, 1 thread, measured Nov 27):**
    - 6×6: ~3.6 s per reference per target over the 2,000 positions, so ~8 min per target and ~25 min for E2 at 4 processes.
    - 4×4: ~2 s per reference per target over the 7,912 positions, so ~5 min per target with true regret and ~25 min for E1.
    - E2+ changes E2's held-out set, so E2's regret is recomputed then.
  - **Tests** (`tests/test_regret.py`, checked against the exact 4×4 solve):
    - π\* on both sides ends in V\*(θ).
    - π\* as X never does worse than V\*, and as T never lets X do better, with strict cases, so the sides can't be swapped unnoticed.
    - White-to-move copies give the same values.
    - Fourteen planted bugs were all caught.
- *E5 runner implemented Nov 28* (`scripts/regret.py`, `make regret EXPS="e1-4x4 e2-6x6"`; built like `crossplay.py`).
  - **One target per run:** its final checkpoint, over the board's positions (4×4: the 7,912 of the accuracy eval set; 6×6: the 2,000 of `data/regret_positions_6x6.json`; 8×8: none, so it is skipped). `--positions` gives another set for any board.
  - **Output:** `runs/<exp>/<cond>/seed<k>/regret.npz` holds:
    - V^θ(T, T);
    - both reference sets' names and int8 regret matrices (one row per reference);
    - on 4×4, the true regret;
    - each position's empties and disc differential, for the grid;
    - a JSON `meta` with the target, every reference and the positions (each with a hash), plus a summary.

    `regret.load_regret_file` reads it, with no pickle.
  - **Recomputing**, as in `crossplay.py`:
    - A file is recomputed only when its target, references or positions change, its format is old, or with `--force`.
    - Checkpoints are matched by a hash of their contents and positions by a hash of the boards, so the same set under another path counts as unchanged.
    - So E2+'s new runs, which join every E2 target's held-out set, trigger the recompute automatically.
    - The held-out set depends on every run, so an experiment with an unfinished run is skipped whole. `--overwrite` on a run deletes its `regret.npz`.
  - **Randomness:** the random reference and π\*'s tie-breaking are the only draws. Each part (V(T, T), self-history, held-out, true) has its own generator, `default_rng([0, i])`, so no part depends on which ran first.
  - **Printed summary per target:** each set's share of positions with any positive regret and its mean max. On 4×4 also the share with true regret > 0, and how many of those some reference also finds.
  - **Tests** (`tests/test_regret_script.py`): every array equals `othello_rl.regret` run directly on the same checkpoints with the same generators, plus skipping, recomputing, worker processes and the summary. 12 of 13 planted bugs were caught. The miss gives π\* the V(T, T) generator instead of its own: a different but equally valid tie-break sample, which on the tests' 40 positions changed no result.
  - **Shared code:** `is_finished` moved from `crossplay.py` to `rundir`. `regret.self_history_checkpoints` and `heldout_checkpoints` now pick the references without loading them, so the runner can hash them first.

### 4.8 Experiments

| ID | What | Runs | When |
|---|---|---|---|
| E0 | 4×4 supervised sanity check: fit the net to exact solver values (separates RL bugs from capacity issues) | 1 | Nov 24, only if stuck |
| E1 | 4×4 2×2 | 4 × 5 seeds = 20 (minutes each) | ~~Launch Nov 25~~ Done Nov 24: 20/20 runs in 26 min (results below) |
| P | 6×6 pilots, 400k games (their curves set E2's budget) | 4 × 1 seed | Launch Nov 25 on the laptop GPU (~6–7 h sharing it with P8). No endgame accuracy during training: backfilled from their checkpoints on Nov 25 (`make backfill EXPS=pilot-6x6`, ~2 s per run on the CPU) |
| E2 | 6×6 2×2 | 4 × 3 seeds = 12 | 400k games (decided Nov 25). Chained with E6: `caffeinate -i sh -c 'make sweep-6x6 && make sweep-8x8'`. **Done Nov 26:** launched 01:42, finished 20:37 (18 h 55 min; 6.0–6.4 h per run, 4 at a time; the estimate was ~16½ h). Every `meta.json`: commit 6b040df, clean. Results below |
| E2+ | *(Should, if time)* E2 extension: seeds 3–4 of the same 2×2 | 4 × 2 seeds = 8 | Decided Nov 27, after seeing seeds 0–2 (pool's +0.8 endgame points had p = 0.14). On the GPU once E6 has finished: `make sweep-6x6-extra`, ~13 h. It trains from a git worktree of E2's commit 6b040df, so the code is E2's by construction and `meta.json` records that commit (smoke-tested Nov 27). **Rules, fixed now:** run both seeds whatever any interim log shows; analyse once, at 5 seeds; no further extension. The report gives the 5-seed numbers and says the extension came after 3 seeds; the 3-seed results stay in §4.8. **Done Dec 1:** the user launched it Nov 30 18:04 (`caffeinate -i make sweep-6x6-extra` in `tmux`); it finished Dec 1 06:22, after 12 h 18 m, 8/8 clean. Every run reached 400k games with 41 checkpoints and finite losses throughout, and every `meta.json` is at 6b040df, clean. The 5-seed analysis (`make crossplay`, `make regret`, `make figures`, all with `EXPS=e2-6x6`) ran Dec 1. Results are in §4.8 under "E2 at 5 seeds" and in the 5-seed parts of E3 and E5 |
| E3 | Cross-play round robins *(revised Nov 27)*: within each run (15 checkpoints) and across runs (every final checkpoint of an experiment), §4.7 | — | CPU only, minutes per experiment (`make crossplay EXPS=...`). **4×4 and 6×6 done Nov 27** (results below); 8×8 within runs done Nov 28 for E6 and Nov 30 for E8, and across all 8 runs Nov 30 (§4.8 E8 results); E2's across matrix again after E2+ (the 3-seed one stays here) |
| E5 | Checkpoint regret (self-history + held-out; + true regret on 4×4) | — | ~~Dec 2 (4×4) / Dec 4 (6×6)~~ **Done Nov 28 on 4×4 and 6×6** (`make regret`, results below). E2's again after E2+, which changes its held-out set |
| E4 | *(Could)* ~~A-naive replay-buffer ablation (¼ size)~~ Replay-buffer size, or pool mix 80/20. *4×4 part done Nov 24 (`make replay-4x4`): a buffer that keeps every transition removes E1's post-peak decline (results below). A 6×6 version, if any, waits for the pilots* | 3 seeds | Only with spare compute |
| P8 | *(Could)* 8×8 pilot: A-naive, 1M games (`make pilot-8x8`) | 1 | Launched Nov 24 alongside P (gate 1 passed Nov 24). **Done Nov 25 in 22h09m:** ~0.90 vs positional from 200k games on (final 0.88), while the score vs greedy fell from 0.92 to ~0.68 |
| E6 | *(Could)* 8×8 A pair: A-naive vs A-pool on the frozen code (`make sweep-8x8`) | 2 × 2 seeds; A-naive seed 0 is P8 | 1M games (gate 2 passed Nov 25). Started Nov 26 20:37 when E2 finished (same chain): 3 new runs sharing the GPU. 44–60% done after 17 h, so ~1½ days in all. **Done Nov 28 08:48:** 28.8–36.2 h per run, all four at 1M games |
| E8 | *(Planned Nov 27; launched Nov 28 after E6, ahead of E2+ by the user's choice)* 8×8 N pair: negamax-naive + negamax-pool (`make sweep-8x8-negamax`), on E6's code (commit 6b040df, E2+'s worktree), into `runs/e6-8x8` so the round robins and figures cover all 8 runs | 2 × 2 seeds | 1M games, P8's config, `--target negamax`. ~2 days with four sharing the GPU. **Launched Nov 28 09:37** (`caffeinate -i make sweep-8x8-negamax`): all four `meta.json` at 6b040df, clean. **Finished Nov 30** after 43 h 34 m, with 0 failed. **Smoke run passed (Nov 27):** both N arms ran 160 games on the CPU from the worktree, with a small replay buffer to spare E6's memory, both evals and checkpoints at 0/80/160, finite losses, and `meta.json` at 6b040df, clean. That covers the 8×8 negamax path, which no run had exercised. **Pre-registered (Nov 27; questions confirmed by the user and test details fixed Nov 28, before launch; the user confirmed the test details the same day, before any N result was looked at):** see the E8 plan below |
| E7 | *(Could)* Settings comparison: rerun with the pre-Nov-24 settings (`eps_end` 0.05, `target_update_every` 1,000) on the same code, compared with E1 / P. 4×4: `make sweep-4x4-old` (all 4 conditions × 5 seeds, ~5 min per run on `mps`). 6×6: `make pilot-6x6-old` (1 seed per condition, GPU hours) | 20 (4×4) + 4 (6×6) | 4×4 any time after E1 launches; 6×6 only with spare compute, never ahead of E2 |
| E9 | *(Planned Nov 30, the user's request; exploratory, with the analysis fixed before running)* Match against a classic search engine: Lievaart's 1987 IOCCC Othello program, the engine behind hewgill.com/othello. See the E9 plan below. *(Port and parity check done Nov 30. Main result run Dec 2; the 8-run comparison, the original program and the "if time" levels 4–5 run Dec 4. Complete.)* | the demo's two finals, plus all 8 finals at Hard | CPU only, ~1 h of play plus ~3 h to build. Later Nov 30 or after |
| E10 | *(Dec 4, the user's request, after a classmate asked how the agents do against perfect play; exploratory)* The agents against Takizawa's weak solution of 8×8 Othello (perfect play draws). See the E10 notes below. *(Built Dec 4: `make perfect-play` → `tables/e6-8x8/perfect_play.{txt,json}`; F11 and F12 from `make figures EXPS=e6-8x8`.)* *(Added Dec 14, the user's request: the endgame of real games graded exactly with Edax. `make endgame-grading` → `tables/e6-8x8/endgame_grading.{txt,json}`; F14.)* | every checkpoint of the 8 runs on the line; the site's 4 stages of August and Nash; the 8 finals in playouts | CPU only, ~90 s at 6 jobs (~30 s of it solving the line's last 18 positions) |
| E11 | *(Planned Dec 4, the user's request; built and run Dec 14, the user's go-ahead; exploratory)* Matches against **Edax**, a strong open-source Othello engine: from the start and from the opening bank, over a ladder of Edax levels. Later, and separately, for personal exploration: Edax games as training data. See the E11 plan and results below. *(`make edax`, then `make edax-ladder` → `tables/e6-8x8/edax_ladder.{txt,json}`.)* | the site's two finals (the Dec 4 plan said all 8; the ladder fixed Dec 14 takes the two) | CPU; ~54 min at 4 jobs while another run shared the CPU, ~2.6 h of CPU in all |

*E8 plan (Nov 27; pre-registered before launch. The user confirmed the questions on Nov 28, and the test details below were fixed the same day, before launch. The user confirmed those too, the same day, before any N result had been looked at.)* E8 completes the 8×8 2×2 with two seeds per arm. Its analyses are fixed now, before any N run exists:
- **The test, for both questions.** An exact permutation test over the 70 ways to split the 8 runs 4/4.
  - **One-sided, α = 0.05.** The direction is predicted before any data: Q1's by 4×4 and 6×6, Q2's by D1.
  - **p** is the share of the 70 splits whose statistic is at least as extreme in the predicted direction, the observed split included. It moves in steps of 1/70.
  - **The bar:** p ≤ 3/70 ≈ 0.043, so the true split has to be among the 3 most extreme. Two-sided, only the single most extreme would pass (2/70 ≈ 0.029; 4/70 ≈ 0.057).
  - **One test per question,** so no correction across them.
- **Q1, the target effect on the full board (primary).** This is the analysis already run on 6×6 (E3, `crossplay.py`).
  - **Statistic:** the mean score of the N runs against the A runs over the 16 N-vs-A cells of the across-run matrix from the starting position (each cell is the mean of the 5 round robins over the last 5 trained checkpoints, §4.7).
  - **Why the start matrix is the primary one.** On 6×6 the start result (0.647) was an exploratory find, so this is its test on independent runs. It is also the game actually played on 8×8. The bank effect was ~1 point on 4×4 and 6×6, which 4 runs against 4 can't detect.
  - **Secondary:** the same test on the opening-bank matrix of finals. It is reported as supporting evidence, not used for Q1's conclusion.
- **Q2, the greedy drop (mechanism).**
  - **Statistic:** each run's drop is its mean score vs greedy at 40k–100k games (4 eval points) minus its mean over its last 10 eval points (820k–1M), so it is positive when the score falls. The statistic is the A runs' mean drop minus the N runs' mean drop.
  - **The A runs:** all four drop, by 0.211–0.289 (mean 0.237), from 0.88–0.93 to 0.64–0.71.
  - **Prediction from D1:** N drops less. N's target is the minimax value, whatever the opponent, while A learns a best response to its own recent selves, which is exactly what could leave it open to a simple heuristic.
  - **Also reported, per run:** the early and late levels themselves. A smaller drop from a lower start isn't robustness: "N is harder for greedy to exploit" needs N's late level to be higher too.
  - **Either outcome is a finding.** If N drops as much, the drop belongs to self-play DQN on 8×8, not to the A target.
  - **What the drop is** *(Nov 28, from E6's within-run round robins, §4.8 E3 results; this changes the reading, not the test)*: not forgetting. The A finals beat their own 100k checkpoints 0.93–0.98, so Q2 is about how exploitable by a simple heuristic each target leaves a much stronger player.
- **Rules,** as for E2+:
  - All four runs train to 1M games whatever the logs show. The logs are watched only for crashes and non-finite losses.
  - Each test runs once, after all 8 runs have finished.
  - No extension: no more seeds or games.
- **Why both N arms, not N-naive alone.** It isn't because N-pool looked strongest on 6×6: that ranking was within noise (permutation p = 0.45). Sampling showed no effect on 6×6 in bank play or as an interaction, so Q1 and Q2 pool over the sampler. With N-naive alone, the comparison would be 2 N runs against 4 A runs. Its smallest attainable p would be 1/15 ≈ 0.07, so no outcome could be significant. With both arms it is 4 against 4.
- **Descriptive only:** N-pool vs N-naive (2 against 2) and the 8×8 H4 interaction, reported with that caveat.
- **Also:** more candidates for the demo's 8×8 agent (§5.3). The strongest final in the across-run round robin is the natural pick.
- **Mechanics:**
  - E6's across-run round robin waits until all 8 runs finish, since `crossplay.py` skips it while any run is unfinished. The within-run ones don't wait.
  - E8 runs before E2+ (the user's call, Nov 28), so F9 has a better chance of making the Dec 7 deck. E2+ (~13 h) follows on the GPU when E8 finishes.
  - *Tests implemented Nov 28, while E8 trains* (`scripts/e8_tests.py`, `make e8-tests`). Writing them before any N run finished means nothing about the analysis is chosen after seeing results.
    - **It refuses to run early.** It checks that the experiment has 4 env and 4 negamax runs, that all are finished, and that `crossplay_finals.json` is current by `crossplay.py`'s own skip rule. It does this before reading any score, so it can't show a partial result. On `runs/e6-8x8` today it stops at "4 of 8 runs unfinished".
    - **Output:** the three tests (Q1 primary, Q1 secondary, Q2), each with its statistic, p as a count of the 70 splits, and whether it meets the bar. Also each group's early and late greedy levels, and a per-run table: early, late, drop, and score vs the other target's runs from the start and from the bank. Written to `tables/e6-8x8/e8_tests.{txt,json}`.
    - **The permutation test** is `evaluate.permutation_test`. It enumerates every relabelling and counts ties as at least as extreme. It reproduces E2's 6×6 start result exactly (0.647, p = 7/924 = 0.008, and 0.511 from the bank). It also matches `scipy.stats.permutation_test`'s exact mode on both statistics.
    - **The drop windows** are written out (40k, 60k, 80k, 100k, and 820k to 1M every 20k), and a log without exactly those points is an error. On E6's four A runs they reproduce the plan's drops: 0.211–0.289, mean 0.237.
    - **Tests:** `tests/test_e8_tests.py` uses made-up runs with E8's schedule and matrices with known answers. It also checks the refusals. 15 of 16 planted bugs were caught. The one missed (`>` for `>=`) behaves identically, because of the float tolerance.
  - **After E8 finishes, in order:**
    1. `make crossplay EXPS=e6-8x8`: the N runs' within-run matrices and the 8-run across matrix.
    2. `make e8-tests`, once.
    3. `make figures EXPS=e6-8x8`: F9 (F2/F3 for 8×8), T1 and F4.
    - *Steps 2 and 3 were run by the user on Nov 30 (results below, "E8 results"). E2+ is on hold for now (the user's call, Nov 30). Taken off hold the evening of Nov 30: the user is launching `caffeinate -i make sweep-6x6-extra` in tmux. It finished Dec 1, 8/8 clean (E2+ row above).*
    - F9 waits until then: `analyze.py` draws every run with a log, so drawing it now would show E8's partial N curves, which is the log-watching the rules exclude.
  - **Logs seen so far** *(noted Nov 28, for the record)*. Two progress checks printed the latest eval row of each N run, at 20k and 140k games, and so showed their scores vs greedy and positional. Neither point is in Q2's windows, and the tests were fixed in code before the runs finish. From now on, progress checks print games and time only.
  - **E8 finished Nov 30** (`finished 4 runs in 43h34m20s; 0 failed`). The completion check printed only games, checkpoints and time: all 8 runs in `runs/e6-8x8` are finished at 1,000,000 games with 51 checkpoints each, and the sweep's output has no errors. Step 1 (`make crossplay EXPS=e6-8x8`) started the same day. It has 5 jobs, all CPU: the 4 N runs' within-run matrices and the 8-run across matrix. The A runs' within-run files were already current. **Step 1 done Nov 30**, exit 0, no errors: `crossplay_finals.json` and the four N runs' `crossplay.json` were written. The crash check read no scores. `e8_tests.check_ready` passes, so step 2 waits only for the user's go.

*E1 results (Nov 24, `runs/e1-4x4/`).* Means ± sd over 5 seeds of the last 10 eval points (games 21k–30k), except the last row. Scores are from 240-game matches through the opening bank, greedy.

| | A-naive | A-pool | N-naive | N-pool |
|---|---|---|---|---|
| Accuracy, all 7,912 positions | 75.8 ± 0.5% | 76.0 ± 0.6% | 78.5 ± 0.2% | 78.6 ± 0.6% |
| Q corr with exact values | 0.432 ± 0.009 | 0.447 ± 0.005 | 0.474 ± 0.006 | 0.479 ± 0.008 |
| Score vs random / greedy / positional | .736 / .714 / .588 | .727 / .720 / .598 | .731 / .729 / .590 | .732 / .727 / .603 |
| Accuracy at games 8k–12k (the peak) | 77.1% | 76.2% | 80.8% | 80.9% |

- **Target: N beats A.** +2.7 points of accuracy (10 runs per side, Welch p ≈ 4·10⁻¹⁰) and +0.04 Q corr. Every N seed beats every A seed. Scores vs the references barely differ, except vs greedy (+1 point, p ≈ 0.01).
- **Sampling: no effect on 4×4 (H1 null here).** Pool vs naive: +0.2 points of accuracy (p = 0.78), +0.01 Q corr (p = 0.32). Pool is +1.1 points vs positional (p = 0.04), but that's one of five metrics tested, so not evidence on its own. This matches rung 4: pool widens coverage but doesn't buy accuracy on 4×4.
- **Accuracy peaks mid-run, then declines (H2-relevant).** Accuracy peaks at 8k–12k games and is lower by 30k: −2.3 points in all 10 N runs, −1.3 in all 5 A-naive runs, and ~0 for A-pool (mixed signs, from a lower peak). The timing matches ε reaching its floor (6k games), with the 100k buffer (~8k games of data) flushing out the last high-ε transitions by ~14k.
  - Pool doesn't remove the drop under N. So on 4×4, "drawdown after peak" happens under both samplers.
  - **Tested Nov 24: the buffer causes it** (`make replay-4x4`, `runs/check-replay400k/`). A-naive and N-naive were rerun on seeds 0–1 with `replay_capacity` 400k, which keeps all ~355–380k transitions.

    | Last 10 eval points | A-naive, 100k (E1) | A-naive, 400k | N-naive, 100k (E1) | N-naive, 400k |
    |---|---|---|---|---|
    | Accuracy | 75.5% | 78.3% | 78.4% | 81.5% |
    | Change from games 8k–12k | −1.7 | +0.7 | −2.4 | +0.4 |
    | Q corr | 0.430 | 0.457 | 0.468 | 0.530 |
    | Score vs positional | .581 | .607 | .592 | .610 |

    - The decline is gone in all 4 runs, and late accuracy is +2.8 (A) and +3.1 (N) points higher.
    - The curves are identical to E1's until game 8k, when E1's buffer fills. That's expected with the same seeds, and it doubles as a determinism check on `mps`.
    - Loss is ~2× higher with the big buffer (A 0.050 vs 0.023, N 0.0068 vs 0.0029): older, more varied data is harder to fit, and fitting it helps.
    - So the cause is flushing out older data (high-ε, from earlier policies), not ε itself.
- **On 4×4, buffer size matters more than the pool.** Keeping all the data adds ~3 points, as much as the choice of target (+2.7) and far more than pool vs naive (+0.2). This fits D1's note that the buffer is an *implicit pool* of recent past selves. Lengthening that window on the data side helps, while the explicit opponent pool doesn't. The current buffers stay for P (and E1 stands as run), the same for every condition (D1: never tune buffer size per condition). Whether to raise the 6×6 buffer for E2 is a shared-knob decision at the Nov 30 review, once the 6×6 pilots show whether they decline too. Their buffer is a *smaller* share of training than 4×4's (~10% vs ~27%), so if the flush matters, it should matter at least as much there. Memory allows it: a 6×6 buffer of all 400k games' ~12.8M transitions is ~3.4 GB per run, on a 32 GB laptop.
- **H3 on 4×4: the self-play score doesn't see the decline.** The score vs the previous checkpoint is above 0.5 only in the first ~4k games (0.60–0.66 at 1k). From 6k games on it stays at 0.47–0.54 in every run, including through the 2.3-point decline. Its per-run Spearman ρ (§4.7, first point dropped) averages −0.07 to −0.25 per condition with accuracy, and −0.04 to −0.18 with score vs positional: near zero to weakly negative, far from H3's ρ > 0.7. A few single seeds are slightly positive (up to +0.12). *(Nov 25: these were −0.16 to −0.31 and −0.14 to −0.24 before the first point was dropped.)* Consecutive checkpoints differ too little (~0.1 point of accuracy per interval) for a match to see. Whether earlier checkpoints beat the final one in play is E3's question.
- **Match scores are much coarser than exact accuracy.** N vs A is +2.7 points of accuracy (p ≈ 4·10⁻¹⁰), while score vs random is identical (0.73 in both rows). A 240-game match's interval is ~±6 points. On 6×6, without an exact metric, small effects will need the seeds to show.
- **Implication for the pilots and E2.** The same shape may appear on 6×6: ε reaches its floor at 80k games, and the buffer holds ~40k games. So when setting E2's budget, read the pilot curves for a peak, not only a plateau. Also, `eps_decay_frac` and the replay rule scale with `games`. A 200k E2 run reaches ε's floor at 40k, not at the pilot's 80k, so the pilot curve at 200k only approximates a 200k run.
- **Other logged differences.** Pool learners score 0.53–0.55 in training games, because they beat older snapshots. A-pool's loss is 0.032 vs A-naive's 0.024: more varied opponents make A's targets noisier. N's loss is 0.003.
- **The runs' `meta.json` says `dirty: true`.** Only `docs/spec.md` was uncommitted at launch; the code is commit 091c38e.

*E2 results (Nov 27, `runs/e2-6x6/`).* Means ± sd over 3 seeds of each run's mean over games 200k–400k (21 eval points). F2, F5 and T1 are in `figures/e2-6x6/` and `tables/e2-6x6/`. *(Kept as they were at 3 seeds. The 5-seed results after E2+, below them, are the ones the report uses; since Dec 1 the figures and T1 are drawn from 5 seeds.)*

| 200k–400k | A-naive | A-pool | N-naive | N-pool |
|---|---|---|---|---|
| Endgame accuracy | 81.9 ± 0.8% | 82.8 ± 0.3% | 83.3 ± 0.4% | 84.1 ± 0.5% |
| Score vs positional | .896 ± .005 | .903 ± .002 | .891 ± .011 | .892 ± .003 |
| Score vs greedy / random | .969 / .988 | .968 / .990 | .969 / .986 | .970 / .989 |
| Learner's score in training games | .499 | .567 | .500 | .563 |

- **Target: N beats A on endgame accuracy, +1.4 points** (Welch p = 0.005), and every N run is above every A run. Same direction as E1 (+2.7 points of 4×4 accuracy) and the pilots. It doesn't show in play: vs positional A is 0.75 points ahead (p = 0.07), and vs greedy and random the rows are identical.
- **Sampling: no detectable effect on 6×6 (H1 null).** Pool − naive in endgame accuracy is +0.8 points under both targets (p = 0.21 A, 0.08 N; 0.14 pooled), and in score vs positional +0.7 (A, p = 0.13) and +0.1 (N, p = 0.85). The signs favour pool, as in the pilots, but nothing is significant at 3 seeds. T1's final (last 10 points, 310k–400k) agrees: pool − naive +0.4 (A) and 0.0 (N) points vs positional. With the old 3-point final it was −0.7 and −0.4, the opposite sign, because 3 points carry ±0.012 of eval noise (next bullet but one). That's why the window changed (§4.7).
- **H4: a bounded null.** Interaction (A gap − N gap): +0.5 ± 0.75 points of score vs positional, 0.0 ± 0.6 of endgame accuracy (difference of means ± SE). An interaction bigger than ~2 points on either metric would have shown.
- **No decline, and the curve metrics sit at the noise floor (H2).** Both metrics are flat from ~100k to 400k (slope over that range −0.5 to +1.5 points per 100k games per run, mostly positive). One forgetting event in 12 runs (an N-pool seed). On the plateau, score vs positional varies with SD 0.020, the binomial SD of a 200-game match at 0.90 (0.021). Independent noise that size over the 31 plateau points gives max drawdowns averaging 0.072 (90% range 0.03–0.10); the runs' are 0.037–0.100. So on 6×6 the drawdown and forgetting columns measure eval noise, and H2 rests on E3 and E5.
- **H3: as on 4×4.** The self-play score averages 0.55 at 20k–90k games, then 0.50 (range 0.41–0.57) from 100k on. Its Spearman ρ with score vs positional is −0.17 to −0.29 per condition, but −0.07 to +0.13 on the plateau alone (≥ 100k). The negative part comes from the learning phase, where the net beats its previous checkpoint because it is improving fast while its external score is still low. The self-play score follows the rate of improvement, not the level.
- **The reference players saturate on 6×6:** ~0.99 vs random and ~0.97 vs greedy in every condition from ~20k games. Only positional and endgame accuracy have headroom, so lead with endgame accuracy (as the pilots suggested).
- **The pilots aren't a 4th seed.** Their configs equal E2's except `exp` and `endgame_set`, and they show the same ordering of the four conditions. But pilot seed 0 starts from E2 seed 0's initial weights, and the two share the rng stream up to the game-0 eval (§4.7, Randomness).

*E2 at 5 seeds (Dec 1, after E2+; analysed once, as the E2+ rules require).* Same windows and tests as above, over seeds 0–4.

| 200k–400k, 5 seeds | A-naive | A-pool | N-naive | N-pool |
|---|---|---|---|---|
| Endgame accuracy | 82.2 ± 0.7% | 82.3 ± 0.7% | 83.2 ± 0.3% | 84.0 ± 0.5% |
| Score vs positional | .895 ± .005 | .901 ± .004 | .890 ± .011 | .892 ± .003 |
| Score vs greedy / random | .970 / .989 | .966 / .989 | .970 / .988 | .972 / .988 |
| Learner's score in training games | .500 | .567 | .500 | .562 |

- **Target: N beats A on endgame accuracy, +1.4 points** (Welch p = 0.0001), as at 3 seeds. 9 of the 10 N runs are above every A run: one A-naive seed (83.0) edges past one N-naive seed (82.9). Against positional, A is now ahead by 0.7 points (p = 0.03; 0.07 at 3 seeds), and against greedy and random the rows are identical. So N is the better endgame player and wins head to head (E3 below), while A does slightly better against one fixed heuristic.
- **Sampling: still no detectable effect (H1 null).**
  - **The main test, pooled over targets:** pool − naive is +0.45 points of endgame accuracy (p = 0.29) and +0.41 of score vs positional (p = 0.22).
  - **E2+ was decided on +0.8 endgame points (p = 0.14) at 3 seeds, and the new seeds shrank it.** Both of A-pool's new seeds are below both of A-naive's (81.4 and 81.9 against 82.1 and 83.0).
  - **Per target:** endgame +0.14 (A, p = 0.76) and +0.75 (N, p = 0.023); score vs positional +0.64 (A, p = 0.049) and +0.19 (N, p = 0.74).
  - **The two nominal p < 0.05 don't survive multiple testing.** They're on different metrics under different targets. Four per-target tests put the Bonferroni bar at 0.0125, and rank tests give 0.056 and 0.095.
  - **So report it as:** pool leans ahead by under a point almost everywhere, and nothing is significant.
- **H4: a bounded null.** Interaction (A gap − N gap): +0.45 ± 0.58 points of score vs positional, −0.61 ± 0.51 of endgame accuracy. An interaction above ~1.2 points on either metric would have shown.
- **H2 and H3: unchanged.**
  - **H2:** score vs positional has slopes of −0.5 to +1.5 points per 100k games over 100k–400k, and endgame accuracy −0.2 to +0.8. There's one forgetting event in 20 runs, the same N-pool seed as before, and none in the 8 new runs. The plateau SD is 0.020 against a binomial 0.021, and noise alone gives drawdowns of 0.03–0.10; the runs' are 0.023–0.100.
  - **H3:** the self-play score averages 0.55 at 20k–90k games, then 0.50 (range 0.41–0.58) from 100k on. Its Spearman ρ with score vs positional is −0.19 to −0.26 per condition overall, but −0.07 to +0.12 on the plateau.
- **T1** (`tables/e2-6x6/`, regenerated Dec 1 from 20 runs): its final (last 10 points) has pool − naive at +0.3 (A) and +0.2 (N) points vs positional.

*E3 results (Nov 27, `make crossplay EXPS="e1-4x4 e2-6x6"`: 82 s and ~3½ min on the CPU, 4 processes, beside E6).* Scores are `crossplay_matrix` cells: 240 games a pair on 4×4, 200 on 6×6. ± is a bootstrap SE over runs, resampling both sides; with 3 runs per condition on 6×6 it is rough and errs low.

- **Within runs, no earlier checkpoint beats the final one, on either board.**
  - **4×4:** from ~7k games on, every checkpoint is within ~3 points of every other. Against its final checkpoint, the best earlier one scores 0.49–0.53: at most 127 of 240 points, 7 above even. The 4×4 bank is every 4-ply opening, so these are exact, not sampled. The 9k and 11k checkpoints, around E1's accuracy peak, score 0.49–0.50 against the final one in the naive runs (mean over seeds). **So E1's 1.3–2.3-point accuracy decline costs no games:** the late nets play fewer exactly-optimal moves without playing worse. For H2 it's a decline in a metric, not in strength. For H3, the flat self-play score was right about strength there.
  - **6×6:** the best earlier checkpoint scores 0.51–0.58 against the final one (mean 0.534). That's what the best of 14 gives when the plateau checkpoints are as strong as the final one: simulated with the plateau pairs' spread (SD 0.029), the 90% range is 0.525–0.578 (mean 0.550). There's no forgetting or non-transitivity in whole games.
  - **6×6 keeps improving in play after the reference scores flatten.** The final checkpoint scores 0.55–0.56 against its own 120k checkpoint under A and 0.53–0.56 under N (mean over seeds). Against checkpoints from ~230k (A) or ~150k (N) on, it scores 0.47–0.52. Each checkpoint's mean score against the run's other 14 rises until ~320k, while score vs positional is nearly flat from ~100k. Once the references saturate, the head-to-head round robin is the more sensitive strength measure.
  - **8×8 (E6, Nov 28, `make crossplay EXPS=e6-8x8`: ~6 min for the four A runs, 4 processes, beside E8).** The across-run matrix waits for E8.
    - **Same picture as 6×6 at the top:** the best earlier checkpoint scores 0.495–0.532 against the final one (mean 0.517).
    - **The drop vs greedy isn't a loss of strength.** Each final beats its own 100k checkpoint 0.93–0.98 from the bank, although that checkpoint scored ~0.9 vs greedy and the final scores 0.57–0.68. Each checkpoint's mean score against the run's other 14 rises from 0.09–0.12 at 100k to 0.65–0.68 at the end, still climbing until ~800k, while the score vs positional is flat at ~0.9 from 200k. So the late nets are much stronger players that greedy exploits more often: a non-transitivity against one heuristic, not forgetting. Q2 in the E8 plan asks whether that depends on the target.
    - **From the start,** the final scores 0.589–0.732 against its run's earlier checkpoints (2 games a pair, so noisy).
- **Across runs, every effect is small. The target effect has the same sign on both boards; the sampling effect doesn't** *(Dec 1: at 5 seeds it does; see the bullets after the table)*:

| Head-to-head (row's score) | 4×4 (E1, 5 seeds) | 6×6 (E2, 3 seeds) | 6×6 (E2, 5 seeds, Dec 1) |
|---|---|---|---|
| A-pool vs A-naive | .508 ± .009 | .494 ± .011 | .511 ± .010 |
| N-pool vs N-naive | .513 ± .006 | .506 ± .019 | .504 ± .010 |
| N-naive vs A-naive | .507 ± .004 | .515 ± .013 | .529 ± .009 |
| N-pool vs A-pool | .509 ± .009 | .504 ± .011 | .505 ± .007 |
| all pool vs all naive | .512 ± .006 | .506 ± .010 | .509 ± .006 |
| all N vs all A | .508 ± .006 | .511 ± .007 | .516 ± .006 |
| N-pool vs A-naive | .521 ± .007 | .524 ± .018 | .526 ± .011 |

  - **At 5 seeds (Dec 1; `make crossplay EXPS=e2-6x6` took under 3 min on the CPU, 4 processes, for the 8 new runs and the 20-run matrix).**
    - **Target: N beats A by +1.6 ± 0.6 points on 6×6 (2.7 SE).** That's a little larger than at 3 seeds, and it's still small in whole games.
    - **Sampling: pool now leads on 6×6 too, +0.9 ± 0.6 points (1.5 SE).** That's +1.1 under A and +0.4 under N, the same sign as 4×4's +1.2 ± 0.6. The −0.6 under A at 3 seeds was noise. Still not significant: small, consistent leans, as in E2.
    - **Each condition against the other three:** A-naive 0.478, A-pool 0.500, N-naive 0.510, N-pool 0.511 (± 0.005–0.008). A-naive is last again, and the two N conditions now tie at the top.

  - **Target: N beats A head-to-head on both boards, by ~1 point (1.3–1.6 SE).** N's accuracy advantage (+2.7 points on 4×4, +1.4 of endgame accuracy on 6×6) becomes only a small edge in whole games.
  - **Sampling:** pool wins by +1.2 ± 0.6 points on 4×4 (positive under both targets), an edge the accuracy metric didn't show (+0.2). On 6×6 there's nothing: −0.6 under A, +0.6 under N. H1 stays null on 6×6 under its most direct test. No H4 interaction on either board.
  - N-pool vs A-naive is the largest contrast on both boards (+2.1 and +2.4 points), as the two small effects add.
  - **N-pool tops both boards, but don't call it the strongest condition.** Against the other three conditions it scores 0.514 ± 0.006 on 4×4 and 0.511 ± 0.010 on 6×6 (~+10 Elo); A-naive is last on both (0.488, 0.489). Condition ratings fit B[a,b] − 0.5 = r_a − r_b to within 0.2 (4×4) and 1.2 (6×6) points, and the interaction is +0.35 and +0.10 points, so N-pool's lead is the target and sampling edges added together, with nothing extra. Shuffling condition labels across runs (which allows for picking the best of four after the fact) gives a lead this large with p = 0.08 on 4×4 and 0.45 on 6×6. On 6×6 the N-pool runs rank 1st, 3rd and 8th of 12. *(Nov 27, a one-off check; not yet in analyze.py.)*
  - **From the standard start alone, N beats A clearly. The bank can't see this** *(exploratory, Nov 27; now the `"start"` matrix in `crossplay.py`'s files, which reproduced these numbers)*. Each pair plays two games, one per colour, which are deterministic.
    - **6×6 condition averages from the start** (row's score; each run's last 5 checkpoints):

      | | vs A-naive | vs A-pool | vs N-naive | vs N-pool |
      |---|---|---|---|---|
      | A-naive | – | .467 | .417 | .333 |
      | A-pool | .533 | – | .378 | .283 |
      | N-naive | .583 | .622 | – | .428 |
      | N-pool | .667 | .717 | .572 | – |

      Pool vs naive from the start is +3.3 points under A and +7.2 under N. All pool vs all naive is 0.537, with exact permutation p = 0.30 one-sided (0.60 two-sided), so nothing. The N vs A p of 0.008 is 0.015 two-sided.
    - **4×4 says nothing:** White won both games in 189 of 190 pairs. 4×4 is a White win, and every net converts it.
    - **6×6 single games are chaotic.** A run's 360k–390k checkpoints are about as strong as its final one by the bank, yet each gave the same start-position score as the 400k one in only 35–41% of pairs. So the across-run matrix was averaged over each run's last 5 checkpoints (360k–400k).
    - **N vs A from the start: 0.647, against 0.511 from the bank.** An exact permutation test over the 924 ways to split the runs 6/6 gives one-sided p = 0.008. At each of the 5 checkpoints, N-pool > N-naive > both A conditions.
    - **The nets' own opening play is far from perfect, and it differs by target.** White wins only 52% of start-position games, although 6×6 is a White win.
    - **Why the bank misses it:** the bank starts at ply 6 from random moves, so it never tests a net's own opening.
    - Found after looking, so report it as exploratory.
    - **It replicated on E2+'s fresh seeds (Dec 1).** Seeds 3–4 were trained after this was found, so they're a test it could have failed.
      - **The new runs alone:** the 4 new N runs score 0.619 from the start against the 4 new A runs. An exact permutation over the 70 ways to split those 8 runs 4/4 gives p = 2/70 = 0.029 one-sided, where 1/70 is the smallest possible.
      - **All 20 runs:** N vs A from the start is 0.640, and every N run scores above 0.5 against the A runs (0.55–0.77). Only 3 of the 184,756 ways to split the runs 10/10 do as well, so p = 1.6 × 10⁻⁵ one-sided.
      - **Pool vs naive from the start** is 0.540: +1.4 points under A and +5.8 under N, with p = 0.19 one-sided. So nothing.
      - **6×6 condition averages from the start, 5 seeds** (row's score; each run's last 5 checkpoints):

        | | vs A-naive | vs A-pool | vs N-naive | vs N-pool |
        |---|---|---|---|---|
        | A-naive | – | .486 | .414 | .308 |
        | A-pool | .514 | – | .396 | .320 |
        | N-naive | .586 | .604 | – | .442 |
        | N-pool | .692 | .680 | .558 | – |

      - **For the report and talk:** this is now the clearest N vs A result on 6×6. It was found on 3 seeds and confirmed on 2 more, and it should be described exactly that way.

*E5 results (Nov 28, `make regret EXPS="e1-4x4 e2-6x6"`, CPU, 4 processes, beside E8).* Every run's final checkpoint T; shares are of positions, as means ± sd over seeds. E2's numbers are from 3 seeds and get recomputed after E2+.
- **Cost:** E2 took 24 min (~8 min per target, as measured). E1 took ~4.8 min per target.

| Share with regret > 0 | A-naive | A-pool | N-naive | N-pool |
|---|---|---|---|---|
| 4×4 true regret (vs π\*) | 26.9 ± 1.0% | 26.5 ± 0.9% | 24.2 ± 0.6% | 24.0 ± 0.8% |
| 4×4 self-history (29 refs) | 24.3 ± 1.3% | 23.9 ± 1.0% | 21.6 ± 0.7% | 21.4 ± 1.1% |
| 4×4 held-out (117 refs) | 27.3 ± 0.9% | 26.9 ± 1.0% | 24.5 ± 0.6% | 24.3 ± 0.8% |
| 6×6 self-history (39 refs) | 32.9 ± 0.5% | 32.4 ± 0.4% | 30.7 ± 0.5% | 30.6 ± 0.5% |
| 6×6 held-out (91 refs) | 35.7 ± 0.6% | 35.3 ± 0.3% | 34.7 ± 0.3% | 35.0 ± 0.2% |
| 6×6 self-history (39 refs), 5 seeds (Dec 1) | 33.0 ± 0.6% | 32.4 ± 0.4% | 30.9 ± 0.4% | 30.5 ± 0.5% |
| 6×6 held-out (155 refs), 5 seeds (Dec 1) | 36.5 ± 0.6% | 36.4 ± 0.5% | 35.7 ± 0.4% | 35.5 ± 0.5% |

- **E2 at 5 seeds (Dec 1, after E2+).** `make regret EXPS=e2-6x6` recomputed all 20 runs, because the new runs join every held-out set (155 references, up from 91). It took 2 h 32 min on the CPU with 4 processes.
  - **The A-pool edge against late self-history didn't replicate.** At 3 seeds it was −1.0 point (p = 1/20, with a cutoff picked after looking). At 5 seeds it's −0.4 (exact one-sided p = 0.13 over 252 splits), and the new seeds reverse it: A-pool 11.9 and 11.6% against A-naive 11.6 and 10.9%. Under N it's −0.2 (p = 0.31). So the report shouldn't present the pool edge as evidence for H2. That matches the warning below: D8's bias, and a cutoff chosen after seeing the plot.
  - **Target:** N is lower by 2.0 points in self-history and by 0.8 in held-out, as at 3 seeds.
  - **By reference checkpoint:** as before. Mean regret goes from −0.35 to −0.46 against the 10k checkpoint to ≈ 0 by 280k. The share > 0 peaks at 0.11–0.12 around 170k–280k and is 0.09–0.10 at 390k.

- **On 4×4, checkpoints recover nearly all true regret (F8's question).**
  - At 99.7% of the positions where T throws away a result π\* keeps, some reference beats T there too. The held-out checkpoints alone find 98.7%, self-history alone 88–89%, the 3 heuristics alone 79–83%.
  - References almost never claim more than π\* does: one beats π\*'s result at 0.8–0.9% of positions.
  - Per position, max reference regret and true regret correlate at 0.988.
  - **Caveat:** this is with 146 references on a board whose final agents err at about a quarter of positions.
- **H2's regret test: a pool edge in self-history under A, which D8's bias explains as well as H2 does.**
  - **Overall,** pool − naive in the self-history share is −0.4 (A) and −0.2 (N) points on 4×4, and −0.5 and −0.1 on 6×6, all within the seed spread.
  - **Against the later checkpoints the gap is clearer under A** (F7, seen in the plot): on 6×6, over the checkpoints from 150k on, A-pool is 1.0 point below A-naive, with every pool seed below every naive seed. That's permutation p = 1/20, the smallest 3 against 3 allows. On 4×4, from 15k on, it is −0.7 points (p = 0.11), and −0.6 under N (p = 0.17). N on 6×6 shows nothing (0.0).
  - **But the cutoffs were picked after looking at the plot.** And this is exactly what D8's bias predicts: pool agents trained against these very checkpoints.
  - **The held-out set has no such bias** and shows no pool effect on either board (35.3 vs 35.7% under A on 6×6). So the report should call it consistent with H2 but not evidence for it.
- **Target: N has less regret on 4×4 by every measure,** −2.6 points of true regret. This matches its +2.7 points of accuracy (E1).
  - **On 6×6:** N is lower in self-history (−2.0 points) but nearly level in held-out (−0.6).
  - **Against every target,** held-out checkpoints from N runs average ~0.05 more regret per reference than those from A runs. N's checkpoints are the better movers.
- **By reference checkpoint (F7's main panel):**
  - **4×4:** the share > 0 falls from 0.11–0.15 against the 1k checkpoint to 0.05–0.06 against 29k. Mean regret is slightly positive at 9k–13k (+0.03–0.04 under A-naive and both N; ≈ 0 under A-pool), around E1's accuracy peak (8k–12k), and ≈ 0 at 25k–29k. So position-level regret sees the small post-peak decline that whole games didn't (E3: 0.49–0.50 against the final checkpoint).
  - **6×6:** mean regret rises from −0.35 to −0.47 against the 10k checkpoint to ≈ 0 by 280k. The share > 0 peaks at 0.11–0.13 around 170k–280k and is 0.09–0.11 at 390k.
- **6×6 specifics:**
  - **Almost all held-out regret comes from checkpoints:** the 3 heuristics alone find ~5% of positions, against ~22% on 4×4.
  - **By position:** held-out mean max regret rises with empties, from ~0.31 at 8–11 to ~1.0 at 28, the same in every condition. More moves left means more room for another mover to steer T into a mistake, and more lines for a max over 91 references to find.

*E8 results (Nov 30; `make e8-tests` run once by the user, then `make figures EXPS=e6-8x8`).* The tests' output is `tables/e6-8x8/e8_tests.txt`. T1 is in `tables/e6-8x8/`, and F9 (F2/F3 for 8×8) and F4 are in `figures/e6-8x8/`. The tests are exact over the 70 ways to split the 8 runs 4/4, one-sided, with a bar of p ≤ 3/70:

| Test | Statistic | p | Result |
|---|---|---|---|
| Q1, primary: from the start | N's mean score vs A = 0.731 | 1/70 = 0.014 | **meets the bar** |
| Q1, secondary: from the opening bank | N's mean score vs A = 0.636 | 1/70 = 0.014 | meets the bar (supporting only) |
| Q2: greedy drop, A minus N | +0.049 (A 0.237, N 0.188) | 7/70 = 0.100 | does not meet the bar |

- **Q1: the N target beats the A target on the full board.** From the start, every N run outscores every A run. The A runs score 0.200–0.362 against the N runs, and the N runs score 0.662–0.812 against the A runs. So the observed split is the most extreme of the 70, and 1/70 is the smallest p possible. This replicates 6×6's exploratory start result (0.647, E3) on independent runs, and the effect is larger. Unlike on 4×4 and 6×6, where the bank effect was ~1 point, the bank shows it too.
- **The fixed opponents can't see it.** T1's final score vs positional is 0.881–0.902 in all four conditions (N − A: +0.020 under naive, +0.003 under pool), with peaks of 0.949–0.956. N scores 0.73 against A head to head, yet the external benchmark barely moves. That's worth a sentence in the report's discussion, next to F3's point about the self-play score.
- **Q2: no evidence that the greedy drop depends on the target.** It points the predicted way, but p = 0.100. Per run, the smaller N drops are all N-naive's (0.154–0.156). N-pool drops as much as A (0.216–0.225 vs 0.211–0.289). N-naive's drops also start lower (0.84–0.85, against 0.88–0.93 for every other run) rather than ending higher. Late levels are 0.636–0.706 for A and 0.686–0.699 for N (means 0.668 and 0.691). In the plan's terms, the drop looks like a property of self-play DQN on 8×8, not of the A target.
- **Descriptive only (2 runs against 2, per the plan):**
  - From the start, pool − naive is +0.033 ± 0.079 under A and −0.083 ± 0.029 under N, and the H4 interaction is +0.117 ± 0.085.
  - Spearman ρ between the self-play score and the score vs positional is −0.11 to +0.02 per condition, so H3 fails on 8×8 too.
- **For the demo (§5.3):** each run's mean score against the other seven from the start:
  - A: env-pool/seed0 0.471, env-naive/seed0 0.357, env-naive/seed1 0.350, env-pool/seed1 0.293.
  - N: negamax-naive/seed1 0.671, negamax-naive/seed0 0.664, negamax-pool/seed1 0.636, negamax-pool/seed0 0.557.
  - The rule picks **env-pool/seed0** and **negamax-naive/seed1**. N's top two are 0.007 apart, within noise, but the rule decides.

*E9 plan (Nov 30; the user asked for it after the demo's N agent beat hewgill.com's Hard engine 55–9 as Black, §5.2. Written before anything was run).* The goal is to turn that one game into numbers we can quote: how the A and N agents do against a small search engine, at several strengths, over many openings.

- **The engine.** Roemer B. Lievaart's IOCCC 1987 Grand Prize entry. Source: [ioccc.org/1987/lievaart](https://www.ioccc.org/1987/lievaart/index.html) (`lievaart2.c` is the author's unrestricted version, with the full endgame logic). License: CC BY-SA 4.0 (© Landon Curt Noll).
  - **What it does.** Alpha-beta negamax to a fixed depth, scanning moves in order a1…h8 and keeping the first best (strict `>`). The leaf value is ±300 per corner, ∓50 per X-square next to an empty corner, plus 8 × the number of legal moves at the last two levels (a mobility term). Two passes in a row end the game: 8000 + the disc difference when the side to move is ahead, the difference − 8000 otherwise, so **a draw scores −8000, like a loss**. A node stops searching once a move scores 8003 or more. There's no randomness, so it plays the same way every time. *(Corrected Nov 30 while porting: this said "±(8000 + disc difference)", which gets draws wrong.)*
  - **Levels.**
    - The C program takes a level 0–10. **Level L searches L + 1 plies**: the leaf test is `d > L`, with the root at `d = 0`, and a pass counts as a ply. Once fewer than 15 squares are empty, it adds 2 to the level on each of its moves while the level is below 10, so an odd level ends at 11. That makes its endgame strong. *(Corrected Nov 30 while porting: this called the level the search depth.)*
    - **hewgill.com's port has no such endgame deepening.** Its Easy / Medium / Hard pass the levels 1 / 2 / 3 straight to the search (read from the page's script, Nov 30). So the user's game was against **level 3 (4 plies), without deepening**.
  - **Quirks of the C program.** It always plays White, always starts from the standard position, and its game loop only stops when the board is full. A wipeout or a blocked board would leave it waiting forever, so a harness must decide when the game is over and stop it.
- **Plan: port it, then check the port against the original.**
  1. **Port the engine** to `src/othello_rl/lievaart.py` as a player: `LievaartPlayer(level)`, which plays either colour from any position.
     - Square mapping: our action `a = 8r + c` is the C program's square `10(r + 1) + (c + 1)`, and both scan in the same order.
     - It's the no-deepening variant, so the port needs no memory between moves and matches hewgill exactly.
     - **License:** the port adapts CC BY-SA code, so the file carries its own attribution and CC BY-SA 4.0 notice. The repo has no LICENSE file yet. *(Decided Nov 30, the user: the port goes in the repo, in its own file with that notice.)*
     - ***Done Nov 30.*** `search(state, level) → (move, value)` returns the move the program plays and the root value it prints ("Value:"). `LievaartPlayer(level)` wraps it as a Player for levels 0–10, and `search` also takes 11, which the deepening can reach. `HEWGILL_LEVELS = {easy: 1, medium: 2, hard: 3}`.
       - **Move generation uses our bitboard engine**, not the program's 10×10 board, for speed. The legal moves, their order and the positions they lead to are the same, so only the search and evaluation are ported. `_search` follows the C function `S()` statement by statement.
       - **The quirks are kept.** The last two levels search with a full window and return a beta cutoff's value without the mobility bonus. A pass is searched with the window unchanged. A draw is −8000. A node stops at 8003.
       - **The file's header** gives the attribution (Lievaart; IOCCC 1987 Grand Prize; © 1987–2024 Landon Curt Noll, from the entry page) and links to the source and the license. It lists the changes: Python, bitboard move generation, no deepening, no game loop. It says CC BY-SA 4.0 covers that file only.
       - **Speed** (Python, laptop CPU, from the parity check): ~0.02 s a move at level 3, ~0.06–0.1 s at levels 4–5, ~2 s at level 6. *(Corrected Dec 4: level 5 is slower than that. The parity check's own table gives ~0.26 s a move at level 5, and the levels 4–5 run took ~2.5 s a game at level 4 and ~10 s at level 5, about 0.08 and 0.3 s a move.)*
  2. **Compile the original** `lievaart2.c` into `data/cache/lievaart/`, which is gitignored and downloaded by the script, not committed. On macOS: `cc -std=gnu89 -w`, matching IOCCC's own Makefile (`-std=gnu89`).
     - ***Done Nov 30:*** `scripts/lievaart_c.py` (`make lievaart-check`).
       - It downloads `lievaart2.c` from the IOCCC's GitHub repo and checks a pinned SHA-256, the same file as the IOCCC's own copy.
       - It compiles with `cc -std=gnu89 -w -include prelude.h`. The prelude is generated, and it leaves the 1987 source untouched. It does two things:
         - adds the prototypes the source never declares. On arm64, calling an unprototyped `printf` can pass its arguments in the wrong registers. Clang happened to get it right without them here, but the prototypes make it certain.
         - adds a constructor that turns off stdout buffering, so the program's replies reach a pipe as soon as it prints them.
       - The C program always plays White. The script feeds it Black's moves (99 for a pass) and parses each `Value:` and `move:` line.
  3. **Check the port against the original:** the same move at every turn, from the standard start. Our agents' moves are fed in as Black's, at levels 1–6, comparing only while 15 or more squares are empty, since the original deepens after that. Unit tests cover the leaf value, the double-pass terminal value, the square mapping, and colour symmetry. The parity test is skipped when no C compiler is available.
     - ***Done Nov 30, stronger than planned.*** The check compares the move and the printed value, and it plays **whole games**. Once the original deepens, the port is given the same deepened level, so passes, finished games inside the search, and level 11 are compared too.
       - Black is played by random players (10 seeds per level) and the two demo agents, at levels 0–6.
       - **Result (`make lievaart-check`, ~10 min): every move and every value matches.** 2,531 White moves over 84 whole games (12 per level), 591 of them at a deepened level:

         | Level | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
         |---|---|---|---|---|---|---|---|
         | White moves compared | 354 | 364 | 372 | 374 | 317 | 370 | 380 |
         | ... at a deepened level | 79 | 76 | 88 | 93 | 73 | 89 | 93 |
         | Time | 0.6 s | 0.8 s | 2.1 s | 6.9 s | 23 s | 95 s | 489 s |

         The time is the Python port's. The agents' games are the slow ones at levels 5–6.
     - **Planted bugs** (one at a time, Nov 30). Each was run against the C check (levels 0–3, whole games) and against the unit tests alone (no binary, as in CI).
       - The C check catches 8 of 10:
         - tie-breaking toward the last move;
         - alpha kept at the last two levels;
         - one ply fewer;
         - X-square worth 40;
         - mobility worth 7;
         - mobility on the last level only;
         - the pass flag lost;
         - a draw counted as a win. That one needed closer games: random, positional and greedy Black players, up to 20 seeds.
       - The unit tests alone catch 9 of 11, missing the same two. The 11th bug was a shuffled corner/X-square pairing, which they catch.
       - **The two misses can't matter.**
         - "Mobility added to a beta cutoff" is an equivalent mutant. A cutoff's value is ignored by its parent. Only a pass node takes a child's value without comparing it, and that chain always ends at a loop node before the root. The 8003 early-out can't fire at the last two levels, because a finished game can't be seen below them.
         - "Stop at 8004 instead of 8003" needs a win by exactly 3. That means an odd disc total, so a game that ends with a square still empty, and none turned up in 200k random games. The threshold is copied from the source (`w>=8003`). A unit test pins the early-out itself with a position: g8 is tried first and wins by 6, so the engine stops even though h8 wins by 10.
     - **Unit tests** (`tests/test_lievaart.py`, 24, ~3 s):
       - square mapping and the start position;
       - the leaf value, case by case;
       - finished-game values for a win, a loss and a draw;
       - level L = L + 1 plies, shown in a position where the game ends 3 plies down: levels 0–1 return 1208, levels 2+ return 8064;
       - the sure-win position;
       - the original's recorded replies at levels 0–5, so CI checks exact C output without the binary;
       - the player: passes, refusals, a match;
       - whole games against the original at levels 0–3, skipped if it isn't built.
  4. **Harness:** `scripts/engine_match.py` (`make engine-match`) → `tables/e6-8x8/engine_match.{txt,json}`. It uses `evaluate.play_match` on the 100-opening 8×8 bank, each opening played with each colour. CPU only, one process per job.
- **The analysis (fixed now, before running).**
  - **Main result:** the demo's two finals (env-pool/seed0 for A, negamax-naive/seed1 for N) against levels 1, 2 and 3 (hewgill's Easy, Medium, Hard: 2, 3 and 4 plies). Each is 200 bank games, reported as a score with a Wilson 95% interval, plus the two games from the standard start (one per colour, both fully deterministic).
  - **Target comparison (exploratory):** all 8 finals against level 3, 200 bank games each, as a per-run table. The statistic is N's mean score minus A's, with the exact permutation test over the 70 4/4 splits, as in E8. This matters because the demo's two agents are each the best of four runs, so the two of them alone can't compare the targets. It's labelled exploratory, since it comes after E8 and wasn't part of it.
  - **The original program, from the standard start:** our two agents as Black against the compiled C program, with its endgame deepening, at levels 1–6. That's one game per level, the user's hewgill setup in its original form, with ~6 s of engine time a game at most.
  - **If time:** levels 4 and 5 for the two demo agents, on the first 50 openings (100 games), to find where each starts to lose.
  - **No changes after seeing results.** No added levels, openings or agents, beyond the "if time" row.
  - *(Wording fixed Nov 30, before anything was run: the plan said "depth" for the program's level, which is one ply short of its search depth. Same engines, same games; the analysis is unchanged.)*
- **Cost:**
  - **Build:** ~2 h for the port and the parity check, ~1 h for the harness and tests.
  - **Play:** a depth-3 engine move in Python should take ~0.05–0.2 s, so 200 games is ~10 min. The main result is ~30 min, and the 8-run comparison ~80 min, or ~20 min with 4 processes. *(Measured Nov 30: ~0.02 s a move at level 3, so 200 games take ~2–3 min including the nets. The main result is ~15 min and the 8-run comparison ~20 min, in one process.)*
- **For the deck and report:** a line such as "the N agent scores X% against a 1987 search engine at level 3 (4 plies); A scores Y%". The 8-run table answers whether that's the target or the pick.
- ***Main result, run Dec 2*** *(the user needed a baseline figure for an email to prospective employers; run exactly as planned above)*. `scripts/engine_match.py` (`make engine-match`) → `tables/e6-8x8/engine_match.{txt,json}`. It took 1.5 min in 6 processes; each row is 200 bank games, Wilson 95%:

  | | Level 1 (Easy) | Level 2 (Medium) | Level 3 (Hard) | From the start, level 3 (agent first) |
  |---|---|---|---|---|
  | **N** (negamax-naive/seed1) | 0.838 [0.780, 0.882], 165-5-30 | 0.830 [0.772, 0.876], 164-4-32 | **0.665 [0.597, 0.727], 130-6-64** | won 55-9 as Black, 55-9 as White |
  | **A** (env-pool/seed0) | 0.858 [0.802, 0.899], 171-1-28 | 0.830 [0.772, 0.876], 163-6-31 | **0.630 [0.561, 0.694], 123-6-71** | won 38-26 as Black, lost 9-55 as White |

  - **The port reproduces hewgill:** N as Black from the start wins 55-9, exactly the user's game against hewgill.com's Hard (deterministic on both sides).
  - **Both drop at level 3:** they score ~0.83–0.86 at levels 1–2, then ~0.63–0.67 at level 3.
  - **A vs N here isn't a target comparison:** their level-3 intervals overlap, and each is the best of four runs. That's the 8-run row's job.
  - **Still to run, as planned:** the exploratory 8-run comparison at level 3, the original C program from the start at levels 1–6, and the "if time" levels 4–5.
- ***Details fixed Dec 4, before running the rest*** *(the user: do the 8-run comparison and the original program now, levels 4–5 after)*:
  - **The 8-run comparison** uses the main result's code unchanged: 200 bank games per final against level 3, plus the two games from the standard start. The demo's two finals are played again rather than copied. Everything is deterministic, so their rows must reproduce Dec 2's exactly, which checks the harness.
  - **The test:** the statistic is the mean bank score of the 4 N finals minus that of the 4 A finals. The test is one-sided with N predicted higher, the direction E8 tested, over all 70 4/4 splits. It's exploratory, so no pass bar: report the statistic, how many splits are at least as extreme, and p. With 70 splits the smallest possible p is 1/70 ≈ 0.014.
  - **The original program:** each demo final plays Black against the compiled C program at levels 1–6, with the C program's endgame deepening. That's one game per level, 12 games. Record the result, the disc count and the moves. Until fewer than 15 squares are empty, the C program plays exactly as the port at the same level. So at each of White's moves before then, the harness also asks the port, and stops with an error if the move or value differs. That's `make lievaart-check`'s comparison on these 12 games.
- ***The 8-run comparison, run Dec 4*** (`make engine-match-targets` → `tables/e6-8x8/engine_match_targets.{txt,json}`, 94 s on 8 processes). Each final played 200 bank games against level 3 (Hard), Wilson 95%; then the two games from the standard start:

  | Run | Score | 95% CI | W-D-L | From the start: as Black, as White |
  |---|---|---|---|---|
  | env-naive/seed0 | 0.550 | [0.481, 0.617] | 108-4-88 | lost 15-49, won 34-30 |
  | env-naive/seed1 | 0.645 | [0.577, 0.708] | 126-6-68 | drew 32-32, lost 23-41 |
  | env-pool/seed0 (August) | 0.630 | [0.561, 0.694] | 123-6-71 | won 38-26, lost 9-55 |
  | env-pool/seed1 | 0.632 | [0.564, 0.696] | 123-7-70 | lost 15-49, won 46-18 |
  | negamax-naive/seed0 | 0.665 | [0.597, 0.727] | 131-4-65 | lost 0-28 (wiped out), won 58-6 |
  | negamax-naive/seed1 (Nash) | 0.665 | [0.597, 0.727] | 130-6-64 | won 55-9, won 55-9 |
  | negamax-pool/seed0 | 0.642 | [0.574, 0.706] | 127-3-70 | won 45-19, won 47-17 |
  | negamax-pool/seed1 | 0.740 | [0.675, 0.796] | 147-2-51 | won 48-16, lost 18-45 |

  - **The harness reproduces Dec 2:** August's and Nash's rows match the main result exactly, the bank games and both games from the start.
  - **N scores higher:** the N finals' mean is 0.678 and the A finals' 0.614, so N − A = +0.064. Only 2 of the 70 splits are at least as extreme (the other swaps env-naive/seed1 with negamax-pool/seed0), so one-sided p = 0.029.
  - **How to read it:** this is exploratory, fixed before running but after E8, so it supports E8's direction rather than adding a new confirmed result. With 4 runs a side the smallest possible p is 0.014. The spread within each target is large: A from 0.550 to 0.645, N from 0.642 to 0.740. Every N final scores at least as well as every A final except env-naive/seed1, which edges negamax-pool/seed0 by 0.003.
  - **The demo pair understates the gap:** August and Nash differ by 0.035, about half the 8-run gap. Both sit mid-pack in their target. The 8-run gap comes from the ends: negamax-pool/seed1's 0.740 at the top and env-naive/seed0's 0.550 at the bottom.
  - **The games from the standard start are single deterministic games,** one per colour, so they're anecdotes, not a measure. Across the 16: N won 6 of 8, A won 3 and drew 1. One is a wipeout: negamax-naive/seed0 as Black lost every disc, 0-28.
- ***The original program, run Dec 4*** (`make engine-match-original` → `tables/e6-8x8/engine_match_original.{txt,json}`, 73 s). The demo's finals as Black against the compiled `lievaart2.c` from the standard start, one game per level, with the program's endgame deepening:

  | Level | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|
  | **August** (A) | lost 22-42 | lost 24-40 | won 47-17 | won 34-30 | lost 24-40 | won 49-15 |
  | **Nash** (N) | won 52-12 | won 40-24 | won 55-9 | won 36-28 | lost 19-45 | lost 6-58 |

  - **The port check passed:** in all 12 games, every one of the original's moves and values before it deepened matched the port's, 23–25 moves a game. Deepening started at 13 empties, or 14 after an earlier pass, and reached level 10 or 11.
  - **Nash wins at levels 1–4 and loses at 5 and 6. August wins only 3 of the 6, at levels 3, 4 and 6.** The levels aren't a ladder here: each is one deterministic game, and a different level makes a different game, so August beating level 6 but losing to level 1 is one game each, not a trend.
  - **The deepening changes endings.** Replayed move by move at levels 1–3, each game is the same as against the port (hewgill's version) until the original starts deepening, at 13 or 14 empties. After that:
    - **one result changed:** August's level-2 win (33-31) became a loss (24-40);
    - **the other five kept their result, with different scores.** August lost at level 1 by more (27-37 to 22-42). Nash's level-3 game was move for move the same (55-9). August's level-3 win grew from 38-26 to 47-17: the deeper search isn't exact, and here it did worse.
  - **For the talk:** "against the original 1987 program, with its endgame search, Nash as Black beats levels 1–4 and loses at 5–6", with the caveat that each is a single game. The bank results above are the measure.
- ***Levels 4–5, run Dec 4*** (the plan's "if time" row; `make engine-match-deeper` → `tables/e6-8x8/engine_match_deeper.{txt,json}`, 17 min on 4 processes). August and Nash played the port at levels 4 and 5 (5 and 6 plies). Each played the bank's first 50 openings with each colour, 100 games, Wilson 95%. The bank was sampled in that order, so its first 50 are a random half. Level 3 is from the 8-run comparison (all 100 openings, 200 games):

  | | Level 3 (Hard, 4 plies) | Level 4 (5 plies) | Level 5 (6 plies) |
  |---|---|---|---|
  | **August** (A) | 0.630 [0.561, 0.694] | 0.415 [0.323, 0.513], 40-3-57 | 0.345 [0.259, 0.442], 33-3-64 |
  | **Nash** (N) | 0.665 [0.597, 0.727] | 0.535 [0.438, 0.630], 51-5-44 | 0.365 [0.277, 0.463], 36-1-63 |

  - **Where each starts to lose:**
    - **Nash** breaks about even with level 4 (0.535; the interval spans 0.5) and loses to level 5 (the interval is all below 0.5).
    - **August** is already behind at level 4 (0.415; the interval only just reaches 0.513) and clearly loses at level 5.
  - **Each ply costs a lot:** August drops 0.215 from level 3 to 4, then 0.07. Nash drops 0.13, then 0.17.
  - **Nash's lead over August shrinks with depth:** about 0.035 at level 3, 0.12 at level 4, 0.02 at level 5. These are single runs with overlapping intervals at every level, so it's not a target comparison; the 8-run row is.
  - **From the standard start:**
    - **Nash** won both games at level 4 and lost both at level 5, the same pattern as against the original program.
    - **August** split both levels: at level 4 it won as Black and lost as White; at level 5 it lost as Black and won as White.
  - **For the talk:** "Nash beats a 4-ply search two games in three, breaks about even with 5 plies, and loses nearly two in three to 6 plies."
- **Correction (Dec 4): games from the standard start are deterministic only up to exact ties.**
  - **Where the ties are:** near the end of a won game, Nash's Q-value can saturate at exactly 1.0 for more than one move. It's a 2-way tie at 2 empties in the level-1 game and a 3-way tie at 3 empties in the level-3 game; August has none in these games.
  - **What decides them:** the tie-break draws from the job's random generator, so it depends on what that generator was used for first. Nash's level-1 game as Black ended 49-15 in the main result, which played it after the 200 bank games, and 50-14 when replayed alone.
  - **What it changes:** the disc count of a game already won. Not the result, and no move before the last few. Rerunning a script reproduces its games exactly, since each job seeds its own generator (Dec 4's rerun matched Dec 2's).
  - So the Dec 2 note above that the games are "fully deterministic" holds for the engine, and for the agents up to these ties.
- ***Added Dec 14: level 3 across training*** *(exploratory; the user's request, fixed here before running. The user: "I think showing how the agents improve against a fixed opponent would be a good thing to have". It bends the Dec 14 report cutoff and the rehearsal days, the user's call: "I'm feeling confident about building these last minute results because I think that it will be what people want to know about".)*
  - **Why:** the training curves' fixed opponents saturate. Positional reaches ~0.9 by 200–300k games and random by 100k, so F9 says nothing about the last 70% of training. The finals score 0.63–0.67 against Lievaart's level 3, so it has room both ways.
  - **Agents:** every checkpoint of the site's two runs, August (env-pool/seed0) and Nash (negamax-naive/seed1): 51 each, every 20k games from the untrained net to 1M.
  - **Games:** E9's main-result setting unchanged. Each checkpoint plays level 3 (the port, 4 plies) from the 100-opening bank with each colour, 200 games, greedy, on CPU, with a generator seeded 0 and the bank played first.
    - **A built-in check:** the 1M checkpoints are the finals, so their points must reproduce E9's level-3 rows exactly (August 0.630, 123-6-71; Nash 0.665, 130-6-64).
  - **Recorded:** score with a Wilson 95% interval, W-D-L, and each game's final disc difference (the agent's discs minus the engine's, empty squares not counted), as a mean.
  - **Joined to the fine-tuning:** the nightly evaluation already plays every copy against level 3 in the same setting (§5.6). Those scores are plotted from 1M on, at 1M + the copy's nightly games, for each agent's visitor copy and control. The nightly matches share a generator with the night's other matches, so their exact ties can break differently; nothing else differs.
  - **Outputs:** `make lievaart-curve` → `tables/e6-8x8/lievaart_curve.{txt,json}` and a figure, F13.
  - **No changes after seeing the results:** no added checkpoints, runs, levels or openings.
  - **Earlier Lievaart numbers,** from the smoke test and night 1, were on fine-tuned copies, not these finals.
- ***Level 3 across training: results (Dec 14)*** (`tables/e6-8x8/lievaart_curve.txt`, F13):
  - **The check passed:** both 1M points reproduce E9's level-3 rows exactly (August 123-6-71, Nash 130-6-64).
  - **Both start near 0:** the untrained nets score 0.010 (August) and 0.000 (Nash), losing by ~35 discs on average.
  - **Nash gets there sooner:**
    - Nash first reaches an even score (0.505) at 200k games and stays at or above it from then on.
    - August first reaches it at 280k (0.530) and 300k (0.570), drops back to 0.475–0.500 for 320–380k, and stays above 0.5 from 400k.
  - **Then both curves flatten,** at a level that differs between the agents:
    - Nash: about 0.6–0.7 from ~240k; the 500k–1M mean is 0.660 (range 0.585–0.715, mean margin +8.1 discs).
    - August: from ~500k; the 500k–1M mean is 0.612 (range 0.557–0.670, mean margin +5.1).
    - The checkpoint-to-checkpoint spread after 500k (SD 0.027–0.030) is about one 200-game standard error (~0.034), so the curves are flat after 500k within what 200 games can show.
    - The best checkpoints (August 0.670 at 960k, Nash 0.715 at 920k) are within that noise of the finals.
  - **So level 3 saturates too, just higher than positional:** it shows the climb well (0 → 0.5 in 200–400k games), but like F9's opponents it says little about the last half of training.
  - **The fine-tuning doesn't move it either way** (15 nights, from 1M on in F13; updated Dec 16 from 13 nights):
    - August: visitor copy mean 0.633, control 0.635, against the final's 0.630.
    - Nash: visitor copy mean 0.682, control 0.688, against the final's 0.665.
    - The visitor and control copies are within 0.01 of each other for both agents, so visitors' games make no visible difference against Lievaart.
    - Nash's two copies sit slightly above the final, and both drift up by ~0.004 per night, about 1.8 standard errors of the slope each (13 nights: 0.003 and 0.005). August's visitor copy drifts up as much over 15 nights; her control is flat. None of this was tested in advance, and Nash's two arms drift alike, so it isn't a visitor effect. It could be the fine-tuning's extra self-play or noise.
  - **Times:** 6,492 s (1 h 48 min) at 6 jobs, with the Edax ladder on 4 more processes for most of it.

*E10 notes (Dec 4; exploratory, nothing fixed in advance).* **Source:** Takizawa, "Othello is Solved", arXiv 2310.19387v3 (Jan 2024).
- **The result:** 8×8 Othello is weakly solved, and perfect play from the start is a draw. *Weakly* means the value of the start position is known, along with a strategy that secures it for either side. It doesn't cover every position, or punishing an opponent's mistakes. That would be *strongly* solved, which 8×8 is not.
- **How it was done:** a modified Edax evaluated ~3M positions with 50 empties, picked 2,587, and solved ~1.5 billion positions with 36 empties exactly (~1.5×10¹⁸ positions searched).
- **Caveats the paper states:** it's a preprint; the proof relies on Edax being correct; hardware errors "cannot be entirely ruled out"; the authors call it "just above the criteria for weakly solving".
- **The paper's optimal game (its Fig. 1):** `F5D6C3D3 C4F4F6F3 E6E7D7C5 B6D8C6C7 D2B5A5A6 A7G5E3B4 C8G6G4C2 E8D1F7E2 G3H4F1E1 F2G1B1F8 G8B3H3B2 H5B7A3A4 A1A2C1H2 H1G2B8A8 G7H8H7H6`. Our engine plays all 60 moves as legal and ends 32-32. Our coordinates are the same as the paper's.
- **Independent check:** our exact solver (`solver.solve_wld`) finds the line's positions at 12, 14, 16 and 18 empties to be draws, and solves every move of the last 18 positions. Times on the laptop for one position: 0.1 s at 12 empties, 0.3 s at 14, 1.3 s at 16 and 17 s at 18 *(re-timed Dec 14: the sentence was cut off when it was written on Dec 4, and the 12-empty time matches the part that survived)*.
- **The code (Dec 4).**
  - `src/othello_rl/perfect_play.py`: the line, exact values for every legal move (`move_values`), a perfect player, and `playout`, which plays an agent against it and grades each of the agent's moves exactly.
  - **The perfect player plays for the result, not the margin.** Among the moves that keep the best result it takes the lowest square. So a playout's disc count is one perfect game's, not the largest win a perfect opponent could force.
  - `tests/test_perfect_play.py`: 9 tests. Seven planted bugs were each caught, among them the second side's value not negated, the perfect player picking its worst move, and the line read one move off.
  - `scripts/perfect_play.py` (`make perfect-play`): every checkpoint of the 8 runs on the line, the site's stages, the 8 finals' playouts → `tables/e6-8x8/perfect_play.{txt,json}`. Figures F11 and F12 (§4.9) are drawn from the JSON.
- **The line analysis.** At each of the line's 60 positions, each agent, as the side to move, gives its greedy move and its Q-values. Every position on the line is a draw, so the true value is 0 throughout. Each position is judged on its own, as if the line had been played up to it; the agents don't play a game here.
  - **Agents:** every checkpoint of the 8 runs (F12's curves), the site's four stages of August (env-pool/seed0) and Nash (negamax-naive/seed1), and all 8 finals.
  - **A move counts as the line's move** when it is that move under a symmetry of the position. That only matters at move 1, where the four openings are equivalent.
- **Agreement with the line (of 60):**
  - **Finals:** 21–30. August 21, Nash 26.
  - **Baselines:** a random legal move would match ~11.6 on average, and the untrained nets match 15–16.
  - **By phase (moves 1–20 / 21–40 / 41–60):** the finals match 5–12 / 3–9 / 11–15, against random's 3.5 / 2.0 / 6.1.
  - **Top 3:** the line's move is in the finals' top three ranks 39–46 times.
  - **Stages:** the untrained, early and midway stages match 13–17, a little above random. Only the finals move clearly above it.
  - **Over training (F12):** about 15 at the start, about 20 by 200k games, then a slow climb to 25–30 by 1M. N-naive sits a few matches above the others from ~400k to ~900k; by 1M the four conditions are within a few matches of each other.
  - **First departure from the line:** move 2 or 3 for every final. August plays f5 f4 (the line has d6). Nash keeps d6 but plays c5 at move 3 (the line has c3). Whether those openings also draw is unknown: our solver can't reach that far, and the paper's opening data isn't used here.
- **The exact endgame (moves 43–60, 18 empties down to 1).**
  - **The endgame is sharp:** 16 of the 18 positions have exactly one move that keeps the draw (at 3 of them, moves 57, 59 and 60, it's the only legal move). Moves 43 and 55 have two.
  - **The finals keep the draw on 10–13 of the 18,** against 6.3 for a random move. August 12, Nash 10.
  - **Every final's first losing move is at move 43 or 44:** that's 18 or 17 empties, the first positions checked. Most play a4 at move 43, where only h3 and one other move draw.
- **Value along the line (F11), the clearest result.**
  - **The negamax (N) finals put it at about a draw:** mean max Q −0.07 to +0.11. Nash itself is +0.02, against a true value of 0.
  - **The env (A) finals think the side to move is winning:** mean max Q +0.50 to +0.55 (about +0.7 over moves 1–20), whichever side that is.
  - **This is the targets' difference in one picture:** N's target is the minimax value, and perfect play makes that a draw. A's target is a best response to the opponents it trained against, and those opponents make mistakes, so A expects to win from either side.
  - It fits the round robins and the calibration results; a candidate for the talk and the report.
  - **A side-to-move bias (F11's sawtooth):** in moves 21–45, every one of the 8 finals rates White's positions above Black's, by 0.19–0.23 for A and 0.28–0.43 for N. All of them are draws, so it's a bias, not information. One guess is parity (White moves last when nobody passes); that's untested.
  - **The swings grow toward the end** *(measured Dec 16, scratch scripts not in the repo; the user asked why Nash can't tell it's a draw even at the last move)*. Both site finals rate the last move (h6, 1 empty, ending 32–32) at +0.88. Nash's last four values swing −0.33, +0.78, −0.28, +0.88: mostly "White wins", the same bias.
    - **The nets don't count; they estimate, and a draw sits on a knife edge.** On the last move of 3,000 of each net's own self-play games (ε = 0.1), a win or loss by 3+ discs gets Q ≈ ±0.95–1.00 on average. A margin of 1–2 averages about ±0.5–0.6. An exact draw averages +0.09 (Nash) and +0.13 (August), but the middle 80% of those estimates spans −0.67 to +0.77 (Nash) and −0.45 to +0.59 (August). Draws are about 3% of these games, so a target of exactly 0 is rare in training.
    - **Confidence grows toward the end, and a drawn position gets it too.** On E10's endgame positions (every legal move graded by Edax), from 16–20 empties down to 2–5:

      | | 16–20 | 11–15 | 6–10 | 2–5 |
      |---|---|---|---|---|
      | Decided moves: mean \|Q\| (August / Nash) | 0.52 / 0.60 | 0.63 / 0.70 | 0.76 / 0.79 | 0.88 / 0.88 |
      | Decided moves: right sign | 79% / 89% | 85% / 89% | 90% / 92% | 95% / 95% |
      | Drawing moves: mean \|Q\| (the error; the truth is 0) | 0.41 / 0.29 | 0.39 / 0.38 | 0.45 / 0.46 | 0.47 / 0.51 |

    - **So a value near 0 earlier isn't the net recognising a draw:** it's partly hedging, since at 16–20 empties it pulls even decided positions to about ±0.5–0.6. F11's averages (Nash +0.02) hold, but late in the line they average large swings of both signs.
    - A search over the last few moves would get these exactly. That's the same future-work line as §5.1's lookahead.
- **Playouts against perfect play (the 8 finals).** From the line's positions at 12–18 empties, each a draw, the final plays one side and the perfect player the other, both ways round: 112 games.
  - **The finals lose almost all of them:** 102 lost, 10 held the draw, none won.
  - **Every hold starts at 12 empties with the final to move:** 5 of the 8 finals hold there. From 13 or more empties to move, every final loses. August (env-pool/seed0) and Nash (negamax-naive/seed1) lose every playout, as does negamax-naive/seed0.
  - **The losses are mostly close:** a median of 6 discs (quartiles 2–16). 28 are 31-33, the narrowest loss there is, and 24 are by 20 or more (worst 16-48).
  - **Each of the agent's moves:** 84% of those with a choice keep the game's value. But one slip is enough, and 63 of the 102 losses start with the agent's first choice.
  - **The "perfect player moves first" row is the other row shifted by one empty, in all 48 cases:** from the line, the perfect player plays the line's move (it's the only drawing move at 16 of the 18 positions), which reaches the line's next position with the agent to move. So the two rows aren't independent evidence; the talk needs only the agent-to-move row.
- **What it says for the talk:** the agents play the endgame much better than chance but not perfectly, and against a perfect opponent from 13–18 empties of a drawn position, every final loses, mostly by a few discs. N's value estimates are close to right on a perfectly played game; A's are not.
- **Full games against Edax:** E11, below (built and run Dec 14).

*E10, added Dec 14: the endgame of real games, graded exactly (fixed here before building; exploratory).* The user: "yes, build the exact endgame grading". It's the user's call to bend the Dec 14 cutoff, as for the Lievaart curve and the Edax ladder. E10 graded the finals' endgame on one line (18 positions). Edax (E11) solves 20 empties in under 0.1 s, so the same exact grading can cover the agents' real games.
- **The positions (one fixed test set for every player below):**
  - From E9's main-result games of the two site finals against Lievaart's level 3 (the port, 4 plies): 400 games, replayed. They reproduce E9 exactly; the level-3 curve's check covers that.
  - Every position in them with 1–20 empty squares where the side to move has at least two legal moves.
  - Both sides' positions, the agents' and Lievaart's.
  - Identical positions (same discs, same side to move) kept once.
- **Exact values:**
  - Edax 4.7 at level 60 (an exact search), one thread, gives each legal move's exact final disc difference for the mover. That's the value of the position after the move, scored as Edax and tournaments do (empty squares go to the winner).
  - Positions where the next player must pass, or the game is over, are scored in our code.
  - The values are cached in `data/cache/edax/` (gitignored), so re-grading doesn't re-solve.
- **Checks, before any result is used:**
  1. **Our own solver agrees:** for every position with 12 or fewer empties, `perfect_play.move_values` (our exact win/draw/loss code) equals the sign of Edax's value for every legal move.
  2. **E10's line:** graded with Edax's values, the two finals keep or lose the draw at each of the line's last 18 positions exactly as E10 recorded (August 12, Nash 10).
  3. **Every Edax row is exact:** its depth equals the position's empties with no selectivity mark. The wrapper raises otherwise.
- **The measures, for one move in one position:**
  - **a mistake** if it gets a worse exact result than the position's best move (a win becomes a draw or loss, or a draw becomes a loss);
  - **discs lost:** the best move's value minus the move's value (0 for a best move).
  - Per player: the mistake rate and the mean discs lost over the fixed positions, overall and by empties (1–5, 6–10, 11–15, 16–20).
- **Players graded on the fixed positions:**
  - every checkpoint of the site's two runs, 51 each, greedy;
  - every nightly copy of both agents (visitor and control, all nights so far), as in F13;
  - two references: a random legal move (its exact expectation, the average over the legal moves) and Lievaart's level 3 (the port without endgame deepening, as in E9).
- **The finals in their own games** (the "real games" view), for each final's 200 games:
  - its own moves at 20 or fewer empties with a choice: mistake rate and discs lost;
  - each game's exact result at its first position with 20 or fewer empties (for the agent) against how the game ended, as a 3×3 table. A perfect player's result never changes, so this shows how many games the agent threw away in the endgame, and how many Lievaart did.
- **Figure F14:**
  - the mistake rate over training in F13's layout: August and Nash panels, the nightly copies from 1M;
  - reference lines for a random move and Lievaart's level 3.
- **Outputs:** `make endgame-grading` → `tables/e6-8x8/endgame_grading.{txt,json}`; F14 from `make figures EXPS=e6-8x8`.
- **No changes after seeing the results:** no change to the 20-empty limit, the positions, the players or the measures.
- **What it can't say:** positions with more than 20 empties aren't solved. So this measures the endgame only, not the opening or midgame against perfect play.

*Results (Dec 14)* (`tables/e6-8x8/endgame_grading.txt`, F14):
- **All three checks passed:**
  - the replays reproduce E9 (August 123-6-71, Nash 130-6-64);
  - our solver agrees with Edax on all 15,919 moves in the 3,823 positions with 12 or fewer empties;
  - on E10's line, August keeps the draw on 12 and Nash on 10, at the same positions E10 recorded.
- **The positions:** 6,924 (1–5 empties: 1,235; 6–10: 1,834; 11–15: 1,904; 16–20: 1,951).
- **On the fixed positions:**

  | Player | Mistake rate | Discs lost per move | Mistake rate at 1–5 / 6–10 / 11–15 / 16–20 empties |
  |---|---|---|---|
  | random legal move (expected) | 0.187 | 11.45 | 0.091 / 0.173 / 0.223 / 0.227 |
  | Lievaart level 3 | 0.068 | 3.81 | 0.037 / 0.056 / 0.083 / 0.084 |
  | August final | 0.061 | 3.93 | 0.024 / 0.053 / 0.067 / 0.086 |
  | Nash final | 0.060 | 3.61 | 0.017 / 0.056 / 0.071 / 0.079 |

  - **About 1 move in 16 changes the result** against perfect play in the last 20 moves, a third of random's rate. That's about the same as Lievaart's 4-ply search: slightly fewer result-changing mistakes, and about as many discs lost.
  - **Mistakes grow with the empties,** from about 2% in the last 5 moves to about 8% at 16–20 empties (random: 9% to 23%).
  - **Next to E10's line:** the line's endgame is unusually sharp. At 16 of its 18 positions only one move keeps the draw, and a random move loses the draw 65% of the time there, against 19% in these positions. So the line's 10–13 of 18 makes the finals' endgame look worse than it is in ordinary games.
- **Over training (F14):**
  - **The untrained nets play like random moves:** 0.194 and 0.190, against random's 0.187.
  - **Most of the learning is early:**
    - 0.114 (August) and 0.100 (Nash) after 20k games;
    - Nash is at or below Lievaart's 0.068 by 200k games, August by 320k.
    - That's the same pace as the level-3 curve (F13).
  - **After that, a slow drift down,** small next to the spread between neighbouring checkpoints:
    - August: mean 0.065 at 500–700k and 0.062 at 800k–1M (discs lost 4.08 → 3.95);
    - Nash: 0.061 → 0.060 (3.70 → 3.65).
  - **Nash learns the endgame faster** (0.069 at 200k against August's 0.085) and ends slightly better in discs (3.61 against 3.93).
- **The nightly fine-tuning changes nothing:** mean mistake rates over 15 nights are 0.062 (visitor) and 0.062 (control) for August, against the final's 0.061, and 0.060 and 0.059 for Nash, against 0.060 (the same as over 13 nights; rerun Dec 16). No visitor effect.
- **The finals in their own games** (their own moves with a choice at 20 or fewer empties): August 1,726 moves, mistake rate 0.068, 3.89 discs lost; Nash 1,816 moves, 0.057, 3.52 discs.
- **Where E9's games against Lievaart are won** (each game's exact result at 20 empties, for the agent, against how it ended):

  | | Won at 20 empties | → kept | → thrown away | Lost at 20 empties | → saved (Lievaart's mistakes) | Drawn at 20 | Over before 20 |
  |---|---|---|---|---|---|---|---|
  | August | 125 | 99 | 26 (21%) | 69 | 24 (35%) | 3 | 3 |
  | Nash | 143 | 113 | 30 (21%) | 51 | 18 (35%) | 5 | 1 |

  - **The agents win the game before the endgame:** at 20 empties they're already winning 125 and 143 of 200 games against Lievaart's level 3.
  - **Both sides then err:** each final throws away a fifth of its won positions, and Lievaart a third of its own. For August that nets out about even (125 won at 20 empties, 123 wins at the end). Nash gives back more than he gets (143 → 130).
  - The rows add up to E9's results: the games over before 20 empties were all losses.
- **For the talk:** against perfect play in the endgame, the agents make about a third of a random player's mistakes, about as many as a 4-ply search. Most of that is learned in the first 200–300k games, and it isn't perfect: Nash threw away 30 won endgames against Lievaart.
- **Time:** the first run took 76 s to solve every legal move of the 6,924 positions with Edax (6 jobs). With those values cached, a full run takes 222 s: 84 s replaying the games, 14 s for the checks, and 90 s choosing the moves of 102 checkpoints, 52 nightly copies and Lievaart.
- **A slip while building, caught by the line check:** `perfect_play.line_states()` has 61 positions (the 61st is the finished game), so the first run's line slice reached past move 60 and stopped. The slice now ends at position 59. The solver check had already passed.

*E11 plan (Dec 4; the user's request, after a family member asked about Edax. "Don't build anything yet, just add these to the plan.").*
- **Edax:** Richard Delorme's open-source engine, one of the strongest Othello programs. It searches the mid-game with a strong evaluation and solves endgames exactly, and Takizawa's proof was run on a modified version of it. It's GPL-3.0, so like Lievaart's C original it's downloaded at a pinned version into `data/cache/edax/` (gitignored), checked against a SHA-256, and built locally (`scripts/edax.py`, like `scripts/lievaart_c.py`). Only our wrapper is committed.
- **To check when building:**
  - that it builds on the Apple-silicon laptop;
  - which interface to drive it through (its command line or a protocol mode such as NBoard);
  - its evaluation-weights download;
  - the settings that make it deterministic: opening book off, one thread, a fixed level rather than a time limit;
  - what each level means: mid-game depth, and from how many empties it solves exactly.
- **The wrapper:** an `EdaxPlayer(level)` implementing `Player`, so the existing match code (`evaluate.play_match`) runs it like any opponent.
- **Matches (the user: "see how my agents do from the beginning and with random rollouts"):**
  1. **From the start:** one game per colour per level, deterministic, as in E9's start games.
  2. **From random openings:** the 100-opening bank (`data/openings_8x8.json`), each with both colours, so 200 games per agent per level, with Wilson intervals, as in E9's main result. *(Assumed that "random rollouts" means random openings like the other matches; confirm with the user before building.)*
  3. **A ladder of levels,** from a 1–2 ply search up to where the agents stop scoring, to show where they sit against a known-strong engine. Lievaart's L3, which the agents score ~0.63–0.66 against, gives a reference point.
- **Agents:** the 8 finals, with the site's two first. The Learning versions could be added once one is published.
- **Why it's worth having next to E9 and E10:**
  - Lievaart (E9) is a small, weak engine. E10 grades against perfect play, but only along one line and in the last 18 moves.
  - Edax plays whole games, close to perfectly, from any opening. It's the closest practical "against perfect play from the start".
  - It's also much like the boss's search script, but stronger: deep search plus an exact endgame.
- ***Built Dec 14*** *(the user: "go ahead with the Lievaart curve and the Edax ladder"; the "to check" list above, answered)*:
  - **Version:** Edax 4.7 (Oct 2026), the source tarball of tag v4.7, SHA-256 pinned. Its evaluation weights (`bin/data/eval.dat`) are in the tarball, so no separate download. `make edax` (`scripts/edax.py`) downloads, extracts and builds it in `data/cache/edax/` (gitignored), then runs the check below.
  - **It builds on the Apple-silicon laptop** in ~4 s with `make build ARCH=armv8.5-a OS=osx`, plus `-include time.h` on the command line: `util.h` uses `time_t` without including `<time.h>`, which Linux supplies indirectly and macOS doesn't. No source file is changed.
  - **The interface: its problem solver,** `edax -solve <file> -l <level> -n 1`. The wrapper (`src/othello_rl/edax.py`, `EdaxPlayer(level)`) writes a batch of positions in Edax's OBF format and reads the first move of each row's principal variation.
    - **Deterministic:** one thread, a fixed level, and Edax clears its hash tables before every position (`obf_search` → `search_cleanup`), so a position's move doesn't depend on the rest of the batch (tested).
    - **No opening book:** the solve mode never reads it.
    - **Passes** are answered by the wrapper without asking Edax.
    - **Cost:** ~0.1 s per batch to start the program and load the weights. 100 bank positions take 0.45 s at level 1 and 3.2 s at level 10.
  - **What a level means** (`LEVEL[level][empties]` in `src/search.c`): at level L ≤ 10, an L-ply search with Edax's evaluation, and an exact search to the end once 2L or fewer squares are empty. Level 1 plays the last 2 moves perfectly, level 10 the last 20.
  - **The check (`make edax`):** Edax's own benchmark positions (`fforum-1-19.obf`, `fforum-20-39.obf`: 39 positions with 14–24 empties, 12 with White to move) are read into our states, sent back through the wrapper at level 60, an exact search, and every move must be one of the file's best-scoring moves. All 39 are, in ~3 s. That checks the board format both ways, the side to move, the square names and the output parsing against answers the wrapper didn't produce.
  - **Tests** (`tests/test_edax.py`, 8; 3 skip without the build): the start position as Edax writes it, White to move, round trips, output parsing (with and without the N/s column, mixed case, a missing row), passes, the benchmark positions, batch independence, whole games against random.
- ***The ladder, fixed Dec 14 before running*** *(exploratory; the user's request, bending the Dec 14 cutoff as for the Lievaart curve, §4.8 E9)*:
  - **Agents:** the site's two finals, August (env-pool/seed0) and Nash (negamax-naive/seed1).
  - **Levels:** 1–10 (1–10 plies, exact from 2–20 empties).
  - **Games:** E9's main-result setting with Edax in place of Lievaart: 200 bank games per agent and level (the 100 openings, each with each colour), greedy, CPU, generator seeded 0, then the two games from the standard start.
  - **Recorded:** score with a Wilson 95% interval, W-D-L, and the mean final disc difference (agent minus Edax), so the ladder still says something if the agents lose nearly every game.
  - **Outputs:** `make edax-ladder` → `tables/e6-8x8/edax_ladder.{txt,json}`.
  - **If a checkpoint curve against Edax follows** (not yet approved), its level is fixed now: the lowest level at which both finals score below 0.5. If that's level 1, the curve's main measure is the disc margin, not the score.
  - **No changes after seeing the results:** no added levels, agents or openings.
- ***Ladder results (Dec 14)*** (`tables/e6-8x8/edax_ladder.txt`; scores with Wilson 95% intervals, 200 bank games each):

  | Edax level | August | Nash | August's margin | Nash's margin |
  |---|---|---|---|---|
  | 1 | 0.412 [0.347, 0.482], 80-5-115 | 0.585 [0.516, 0.651], 116-2-82 | −6.9 | +3.1 |
  | 2 | 0.107 [0.072, 0.158], 19-5-176 | 0.177 [0.131, 0.236], 34-3-163 | −28.0 | −23.0 |
  | 3 | 0.037, 7-1-192 | 0.058, 11-1-188 | −35.7 | −32.9 |
  | 4 | 0.007, 1-1-198 | 0.018, 2-3-195 | −41.9 | −40.1 |
  | 5 | 0.003, 0-1-199 | 0.010, 2-0-198 | −44.3 | −43.4 |
  | 6–10 | 0–1 wins per level, 0.000–0.005 | 0–1 draws per level, 0.000–0.003 | −46.3 to −51.1 | −44.3 to −50.1 |

  - **The agents sit between Edax's levels 1 and 2.** Level 1 is the only level they compete with: Nash scores 0.585 and August 0.412, and the two intervals don't overlap. Level 2 wins 163 and 176 of the 200 games, and from level 3 the agents score under 0.06.
  - **Level 1 compares the evaluations at about equal search.** Our agents look one move ahead (the greedy move by Q). Edax's level 1 does the same with its own evaluation, plus playing the last 2 moves exactly. So, roughly: Nash's learned values are about as good as Edax's evaluation for picking a move, and August's somewhat worse. One more ply of search with a strong evaluation beats both.
  - **The evaluation matters more than the depth:** the agents score 0.63–0.665 against Lievaart's level 3, a 4-ply search with a crude evaluation (E9), but 0.04–0.06 against Edax's level 3, a 3-ply search.
  - **The margins keep separating the levels after the scores reach 0:** the mean final disc difference falls from −6.9 (August) and +3.1 (Nash) at level 1 to about −50 at levels 9–10, out of 64 discs. The level-10 games end around 7–57.
  - **Nash's margin is better than August's at all 10 levels,** by 0.9 to 10 discs. That fits E9 (Nash 0.665 to August's 0.630 against Lievaart's level 3) and F11 (Nash's values near the truth along the perfect line).
  - **From the standard start** (one deterministic game per colour, anecdotes): August wins both at level 1 (36-28, 44-20); Nash splits at level 1 and wins one game at each of levels 2 and 3 (34-30, 36-28). Every other start game is lost.
  - **The curve level, by the rule fixed above:** the lowest level at which both finals score below 0.5 is **level 2** (August 0.107, Nash 0.177). It isn't level 1, so a curve's main measure would be the score. *(A curve isn't approved; this only records the rule's answer.)*
  - **Reproducible:** Nash at level 3, replayed, gives the same W-D-L, score, interval, mean margin and start games.
  - **Times:** 54 min wall at 4 jobs, while the Lievaart curve ran on 6 more processes. Per-job times (43–1,660 s) mostly measure waiting for the CPU, so they aren't recorded as costs. Edax alone is fast (100 positions: 0.45 s at level 1, 3.2 s at level 10).
  - **For the talk:** the agents beat simple engines (Lievaart, the positional player) but lose to any search with a strong evaluation. That matches the user's experience with online engines.
- **Later, separately: Edax games as training data** *(the user, Dec 4: "that can come later though for personal exploration")*.
  - **The worry is fair.** An agent trained on Edax's games, against Edax or imitating its moves, is then tested in-distribution by Edax matches. A better score could mean it learned Edax's lines and that level's blind spots, not that it got stronger in general. It's the same reason Lievaart was kept out of the visitor gate (§5.6).
  - **Mitigations, if it's done:**
    - Keep yardsticks that no training touches: E10's exact measures (graded against the solver and Takizawa's line, not an opponent's style), Lievaart, the positional player, visitors, and the boss's script if he agrees.
    - Test against Edax only at levels and from openings that training didn't use. For example, train from half of a new opening bank and test from the other half.
    - Keep a control copy trained without Edax data, as the nightly fine-tuning does for visitor data.
    - Run it as its own copy, not in the visitor fine-tuning: Edax data there would confound visitor vs control.
  - **Not for the report or the talk:** it starts after Dec 16, if at all.

**Compute:** On Tue Nov 24, measure games/s and gradient steps/s on your laptop and server, then fix the 6×6 game budget so one run takes ≤ 6 h. ~~Run as many seeds in parallel on the server as it has cores for (`tmux`), and `rsync` `runs/` back.~~ *Revised Nov 24: the server is too small (below), so every 6×6/8×8 run goes on the laptop GPU, four at a time (`JOBS=4`; `DEVICE` defaults to `mps` on macOS). Keep the laptop plugged in and awake: run sweeps under `caffeinate -i`, inside `tmux` so closing the terminal doesn't kill them, with the lid open. Watch them with `make watch` (Nov 25): one bar per run, games out of its fixed budget, the latest score vs positional (accuracy on 4×4) and vs the previous checkpoint, an ETA, and flags for stalled or failed runs. Bars move at eval points.* **Fallback:** if the 12 E2 runs can't finish by Thu Dec 3, run 3 seeds for the A pair and 2 seeds for the N pair (10 runs).

Measured Nov 19 on the laptop (M1 Pro): one Double-DQN gradient step at batch 256, with the §4.5 network. Steps per game and per-run times were recomputed Nov 23 for both sides' transitions (D2), which doubles both.

| | CPU (8 threads) | GPU (`mps`) | Steps per game | Gradient steps alone, per run |
|---|---|---|---|---|
| 6×6, L = 4 | 104 ms | 7.6 ms | ≈ 2 | 200k games: ~11.6 h CPU / ~50 min GPU |
| 8×8, L = 5 | 198 ms | 11.2 ms | ≈ 3.8 | 500k games: ~104 h CPU / ~6 h GPU |
| 4×4, L = 3 *(Nov 24)* | 50 ms (1 thread; 2–8 threads are slower) | 3.8 ms | ≈ 0.75 (measured) | 30k games: ~19 min CPU / ~1.5 min GPU |

The 4×4 row is from the debugging ladder: a whole 30k-game run took 5½ min on `mps` with two runs sharing the GPU, and 2¼ min for rung 1, which stores only the learner's moves (≈ 0.38 steps per game).

**Whole-loop measurement (Nov 24, laptop M1 Pro, `scripts/throughput.py`).** The script times the real training code: self-play rounds (naive, and pool-style with 8 distinct opponent networks as the worst case), full gradient steps (replay sampling with D4 augmentation, three forward passes, backward, clipping, Adam), and one eval point. It then projects a full run. On the GPU the real step is slower than the bare network step above (11.5 vs 7.6 ms on 6×6) because of the CPU-side sampling and three forward passes. Run hours are for the current budgets (6×6 200k games, 8×8 500k placeholder) at `transitions_per_grad_step` 16 / 32, pool-style:

| | Self-play (naive / pool) | Gradient step | Eval point | Run hours, tpgs 16 / 32 | Games in the limit, tpgs 16 |
|---|---|---|---|---|---|
| 6×6 `mps` | 2.5–2.8 / 3.6 ms per game | 11.5 ms | 1.0 s | **1.5 / 0.8 h** | ~820k in 6 h |
| 6×6 CPU, 1 thread | 3.7 / 4.7 ms | 89.7 ms | 1.3 s | 10.2 / 5.3 h | ~118k |
| 6×6 CPU, 4 threads (fastest) | 2.6 / 3.6 ms | 75.6 ms | 1.0 s | 8.6 / 4.4 h | ~140k |
| 6×6 CPU, 8 threads | 2.6 / 4.4 ms | 103.7 ms | 1.2 s | 11.8 / 6.0 h | ~102k |
| 8×8 `mps` | 5.9 / 7.7 ms | 15.5 ms | 2.6 s | **9.2 / 5.1 h** | ~1.31M in 24 h |
| 8×8 CPU, 1 thread | 21.5 / 23.7 ms | 324 ms | 8.1 s | 172 / 88 h | ~69k |
| 8×8 CPU, 4 threads | 11.1 / 16.6 ms | 172 ms | 4.8 s | 92 / 47 h | ~130k |

Several 6×6 runs sharing the laptop GPU (2 torch threads each): 2 at once take 15 ms per step and 1.8–2.0 h per run; 4 at once take 20–23 ms and 2.4–2.8 h per run. Four together finish ~1.5 runs per hour, about twice one alone. At that rate the laptop GPU alone could do all 12 E2 runs in three batches of four, ~8½ h at 200k games. Gradient steps dominate everywhere. Self-play is ≤ 15% of a GPU run, and evaluation is negligible: under 3 min per run on every board.

- **6×6:** 200k games fits the 6 h limit easily on the laptop GPU at `transitions_per_grad_step: 16`, so no fallback is needed there. On a CPU, 16 doesn't fit (8.6 h even at the best thread count), and 32 does (4.4–5.3 h).
- **8×8:** 500k games takes ~9 h on the laptop GPU alone, so a 24 h budget fits ~1.3M games. CPU is out (≥ 92 h).
- **Budgets (decided Nov 24).** The holiday leaves spare GPU time, so the pilots get generous budgets, and the experiments' budgets are set on Nov 30 from the pilots' curves instead of guessed now. 6×6 pilots: 400k games, ~3 h alone or ~5.5 h with four sharing the GPU. E2 is then 200k–400k: ~8½–16½ h for all 12 runs, four at a time, either way done before the Dec 3 fallback deadline. P8: 1M games, ~18.4 h alone on the GPU. E6 is ≤ 1M, set at gate 2. Replay and eval spacing follow the budget rule in §4.5. *(Decided early, Nov 25: E2 400k, E6 1M with 2 seeds per condition. See the Nov 30 timeline items.)*
- **Server (measured Nov 24):** 2 ARM cores (Neoverse-N1, aarch64), ~11 GB RAM, no GPU. With 1 torch thread: 6×6 self-play 7.7 / 9.1 ms per game, gradient step 445 ms, eval 3.0 s, so a 200k-game run takes **50 h** (25 h at tpgs 32). 8×8: 26 / 29 ms per game, 783 ms per step, 11.3 s per eval point, so 500k games take **412 h**. That's ~5× slower per core than the laptop CPU and ~39× slower than the laptop GPU. **Decision: E1, P, E2, P8 and E6 all run on the laptop GPU.** The server is only useful for low-priority 4×4 work such as E7's 4×4 half, one run at a time so the user's sites keep a core.
- **`transitions_per_grad_step` stays at 16** for every condition. The 32 fallback was only for CPU-only training, which no experiment uses now.
- **8×8 shares the laptop GPU with E2 by taking turns.** E2 has priority: E6 starts only after E2 finishes. The P8 pilot runs over the holiday next to the 6×6 pilots, which aren't E2.

Self-play, inference, and evaluation come on top. **On CPU only, gradient steps alone take ~11.6 h per 6×6 run, about twice the 6 h limit, so 6×6 needs a GPU.** If one isn't available for all 12 runs, set `transitions_per_grad_step: 32` for every condition. That restores ≈ 1 step per game, with each transition sampled ≈ 8× instead of 16×. Decide this at the Nov 24 throughput measurement, before E1. Runs that share cores with `--torch-threads 1` are slower still. Train on a GPU wherever one is available: the laptop's (`DEVICE=mps`) is 14–18× faster than its CPU on this network.

**8×8 gates (D9).** 8×8 runs only if both gates pass. If either fails, 8×8 returns to Won't and nothing else in the plan changes.
- **Gate 1 (Tue Nov 24, throughput):** measure 8×8 alongside 6×6, then set `games` in `configs/8x8.yaml` (and rescale `replay_capacity` to ≈ 10% of all transitions, both sides, D2). It passes if one 8×8 run of that budget fits in ≤ 24 h on hardware E2 doesn't need. A CPU-only setup fails.
- **Gate 2 (Mon Nov 30, pilot review):** it passes if (a) the 6×6 pilots learned (≥ 50% vs positional, the §7 bar) and (b) P8 reached ≥ 50% vs positional on 8×8. *Passed Nov 25, reviewed early once every pilot had finished: the 6×6 pilots score 0.88–0.92 vs positional, and P8 scores 0.88.*
- **Cutoffs:** results by Sun Dec 6 earn a slide; results by Mon Dec 14 go in the report; later results are dropped. *(Nov 30: the talk moved to Dec 3, so a result earns a slide only if it exists by Wed Dec 2. Dec 1: the talk moved to Wed Dec 16, so the slide cutoff is Sat Dec 12 (M4). The report cutoff stays Mon Dec 14.)* 8×8 never takes compute from E2, and it never justifies a code change after M2.
- **Scope:** score vs random/greedy/positional, self-play score (D5), F9, and *(added Nov 27)* E3's round robins, which run on the CPU in minutes (§4.7). No regret or endgame metrics on 8×8.

### 4.9 Figures

| ID | Figure | Used in |
|---|---|---|
| F1 | 4×4 optimal-move accuracy vs games: two panels (A, N), naive vs pool, seed bands + chance line | slides, report |
| F2 | 6×6 score vs positional (and random/greedy in the appendix), same two-panel layout | slides, report |
| **F3** | **Self-play score and external score on the same axes, flat line vs moving line** (headline figure) | slides, report, demo |
| F4 | Cross-play heatmaps, naive vs pool. *(Nov 27: three files per experiment, below)* | report (slides if striking) |
| F5 | 6×6 endgame accuracy vs games | report |
| F6 | Q-value heatmaps on 2–3 teaching positions across checkpoints | slides, demo |
| **F7** | **Self-history regret by reference checkpoint index for final naive vs pool agents** (MADRID Fig. 4b analog), plus a regret grid over (empties × disc differential) (Fig. 6 analog) | slides, report |
| F8 | 4×4: checkpoint-estimated vs true regret | report (slides if time) |
| T1 | Summary table: §4.7 numbers, mean ± std across seeds, with the (pool − naive) gap per target type (H4). *(Nov 27: plus a "From start" column, below)* | slides, report |
| F9 | *(Could, E6)* 8×8: score vs positional and self-play score, A-naive vs A-pool, two seeds each (F2/F3 layout, same code) | report; slides if done by Dec 6 |
| F10 | *(Could, E7)* 4×4 accuracy vs games (F1 layout), old vs new settings, per condition with seed bands. Does faster value propagation help every condition equally, or does it change the naive-vs-pool gap? | report (discussion or appendix) |
| F11 | *(E10, Dec 4)* Each 8×8 final's value estimate (max Q for the side to move) at each move of Takizawa's perfect line, F1 layout (env \| negamax panels, naive vs pool, seed bands). The truth is 0, a draw, everywhere: N's finals sit near 0, A's well above. The y ticks name loss, draw and win, so the dotted line at 0 has no label. The midgame sawtooth is the side-to-move bias (E10 notes). `figures/e6-8x8/f11_perfect_line.pdf` | slides, report (user's call) |
| F12 | *(E10, Dec 4)* Moves matching the perfect line (of 60) against training games, every checkpoint of the 8 runs, F1 layout, with the random-move baseline as the reference line. `figures/e6-8x8/f12_perfect_agreement.pdf` | slides, report (user's call) |
| F13 | *(E9's level 3 across training, added Dec 14)* Score against Lievaart's level 3 at each of the 51 checkpoints of the site's two runs, one panel each (August \| Nash), with the Wilson 95% band; then each nightly copy's score in the same setting from 1M games on (visitor and control, categorical slots 3 and 7, markers and a legend since aqua is under 3:1 on white). Dotted lines at an even score and where the fine-tuning starts. Drawn from `tables/e6-8x8/lievaart_curve.json` by `make figures EXPS=e6-8x8`. `figures/e6-8x8/f13_lievaart_curve.pdf` | slides, report (user's call) |
| F14 | *(E10's endgame grading, added Dec 14)* The share of moves that make a mistake (a worse exact result than the best move) on the fixed endgame positions (1–20 empties from E9's games of the site's finals), at each of the 51 checkpoints of the site's two runs, then each nightly copy from 1M games on. F13's layout and colours, drawn by the same code. No band: every player is graded on the same positions. Dashed: a random legal move's expected rate; dotted: Lievaart's level 3. Both are labelled at their right end. `figures/e6-8x8/f14_endgame_grading.pdf` | slides, report (user's call) |

*Implemented Nov 24 (`scripts/analyze.py`, `make figures`; `EXPS=...` picks experiments): F1, F2 (+ `f2_scores_appendix.pdf` with random and greedy), F3, F5, T1.* *F4 implemented Nov 27* (from `make crossplay`'s files; [skip] until they exist). *F7 and F8 implemented Nov 28* (from `make regret`'s files, [skip] until they exist; the layouts were chosen by the user from proposals):
  - **F7** (`f7_regret.pdf`, one per experiment; the report's main text uses 6×6):
    - **Two line panels, env | negamax, naive vs pool as in F1:** for each earlier checkpoint, the share of positions where it has regret > 0 against the final agent (self-history), as mean and min–max band over seeds.
    - **A grid panel:** mean max held-out regret per (empties × disc differential) cell, pooled over every run, because the conditions' grids look alike. Cells with fewer than 5 positions are blank.
    - **Bins:** 1 empty square × 2 discs on 4×4, 2 × 4 on 6×6. The disc differential has the parity of the disc count, so 1-wide bins would leave every other column empty.
    - **Colours:** the palette's sequential blue.
    - **Ticks** *(Dec 4)*: the colour bar has round ticks, every 0.25 up to a maximum of 1 and every 0.5 above it, and the grid's x axis has a tick every 5 discs on 4×4 and every 10 on 6×6.
  - **F8** (`f8_true_vs_checkpoint_regret.pdf`, 4×4): of the positions where the final agent loses a result π\* keeps, the share that k references drawn at random also find, against k on a log axis. Curves for self-history and held-out checkpoints (mean and min–max band over all 20 runs), and one point for the 3 heuristics.
    - **Exact:** `regret.recovery` computes the expectation over the draws in closed form, so the curves have no sampling noise. If m of n references find a position, k of them all miss it with probability C(n−m, k)/C(n, k).
  - **Tests:** 12 of 12 planted bugs were caught. `regret.regret_grid` now takes the files' empties and disc-differential arrays, not States, and also returns the counts.
- **F4 files:**
  - `f4_crossplay.pdf`: one heatmap per condition, mean over seeds (the seeds share their checkpoints, so the cells line up). Cell (i, j) is checkpoint i's score against checkpoint j, from the first trained checkpoint (top left) to the final one (bottom right).
  - `f4_final_vs_earlier.pdf`: the heatmaps' bottom rows as curves, in F1's layout: the final checkpoint's score against each earlier one, mean and min–max band over seeds. Below the dotted line, an earlier checkpoint beats the final one (H2).
  - `f4_finals.pdf`: one row of three panels per matrix in `crossplay_finals.json`. The top row is from the opening bank (final checkpoints). The bottom row is from the starting position (each run's last 5 checkpoints, §4.7), added Nov 27; a file without a start matrix draws the top row alone. The three panels:
    - the across-run matrix, runs grouped by condition;
    - its condition-vs-condition block means, with the values printed (`evaluate.block_means`, shared with `scripts/crossplay.py`);
    - each run's mean score against every run of the other conditions, one dot per seed, which shows the seed spread behind the block means.
    - **Scales:** the rows have separate colour scales, because the start position's differences are several times the bank's. The per-run panels share one y axis across the rows, so the sizes compare directly. On 6×6 the bank's dots run 0.48–0.52, while the start position's run 0.32–0.76. The start-position condition means are A-naive .41, A-pool .40, N-naive .54 and N-pool .65. On 4×4 the start row is ~0.5 throughout, since White wins nearly every game.
- **F4 colours:** the dataviz diverging pair, blue ↔ red with a neutral grey midpoint at 0.5. Blue means the row player scores more than half. The blue arm is the palette's sequential ramp (steps 200, 450, 650); the red arm matches it in OKLab lightness at every step (0.81, 0.58, 0.39), so neither side looks bigger. The scale is symmetric around 0.5 and rounded up to 0.05. Each figure's panels share one scale, except `f4_finals.pdf`, where each row has its own.

Conventions:
- **Layout:** two panels, env | negamax, colour = sampler. Curves are the mean over seeds, with a band spanning the lowest to highest seed. Only eval points every seed has reached are used, so a run still in progress shortens its curve rather than skewing it.
- **T1 cutoff:** every run is cut at the shortest run's last eval point, and the table note says so.
- **Reference lines** (chance, even score) are dotted and labelled.
- **F3:** solid = external metric (accuracy on 4×4), dashed = score vs the previous checkpoint.
- **Style:** the dataviz skill's reference palette, slots 1–2. It passes the colour-blind and contrast checks on white: CVD ΔE 24.7, normal-vision ΔE 33.6, and both colours ≥ 3:1 against the page.
- **Size:** 5.5 in × 1.6–1.7 in.
- **T1 outputs:** two booktabs tables using the report's condition macros (`t1_summary.tex` and `t1_stability.tex`, below), plus a plain-text copy of all columns (`t1_summary.txt`). Condition rows are mean ± sd over seeds; gap rows (pool − naive per target, and H4 = env gap − negamax gap) are difference of means ± SE.
- **T1 target-gap rows** *(added Nov 27)*: negamax − env under each sampler, between the pool − naive rows and H4, difference of means ± SE.
  - **No second interaction row:** H4 is the 2×2 interaction, the same number (up to sign) whichever factor's gaps it's written with.
  - **What they show:** the target effect lives in different columns on different boards.
    - 4×4 accuracy: +0.027 ± 0.003 under both samplers.
    - 6×6 Final vs positional: −0.008 ± 0.011 and −0.012 ± 0.003, so A is slightly ahead.
    - 6×6 From start: +0.139 ± 0.058 and +0.254 ± 0.064.
  - **Tests:** three planted bugs were all caught (the gap's sign, the wrong sampler, the label macro).
- **T1 "From start" column** *(added Nov 27)*. Each run's start-position cross-play score against every run of the other conditions: `crossplay_start_scores`, the same number as F4's bottom-right panel, from `crossplay_finals.json`.
  - **When it appears:** only if that file has a start matrix covering as many seeds of each condition as the logs. Otherwise it is left out with a note, so a stale file from before E2+ can't mix 3 seeds into a 5-seed table.
  - **Gap SEs are rough.** They treat runs as independent, but the runs played each other: a direct A-pool vs A-naive game counts for one run and against the other. The footnote says so. The exact permutation test (§4.8 E3 results) is the better test.
  - **T1 has no target-gap row,** so the column's main result, N above A, shows only in the condition rows. On 6×6 those are .406 / .398 / .544 / .652. The pool − naive gaps are −0.007 ± 0.051 under A and +0.107 ± 0.069 under N; H4 is −0.115 ± 0.086. On 4×4 the column is 0.498–0.503 everywhere.
  - **Tests:** eight planted bugs were all caught: bank scores used instead of start, seeds out of order, the checkpoint count wrong, a stale file not left out, one seed repeated, gap rows missing the column, and the footnote or tabular spec using the old column count.
- **T1 is two LaTeX tables** *(decided Nov 27)*.
  - **Why:** the one-table version didn't fit the report's 5.5 in text width. E2's table body was 127 pt too wide (≈ 7.2 in), and 204 pt (≈ 8.3 in) with From start. The footnote was an unwrapped `\multicolumn{…}{l}` line, 287 pt too wide on its own. Even in footnotesize with 3 pt column gaps, all six columns stay 126 pt too wide, so there's no single table in small type.
  - **The split:**
    - `t1_summary.tex` is the main text's Table 1: Final, Spearman ρ, From start.
    - `t1_stability.tex` is the appendix's `tab:stability`, with E2's table above E1's: Peak, Max drawdown, Forgetting events. On 6×6 those columns measure eval noise (§4.8 E2), which is why they go to the appendix.
    - Between them every T1 number appears once. `t1_summary.txt` keeps every column.
  - **Notes:** each table is a booktabs tabular inside a `threeparttable`, with notes below that wrap at the table's own width. Each table's notes define its columns. `report/main.tex` loads `threeparttable`, captions both tables, and points the 6×6 draft paragraph at `tab:stability`.
  - **Checked:** the whole report compiles with tectonic with no overfull boxes. A rendered page shows both tables inside the text width.
  - **Tests:** eight planted bugs were all caught: a column in both tables or in neither, columns reversed, values not under their headers, the wrong decimals, the notes swapped, no `threeparttable`, and the appendix table not written.
- **Commit `figures/` and `tables/` only for finished experiments.** The report includes them by path, and `runs/` isn't committed, so they're how the results reach the repo. A pilot's or a running experiment's figures are snapshots that would go stale.
- **Figures are reproducible byte for byte:** PDFs are saved without a creation date, so redrawing unchanged data leaves committed files unchanged in git. *(Added Nov 25; the redraw changed E1's committed PDFs once.)* That holds only for a fixed environment. On Nov 27 a `uv run` re-synced `.venv` and upgraded four small packages: fonttools, pyyaml, filelock and packaging. torch, numpy and matplotlib were untouched. The fonttools upgrade changes the embedded font bytes of every PDF but not one pixel: all 12 E1/E2 figures rendered identically at 200 dpi. Use the Makefile's `.venv/bin/python`, not `uv run`.
- **Tests:** `tests/test_analyze.py` and `tests/test_evaluate.py`. Nine planted bugs (drawdown window, event counting, threshold strictness, final, curve alignment, gap and H4 signs, the T1 cutoff, std from one seed) were all caught. For F4, seven more were caught too (Nov 27): the earlier checkpoint's score plotted instead of the final's, mismatched seeds averaged, the colour scale rounded to nearest (which can clip), no minimum scale, conditions keyed backwards, transposed block means, and the PDF timestamp back. For the start-position row, eight more were caught:
  - the bank matrix drawn in the start row;
  - a run's own condition counted in its mean;
  - the shared y range taken from the top row only, or leaving out the even line;
  - the title's games per pair or checkpoint count wrong;
  - the rows swapped;
  - a crash on files without a start matrix.

  The even-line case was missed at first, since the fixture's dots straddle 0.5, and a test was added for it.

---

## 5. Web demo spec

### 5.1 What visitors can do

1. **Play the agent** on a 6×6 board, or on 8×8 if the 8×8 agent qualifies (§5.3). Pick a color and pick an opponent snapshot: *Untrained → Early → Midway → Final*.
   - **Move preview** *(Dec 3, requested by visitors; off by default)*. A "Move preview" toggle sits under "Legal moves". With it on:
     - **First click:** a legal square shows the board after that move, with the new disc marked by a dashed gold ring and the discs it would flip in the visitor's colour, each with a solid ring. The status line says how many it flips. Nothing is played, and nothing is recorded.
     - **Second click** on the same square (or Enter) plays it. Another legal square moves the preview there.
     - **Anything else clears it:** a click or tap anywhere else on the page, Escape, an illegal square, or turning the option off. *(Dec 3: one page-level `pointerup` listener clears it unless the tap was on a square that takes one, class `.open`. It was a `click` listener with legal squares marking their clicks handled, but iPhones send no page-level click for a tap on something that isn't clickable, so a tap on the background didn't clear it there. A scroll ends in `pointercancel`, so scrolling clears nothing. "Built Dec 3: UI fixes" below.)*
     - **Code:** `web/src/preview.ts` (`clickLegal`), `previewText` in `labels.ts`, and the `preview` option of `renderBoard`.
     - **Checked:** in headless Chrome, 14 checks passed, covering the default single click, preview, switching, each way of clearing, playing on the second click, keyboard, hidden legal moves, and no horizontal scroll at 360 px. Plus 3 unit tests; 44 web tests pass.
   - **Undo** *(Dec 3, the user's request)*. An "Undo" button next to Pass (under the status line; beside the board on wide screens, "Built Dec 3: UI fixes") takes back the visitor's last placed disc, with the agent's reply and any passes after it, so it's their turn again. It can be pressed again and again, back to their first disc.
     - **Shown** once they've placed a disc, including while the agent is thinking (its reply is then dropped). **Hidden** once the game is over: a finished game stays finished, so the visitor plays again rather than retrying from the end.
     - **A forced pass isn't a disc,** so undo goes back past it to the visitor's last disc. Undo also clears a move preview and the "can't play" notice, and refreshes the ranks overlay for the restored position.
     - **The user's view of probing:** with unlimited undo a visitor can try Nash's replies until a line wins. "Even if users are undoing to find lines that beat Nash, they're still finding lines that beat Nash, which is what I care about."
     - **Code:** `Game.canUndo` / `Game.undo` in `web/src/game.ts`, which rebuilds the position by replaying the kept moves; `undoMove` in `ui/play.ts`; `recordUndo` and `sendKey` in `record.ts`.
   - **Legal moves can be hidden** *(Dec 1)*. A toggle, on by default, dots the squares the visitor can play. Turned off, every empty square looks and responds the same, and an illegal tap says why it can't be played, so a player who knows the game finds their own moves. Details in §5.2's notes.
   - **Passes are never automatic for the visitor.** With no legal square, the board says so ("No legal moves: you must pass") and the visitor presses a Pass button themselves, so it's clear the pass was forced. When the agent has to pass, the board says so too ("The agent has no legal moves and passes"). A turn with a single legal square is an ordinary turn: the visitor taps it. (The Python game runner auto-plays forced passes, but it only runs bot-vs-bot games for training and evaluation; this rule is for the play view.)
2. **See what it's thinking.** A toggle ("Show the moves it would pick") numbers the visitor's legal squares by how the agent ranks them from the visitor's side: 1 is the move it would play in their place, then 2 and 3. Moves less than 0.02 apart in Q share a rank, and the rest keep the plain legal-move dot. A gold ring marks the one move the agent would actually play (its greedy choice), so when several moves share rank 1, only that one is ringed and the others just show a 1. *(Nov 29: ranks replaced the win probability `(Q+1)/2`, because Q isn't a win chance (§5.3). Dec 1: the ring moved from every rank-1 move to the single pick, at the user's request.)*
   - **Planned Dec 5, to build Sun Dec 6: a values sub-toggle** *(the user's request, for their own curiosity while playing; it also backs up the "Why the board shows ranks" topic)*.
     - **Why:** playing Black against Nash, nearly every move ends up labelled 1 late in the game. A check on Dec 5 (Nash as White vs positional) explained it: from about 30 empties on, Nash rates every Black move −0.98 to −0.99, within the 0.02 tie, and by 16 empties −1.00. At the start, August rates her own move +0.74 and Black's best reply +0.76, so she thinks both sides are winning. Nash rates his own move −0.03.
     - **The toggle:** indented under "Show the moves … would pick", shown only while that box is ticked (hidden, not greyed out), in the agent's name and pronoun ("Show his values for them"). The caption explains the scale and says these are guesses, not win chances. The user writes the final wording.
     - **The numbers:** Q × 100 as whole numbers from −100 to +100, from the visitor's side. They fit a square sized for one digit and keep the sign, and they don't look like percentages, which would invite the misreading that `(Q+1)/2` was dropped for.
     - **The board:** with it on, every legal move shows its value in place of the rank, not just ranks 1–3. The gold ring still marks the pick, and the screen-reader label adds the value.
     - **The agent's side:** the status line adds the agent's value for its own position, e.g. "Nash played c5 and rates his position +99. Your move." Against August early on, both sides read about +75. The nerd section can point to the toggle; the user writes that text.
     - **Recording unchanged:** values only show when the ranks are on, which games already record. A new field would mean redeploying the collector.
3. **Watch it learn.** A slider over training checkpoints updates (a) Q heatmaps on teaching positions and (b) the learning curve, with the flat self-play line (F3) and the current checkpoint marked.
4. **Pick an A or an N agent** *(promoted from Could, Nov 29; **built Nov 30**, §5.2)*. *(Dec 1, the user: display names chosen, and put on the site the same day. The report and talk keep A and N for the two targets.)*
   - **August for A,** after Antoine Augustin Cournot, whose 1838 duopoly has each firm best-respond to the other: A's target learns a best response to its opponents. Repeatedly best-responding to the opponent's last move is the "Cournot adjustment process", which is what A-naive does. The demo's A is A-pool (env-pool/seed0), which best-responds to a mix of past selves, closer to fictitious play (Brown 1951; convergence in two-player zero-sum games by Julia Robinson, 1951).
   - **Nash for N,** after the Nash equilibrium. N learns values as if both sides play their best, and in a two-player zero-sum game that's the equilibrium value. The name is a nod, not a claim of perfect play. The demo's N is N-naive (negamax-naive/seed1), the strongest N run by the §5.3 rule; for N, the sampling only changes which positions it sees.
   - **The line for the talk:** a Nash equilibrium is where each side's strategy is a best response to the other's. August learns the best response to the players it has met; Nash aims for the equilibrium.
   - **On the site (Dec 1):** the labels come from `AGENT_LABELS` in `src/othello_rl/export.py`, now `{"a": "August", "n": "Nash"}`, and the shipped `manifest.json` was edited to match.
     - The About section names them too. Its cross-run sentence now says "the negamax runs" and "the opponent-as-environment runs" instead of "N's agents" and "A's".
     - The ids `a` and `n` are unchanged, since every stored game record uses them.
     - The status line still says "the agent". *(Changed Dec 2, the user's request: it names the agent, e.g. "Nash is thinking…", "Nash played c5. Your move.", "Loading August…". `statusText` in `web/src/game.ts` takes the name.)*
   - **Labels for the fine-tuned versions (§5.6; Dec 1, the user agreed).** Only one A and one N keep learning in public: the visitor copies. The controls are never shown and get no display names.
     - **The fine-tuned versions keep the names, with a version label,** e.g. "August · Original" and "August · Learning (updated Dec 20)" on the site's version toggle.
     - **A name stands for a method,** so it carries over: the copies start from the same weights with the same target. New names would mean four names for two methods.
     - **The names fit the learning versions even better:** once August trains on visitor games, "the players it has met" includes the visitors.
     - **A date suits a version that changes** whenever a night passes the gate: it says the agent is still learning and how fresh it is.
     - **The originals are labelled "Original".** The About text should say they're the class project's results and never change. Each has its own Untrained → Final ladder. With the ranks on, visitors can see that the two targets prefer different moves.
     - **Built Dec 2 (the user's request):** a **Version** picker, *Original | Learning*, under the agent picker. The date goes in the caption under it, not in the button label ("Updated Dec 5, …"). Learning hides the training-stage ladder, since it's one net. Until a night passes its gate, Learning plays the original's final net, and its caption says so. Details in §5.6, "Built Dec 2".
     - **About text (Dec 2, drafted for the user to reword):** a paragraph after the ranks paragraph explains the two versions:
       - the Original never changes, and it has the earlier-stage ladder;
       - Learning keeps training overnight, partly on visitors' saved games;
       - a new version replaces Learning only if it scores ≥ 55% against it over 400 games;
       - until one passes, Learning plays like the Original.
       It's worded so it doesn't go stale after the first pass, and it points to the picker's caption for the update date.
     - **The picker's captions name the selected agent** ("Nash keeps training overnight, …"), in the singular *(Dec 2, the user's request; `versionCaption` in `web/src/labels.ts`)*.
     - **The thinking toggle uses the selected agent's name and pronoun** *(Dec 2, the user's request)*. For example, "What Nash is thinking", "Show the moves Nash would pick", "…what he would play…", and for August "she". The pronouns are `PRONOUNS` in `web/src/labels.ts`, by id; an agent with no entry gets "they". Names stay in `AGENT_LABELS` (`src/othello_rl/export.py`), so renaming an agent means changing both places.
5. *(Could)* **Watch two snapshots play** each other, or an A agent play an N agent.
   - *(Could, future improvement; the user's call, Nov 30)* **Lookahead:** the agent searches a few plies with its net's values (shallow negamax), and solves the last ~10 empties exactly. It would be offered as a labelled option, keeping the plain net as the default, so the demo still shows what the network learned. N's values are minimax values, so they suit search directly. This comes after the core demo, only if there's time.
     - **Not in the report or the presentation** *(the user, Nov 30)*. No slide, no results, and no discussion point, including the Q2 remark below. At most it gets a mention as future work, e.g. one sentence in the report's "Limitations and future work" (§9), which already lists search. The measurement below stays here as background for that sentence.
     - *Measured Nov 30 (exploratory, scratchpad script, CPU; the demo's N final, negamax-naive/seed1; 100 bank openings × both colours, 200 games each).* Negamax search with the net's max Q as the leaf value:

       | Search | vs positional | vs greedy | vs the plain net |
       |---|---|---|---|
       | none (the plain net) | 0.89 | 0.69 (E8's late level) | — |
       | 1 ply ahead | 1.000 | 0.975 | 0.925 |
       | 2 plies ahead | 0.995 | 0.990 | 0.960 |

       One ply of lookahead is one batched forward pass over the children, so it's cheap even in the browser. It beats the plain net 92.5% of the time, and it all but removes the late drop against greedy (Q2). So the network evaluates positions well, and its weakness is mostly a lack of lookahead. In Python the 2-ply search took 43 min for 600 games, but the time was tree building in Python, not the net. A TS version would batch the leaves.
   - *(Idea, the user, Nov 30; not planned)* **Learning from visitors' games.** The server stores visitors' games against the agents, and each agent is fine-tuned nightly (~10k games) with those games in its replay buffer. *(Dec 1: the recording half is built, so games are collected while visits peak (§5.6). The training half is still unplanned.)* Notes from the discussion:
     - **Why it could help:** it's targeted data, the positions people steer the agent into and self-play never visits, not just more data.
     - **Storage:** store move lists, not transitions; SQLite is enough. The nightly job replays each game through the engine, which also validates it.
     - **Training:** give visitor games a fixed share of each batch, or self-play's volume drowns them. It suits N, whose targets don't depend on who moved. It needs a continue-from-checkpoint training mode.
     - **Deploying:** only behind an eval gate, against the current agent, positional and the Lievaart engine. *(Dec 1: Lievaart was taken out of the gate. It stays a held-out test, measured once at the end, §5.6.)*
     - **Hosting:** an endpoint on the server, with CORS for the demo's domain, and a note on the About page that games are recorded.
     - **Compute:** ~2–3.5 h per agent per night on one CPU core (laptop numbers), so measure on the server first.
6. **About:** a three-sentence summary, the MDP, and links to the code and report.
   - *(Dec 2, the user)* **Two levels.** The About text is the user's own, written for everyone whatever they know about RL (rewritten Dec 1–2, replacing the earlier draft). An **"I'm a Nerd"** button, the portfolio's large primary button (`btn btn-primary btn-xl`, as on "More about me"), scrolls smoothly to a section of details for those who want them (`#nerd`, after About).
   - **The section's scaffold (built Dec 2):** headings for the game as an RL problem (the State/Actions/Reward list, moved from About), training, the two targets, who they trained against, measuring strength, why the board shows ranks (the calibration paragraph, moved from About), and learning from visitors' games. It also has six of the report's figures, with factual captions and alt text: 8×8 F2, F4 across runs, F4 within runs and F3; 4×4 F1; 6×6 F5. The prose is the user's to write. An HTML comment under each heading lists the facts and numbers to draw on, and none of it shows on the page.
   - **The figures are the report's own:** `make web-figures` runs `scripts/analyze.py --web web/public/figures`, which saves every figure a second time as SVG (21 of them, 1.3 MB, all deployed, so any can be added). It sends the PDFs and tables to a scratch folder, so `figures/` and `tables/` aren't touched. The e1-4x4 PDFs redraw visually identical but not byte-identical, since they predate `pdf.fonttype: 42`. The SVGs are deterministic (`svg.hashsalt`): two runs gave identical files.
   - **Section menu and "back to the game" (Dec 2, the user's request).** Both copy the portfolio's (Stylish Portfolio's) design: a ☰ button fixed top right that slides in a 250 px panel, and a fixed bottom-right ⌃ button. Both are 50 px, jet black and rounded. The icons are inline SVG rather than Font Awesome, so the demo loads no extra script.
     - **The menu:** Home, Play, About, I'm a Nerd and its topics, then ← johnnygoodlad.dev. The topics are built from the section's own `.topic` headings (`web/src/ui/nav.ts`), so the menu follows the user's wording.
     - **Better than the portfolio's:** choosing an item closes the menu, and so does Escape. A closed menu is out of the tab order, and it's a real `<button>` with `aria-expanded`.
     - *(Dec 3)* **A click or tap outside the open menu closes it,** on phones and desktop alike, and the ☰ button **steps aside while it's over the game.** See "Built Dec 3: UI fixes".
     - **The floating button goes to the game, not the very top** *(recommended and built)*. Above Play there's only the title, and the menu covers the top. The button appears only once the visitor has scrolled past the start of Play, so its up arrow always moves up.
     - **Headless Chrome, 13 checks passed:** closed at load; every topic listed; open, ✕, Escape, focus back; a topic scrolls into view and closes the menu; the button shows far down, lands on Play and hides there and at the top; no horizontal scroll at 360 px.
   - **Not there yet:** E9 (Lievaart) hasn't run. Its figure can join "Measuring strength" once it has, after the
     report has it. Lookahead stays out, as in the report and the talk (§5.1 item 5).

### 5.2 Architecture

```
train.py ──► runs/.../ckpt/*.pt
                │
export.py ──────┼──► web/public/models/<agent>/<snapshot>.onnx   (play; agent = a | n)
                ├──► web/public/data/manifest.json               (agents: ladders, stats, calibration)
                ├──► web/public/data/<agent>/curves.json         (learning curves)
                ├──► web/public/data/<agent>/heatmaps.json       (Q for teaching positions × all checkpoints)
                └──► web/tests/fixtures/*.json                   (parity tests; model-<agent>.json each)

web/ (Vite + TypeScript, no framework)
  src/engine.ts   port of engine.py
  src/agent.ts    onnxruntime-web session per snapshot, masked argmax
  src/ui/*        board (SVG or canvas), controls, chart
```

- **Export:** `torch.onnx.export(model, dummy[1,3,n,n], ..., input_names=["planes"], output_names=["q"], dynamic_axes={"planes": {0: "b"}, "q": {0: "b"}})`. Masking happens in TypeScript.
- **Runtime:** `onnxruntime-web` with `ort.env.wasm.wasmPaths` pointed at a pinned jsDelivr version. Load each snapshot lazily, only when selected.
- Heatmaps and curves are precomputed JSON, so the slider needs no inference.
- The agent plays greedy, breaking exact ties randomly, with a ~400 ms delay.
- *As built (Nov 28):*
  - **Export:** the torch.export-based exporter (`dynamo=True`, `dynamic_shapes` for the batch axis), since the TorchScript one is deprecated in torch 2.15. Weights are inline, so each snapshot is one file of ~650 KB on 8×8. `make demo RUN=...` writes everything; the manifest also carries the run, seed, budget and each snapshot's score vs random. *(Nov 30: now `make demo RUNS="..." DEFAULT=n`, one agent per run; see the picker below.)*
  - **Runtime:** `onnxruntime-web/wasm`, the CPU build, 54 KB of JS, loaded only when the first agent is needed. A Vite resolve condition (`onnxruntime-web-use-extern-wasm`) keeps its 15 MB `.wasm` out of `dist/`; it comes from jsDelivr at the installed version (~4 MB compressed). One thread: GitHub Pages can't send the headers threads need, and a forward pass takes about a millisecond. Each snapshot's session is cached, so switching back is instant.
  - **Code:** `src/game.ts` holds the play view's rules and status messages, with no DOM, so they're unit-tested. `src/ui/board.ts` draws an SVG board. `src/ui/play.ts` is the controller: a generation counter drops an agent reply that arrives after a new game started.
  - **Look** *(the user's request, Nov 28: most visitors come from the portfolio)*. It follows johnnygoodlad.dev: the portfolio repo's palette under the same `--jg-*` names, Source Sans Pro, a brown-gradient masthead, a white-smoke Play section, a brown-gradient About section, and a jet-black footer. Section labels are gold uppercase, primary buttons terracotta, cards white smoke with soft shadows. The CSS is written by hand rather than pulling in Bootstrap.
  - **The board** is wooden in the portfolio's browns: a stone-brown surface (about as dark as a classic green board, so both disc colours read), shaded discs, gold-light legal-move dots, and a terracotta last-move marker. A placed disc pops in and flipped discs turn, unless the visitor prefers reduced motion.
  - **Checked in headless Chrome** (1280 px and 360 px) against the production build: moves against Final, the overlay, White vs Untrained (the agent moves first), and a full game to "Play again", with no console errors. At 360 px the page has no horizontal scroll and the 8×8 board is 328 px (~38 px a square).
  - **Ranked overlay (Nov 29).** `rankMoves` in `src/agent.ts` turns Q into ranks (§5.1 item 2). Each rank is anchored to its best move, so a run of small steps can't chain into one rank. Rank 1 is a gold number in a gold ring, and 2 and 3 are white-smoke numbers with a dark outline, so they stay readable over a white disc's hover preview. Screen readers hear "Play e2, the agent's top choice". Tests cover the ranks, the tie edge, the anchoring, the cap at 3, and ties. Five planted bugs were all caught. In the browser, the four opening moves share rank 1, as the symmetry demands, and a midgame position showed 1, 2, 2, 2, 2, 3, 3, 3 plus one dot. The About text now explains the ranks and why there are no percentages.
  - **One ring (Dec 1).** The ring now marks only the move the agent would play, `greedy(Q, legal)` from `src/agent.ts`, which is the same function the agent plays with. It's picked once per position along with the ranks, so it doesn't jump between renders, and an exact tie in Q is broken at random just as in the agent's own play. Other rank-1 moves keep the gold 1 without the ring. Screen readers hear "the move the agent would play" for the ringed square and "nearly tied with the agent's top choice" for the other 1s; 2 and 3 are unchanged. In headless Chrome, both agents, as Black and as White, over 12 positions: exactly one ring each time, always on a 1, including 6 positions where 3–4 moves shared rank 1 (A's opening as Black: four 1s, one ring). The user has since reworded the overlay caption to match ("The circled move is what it would play in your place"); the About text still says "1 is the move it would play in your place", for the user's text pass.
  - **Legal-moves toggle (Dec 1, the user's request).** A "Legal moves" toggle, on by default, so players who know the game can find their own moves instead of following the dots (§5.1 item 1). `renderBoard` takes `showLegal` and `onIllegal`. With it off, on the visitor's turn every empty square is open the same way (`.open`, formerly `.legal`): the same hover preview, the same keyboard focus and the same "Play d3" label. So hovering, tabbing or a screen reader doesn't give the legal moves away. A tap or Enter on an illegal square leaves the board alone and puts "You can't play a1: it wouldn't flip any discs." in the status line until the next move. *(Dec 3: or until a tap anywhere else, or Escape, which puts the status back to the agent's last move, "Built Dec 3: UI fixes".)* On the agent's turn nothing is open, as before. The ranks overlay still numbers and rings its squares with the dots off, since it's a separate, explicit hint. The setting isn't remembered between visits (neither is the overlay's) and isn't in the game record (the collector's record format is fixed, and training doesn't need it). In headless Chrome, 14 checks passed. On by default, 4 open squares and 4 dots at the start. Off, 60 open and no dots. The hover preview shows on an illegal square. Illegal taps and Enter show the note and change nothing. A legal tap plays and clears the note. Off with the overlay on, there are 4 ranks, 1 ring and no dots. Nothing is open on the agent's turn. The setting survives a new game. No horizontal scroll at 360 px. The web unit tests pass.
  - **Tests don't pin page wording (Dec 1, the user's call).** The user rewrites the site's text freely, so tests check what the text has to get right, not its words. `web/tests/labels.test.ts`: each agent's caption contains its own target and sampling phrases from `TARGETS`/`SAMPLING` and not the others, and an unknown condition shows as is. `web/tests/game.test.ts`: the status line names the agent's square, "thinking", must-pass, the agent's pass and the three results each read differently from an ordinary turn (results compared with digits masked), and a single legal square reads like an ordinary turn. `tests/test_export.py` reads display names from `export.AGENT_LABELS`/`SNAPSHOT_LABELS`. Checked on a scratch copy: 5 rewordings of the caption and status lines pass, and 7 planted bugs fail (wrong target, wrong sampling, wrong square, no must-pass message, never "thinking", a loss or a win reading as a draw). The first version missed a loss reading as a draw, because "It's a draw, 1–15" differs from "It's a draw, 8–8" only in its numbers. Masking the digits fixed it.
  - **A/N picker (Nov 30, §5.1 item 4).**
    - **Export.** `make demo RUNS="runs/e6-8x8/env-pool/seed0 runs/e6-8x8/negamax-naive/seed1" DEFAULT=n` makes one agent per run. The id comes from the target: `a` for env, `n` for negamax, so there's at most one run per target, all on one board.
      - Each agent gets its own ladder under `models/<id>/`, its curves and heatmaps under `data/<id>/`, and its own model fixture. The agents appear in `--run` order, and `--default` is the one selected on load.
      - The script picks every run's snapshots before it touches a file, so a run without a milestone leaves the previous export intact. Then it empties `models/` and `data/` (keeping their `.gitkeep`) and removes old `model*.json` fixtures, so nothing stale is left.
      - The manifest stores each agent's value calibration: `evaluate.value_calibration` on its final net, from the same 200 openings as `scripts/q_calibration.py`. The About text fills its numbers from there, so they can't go stale when the runs change.
    - **Page.**
      - An "Agent" control sits above the ladder, now called "Training stage". It's hidden when only one agent is exported.
      - Its caption names the condition and seed (`src/labels.ts`), and the score pill says "Agent N (white)". Switching agents keeps the stage and starts a new game.
      - The About text is rewritten for two agents: what each target learns, E8's Q1 result (73% of the points, though both score ~90% vs positional; static text from §4.8), the ranks, and the two calibrations side by side. Text about an agent that wasn't exported is hidden. *(Superseded Dec 1–2: the user rewrote the About text for a general audience. The State/Actions/Reward list and the calibration paragraph moved to the "I'm a Nerd" section, §5.1 item 6. The caption no longer shows the seed.)*
    - **Checked.**
      - Tests: 322 Python and 29 web. They cover manifest validation, the export end to end with an A and an N run, stale-file removal, the refusals, labels, and parity for both agents' models.
      - In headless Chrome: all 8 models load and open a game. Switching N → A on Midway stays on Midway, the ranks work for both, all About numbers are filled, there's no horizontal scroll at 360 px, and there are no console errors.
      - Right after an agent's opening, A gives the three replies a shared rank 1, where N ranks them 1, 2, 2.
  - **How strong it feels (Nov 30, the user's games; anecdotes, one game each).**
    - The user beat the final N agent 24–0 (a wipeout) as White, on the first try.
    - As Black, the same agent beat hewgill.com/othello's engine on Hard 55–9. That's Roemer Lievaart's 1987 IOCCC engine, which searches, and which the user couldn't beat in a game or two before training. The final A agent had lost to it.
    - Not a bug: the exact `.onnx` the browser loads, played greedily in onnxruntime, scores 0.880 vs positional over 200 games (torch 0.890; the log's 0.868).
    - The reading: a net with no search, playing the same way every time, has uneven strength. It's good enough to beat a searching engine, but a human who steers it into positions it never met can wipe it out, and the same line will keep working. "88% vs positional" is a low bar (cf. §4.8 E8 results: the benchmark doesn't separate A from N).
    - Later the same day, on the live site, the user beat the same agent 21–0 as Black: a wipeout after 17 moves.
    - The decision: lookahead is a future improvement (§5.1); no change to the demo now. It stays out of the report and the presentation, apart from a possible future-work mention (the user, Nov 30).
  - **Not built yet:** "Watch it learn" (`ui/learn.ts`), teaching positions (`data/teaching_positions.json`; `heatmaps.json` is empty until they exist), the GitHub Actions workflow, and the deploy.

`manifest.json` as exported Nov 30 (abridged; `web/src/types.ts` has the full contract):
```json
{
  "board_size": 8,
  "default_agent": "n",
  "agents": [
    {"id": "a", "label": "Agent A", "target": "env", "sampling": "pool", "condition": "env-pool", "seed": 0,
     "run": "e6-8x8/env-pool/seed0", "games": 1000000,
     "snapshots": [{"id": "untrained", "label": "Untrained", "games": 0, "model": "models/a/untrained.onnx",
                    "score_vs_random": 0.64, "score_vs_positional": 0.15}, "..."],
     "curves": "data/a/curves.json", "heatmaps": "data/a/heatmaps.json",
     "calibration": {"black_estimate": 0.8442, "white_estimate": 0.8548, "black_score": 0.5075, "games": 200}},
    {"id": "n", "label": "Agent N", "...": "..."}
  ],
  "teaching_positions": []
}
```

### 5.3 Snapshot and teaching-position selection

- **Board size (decide Dec 4):** use 8×8 if E6 has finished and its better final agent scores ≥ 70% vs positional. Otherwise use 6×6. The web engine is size-generic and `manifest.json` carries `board_size`. If the play view takes its size from there (Dec 3), this is an export choice, not a code change.
- ~~Use one seed from the condition with the highest final score on the chosen board, and state in the About text which condition and that it's one seed.~~ **Revised Nov 29, for the A/N picker (§5.1 item 4):** from each target, show its strongest final net. That's the run with the highest mean score against the other seven finals in E8's across-run cross-play (`make crossplay EXPS=e6-8x8`; the start-position matrix). Choose after `make e8-tests` has run, so the choice can't touch the pre-registered test. Then apply the snapshot rule below to the two winners. The About text says each agent is the strongest of its target's four runs, and points to the report for the A-vs-N comparison, since one run of each can't show it.
  - **Picked Nov 30** (§4.8 E8 results): **env-pool/seed0** for A and **negamax-naive/seed1** for N. Both pass the snapshot rule below. A: 0 / 40k / 140k / 1M games, at 0.15 / 0.51 / 0.83 / 0.91 vs positional. N: 0 / 20k / 100k / 1M, at 0.22 / 0.56 / 0.84 / 0.87.
  - *Why not seed 0:* a fixed seed is a typical run, and the best of four isn't. But no claim in the report rests on the demo's runs, and visitors should meet the strongest opponent. Both targets get the same best-of-four selection, so the pair stays fair. The within-run round robin can't make this choice, since it only compares one run's checkpoints.
- **Untrained** = game 0. **Early** = first trained checkpoint with ≥ 50% vs positional. **Midway** = first checkpoint after Early with ≥ 80% vs positional. **Final** = last checkpoint. *(Bars raised Nov 29, decided before any N curve at 8×8 was looked at. The rule was Early ≥ 60% vs random, Midway ≥ 50% vs positional.)*
  - *Nov 28, from implementing it (`export.select_snapshots`):* Early must be a trained checkpoint, because an untrained net can clear a bar by chance (E6's seed-0 nets score 0.64 vs random). Midway must come after Early, because on 6×6 the first trained checkpoint can clear both bars.
  - **Why the bars were raised (Nov 29).** Under the old rule the ladder was compressed: on E6's A-naive seed 0, Early and Midway were 20k and 40k, then Final at 1M. The score vs random can't spread it, since the first trained checkpoint already scores 0.98. The score vs positional keeps climbing (0.45 at 20k, 0.57 at 40k, 0.70 at 120k, 0.85 at 160k) until it flattens at ~0.88–0.93 from 200k. The new rule gives 40k and 160k on that run. The within-run round robin (§4.7) confirms the top step is real: Final scores 0.88 against the 160k net and 0.96 against the 20k net. `make demo` re-exported it: only `early.onnx`, `mid.onnx` and `manifest.json` changed, and all four snapshots load and play in the browser.
- **The overlay's numbers depend on the target** *(exploratory, Nov 28; 20 greedy games per net after 4 random plies, finished runs only)*. Take the mean of (Q + 1)/2 of the chosen move over plies 4–19:
  - **E6 A-naive seed 0 (8×8):** 0.85 for Black and 0.83 for White. Both sides think they're winning; Black actually scores 0.53.
  - **E2 A-pool seed 0 (6×6):** 0.80 and 0.65, against Black's actual 0.57.
  - **E2 N-pool seed 0 (6×6):** 0.49 and 0.53, which sum to about 1, against Black's actual 0.45.
  - **All eight 8×8 finals (Nov 30, after E8's tests; same method with 200 games per net, the same 200 random openings for every net; `make calibration EXPS=e6-8x8` → `tables/e6-8x8/q_calibration.txt`, which reproduces these numbers exactly):**

    | Run | Black's estimate | White's estimate | Sum | Black's actual score |
    |---|---|---|---|---|
    | A-naive s0 / s1 | 0.84 / 0.84 | 0.84 / 0.85 | 1.68 / 1.69 | 0.33 / 0.47 |
    | A-pool s0 / s1 | 0.84 / 0.87 | 0.86 / 0.87 | 1.70 / 1.74 | 0.51 / 0.49 |
    | N-naive s0 / s1 | 0.53 / 0.49 | 0.54 / 0.50 | 1.07 / 0.99 | 0.58 / 0.47 |
    | N-pool s0 / s1 | 0.46 / 0.50 | 0.46 / 0.49 | 0.93 / 0.99 | 0.46 / 0.38 |

    Black's actual score has an SE of ~0.035. **Every A net rates its own chances at 84–87% from both seats, so its two estimates sum to 1.68–1.74. Every N net's sum to 0.93–1.07.** The two targets separate completely, four runs against four. That's exploratory (it wasn't pre-registered), but it's the 6×6 finding again, on the full board and every run. N's estimates are coherent, but not always right about who is ahead: N-pool s1 gives Black 0.50, yet Black scores 0.38 ± 0.03. Over the whole game the A nets still average 0.72–0.74, and the N nets 0.47–0.53. E6's A-naive s0 gives 0.84 / 0.84 here, against 0.85 / 0.83 from 20 games on Nov 28. Its Black score of 0.53 then was noise; 0.33 here is the better estimate.
  - **For the report:** a sentence in the discussion, next to Q1. The A target's Q is the value of a best response to its recent selves, which is optimistic from both seats (D1). N's Q is a minimax value, so the two seats' estimates add up.
  - **Why:** consistent with D1. A's Q is a best response's value, with the opponent's reply (ε = 0.1 exploration in training) inside the environment, so it is optimistic. N's is the minimax value.
  - **For the demo:** an A agent's overlay tells visitors they have ~80% while it beats them. That argues for an N agent (E8) whatever the score rule picks, or a caveat beside the toggle. Decide Dec 4, with E8's results. The same comparison may be worth a sentence in the report's discussion.
  - **Decided Nov 29: ranks, no percentages, for both targets.** Even a calibrated N net's (Q+1)/2 means "your chance if you played like the agent from here on", not the visitor's chance. Othello has no luck, so a position is simply a win, draw or loss with perfect play, and any percentage depends on who plays the rest of the game. The alternatives were weighed and dropped. Offline calibration (fit estimate → observed score over self-play games) gives a real frequency, but of agent-vs-agent games. Live rollouts carry the same assumption and are slow on 8×8. Exact endgame solving is true but isn't a percentage. "Confidence" still reads as a probability. The over-optimism stays visible in the About text instead: "Both sides can't be that likely to win" is a fact (expected scores sum to 1), not a sample estimate. **When the demo's runs change, rewrite that sentence's 85%/83%** for the new runs, or drop it for an N agent if its estimates add up. *(Nov 30: the current page's sentence now says "about 84% whichever side it plays", from the 200-game measurement of the run it still shows. For the picker: the A pick, env-pool/seed0, rates itself 84% as Black and 85% as White (0.8548; "86%" here earlier came from rounding 0.855). The N pick, negamax-naive/seed1, gives 49% and 50%, against Black's actual 47%, so its estimates add up. The About text can contrast the two.)* **Resolved Nov 30:** the About text now contrasts the two, and fills the numbers from the manifest's per-agent calibration, so they follow whatever runs are exported.
- **The tie threshold for ranks** *(exploratory, Nov 29; `scripts/rank_ties.py`, temporary, rerun on the picks and deleted Nov 30; recover it from commit e7e5b6a if needed)*. For each run's last four checkpoints, play 300 games in which each move is random with probability 0.25 and the final net picks the rest. In every position with two or more moves, take the final net's top two and check how often the three earlier checkpoints order them the same way:

  | gap between the top two (Q) | E6 A-naive s0 (8×8) | E2 A-pool s0 (6×6) | E2 N-pool s0 (6×6) |
  |---|---|---|---|
  | < 0.005 | 0.58 | 0.68 | 0.70 |
  | 0.005–0.01 | 0.67 | 0.72 | 0.68 |
  | 0.01–0.02 | 0.78 | 0.56 | 0.65 |
  | 0.02–0.04 | 0.82 | 0.77 | 0.64 |
  | 0.04–0.08 | 0.86 | 0.88 | 0.85 |
  | 0.08–0.16 | 0.90 | 0.93 | 0.93 |
  | ≥ 0.16 | 0.97 | 0.98 | 0.98 |

  There's no sharp edge. Below 0.02, nearby checkpoints disagree 22–44% of the time on every run, so 0.02 (one point on the old 0–100% scale) is where `RANK_TIE` sits. On 8×8 the median gap is only 0.014 (quartiles 0.005–0.036), so the top rank is often shared. That's the honest picture: the net often barely separates its best moves. Rerun it on the two chosen runs before export: `python scripts/rank_ties.py <run> <run>`.
  - **Rerun on the picks (Nov 30), the threshold holds.** env-pool/seed0 (A) agrees 0.54 / 0.64 / 0.74 in the three bins below 0.02, then 0.81 at 0.02–0.04. negamax-naive/seed1 (N) agrees 0.66 / 0.68 / 0.66, then 0.81. N's edge is the sharpest of any run. N also separates its moves more: its median gap is 0.033 (quartiles 0.011–0.083), against A's 0.016 (0.005–0.046). So the N agent will share rank 1 less often.
- Teaching positions should have ≤ 12 empties so the endgame solver can confirm the correct move. Search cost depends mostly on the number of empties, so this should also work on 8×8. Check it on Dec 4 if 8×8 is chosen.

### 5.4 Correctness

- **Engine parity:** Python writes 500 random games (legal masks + resulting boards at every ply). The TS engine must match exactly.
- **Model parity:** Python writes 100 positions with their Q-vectors. ORT-web output must match within 1e-4.
- Run both with `vitest` in GitHub Actions before every deploy.
- *Implemented Nov 28* (`export.py`, `web/src/engine.ts`, `web/tests/*.parity.test.ts`):
  - **Engine fixture:** 100 random games on each of 4×4, 6×6 and 8×8 (~2.8 MB, mostly 8×8; 500 on one size was 5.6 MB). The web engine is size-generic, so it's checked on all three. Every ply's legal moves, next board, colour, reward and done must match. The parity test also checks that each finished game ends with no legal action.
  - **Model fixture:** 100 positions from random games, with engine.to_planes' planes and PyTorch's Q. The test runs the exported `final.onnx` in onnxruntime-web itself, the browser's runtime, on its WebAssembly backend under Node. The input planes must match exactly and Q within 1e-4.
  - **Planted bugs:** all 7 real engine bugs were caught by the parity tests alone (wraparound, a missing direction, a pass at game over, the reward sign, swapped planes, a dropped flip, the colour not flipping). Two more mutants turned out to behave identically.
  - **Unit tests** (`web/tests/engine.test.ts`, `game.test.ts`) cover errors, parsing, a forced pass, a draw's reward (never −0), and every status message of the play view. The positions with passes come from engine.py's random games.
  - **The fixtures are committed,** since CI can't run the export: it needs the checkpoints, which stay out of git.

### 5.5 Hosting

- Deploy `web/dist` from the `othello-rl` repo with the official GitHub Pages Action, on the subdomain **`othello.johnnygoodlad.dev`**. The portfolio (`johnnygoodlad.dev` repo) is a project site with its own custom domain rather than the `<username>.github.io` user site, so other repos are *not* served under `johnnygoodlad.dev/<repo>/` automatically. A subdomain keeps the demo independent of the portfolio repo. Vite `base` is `/`.
- Setup order (custom domain in GitHub *before* DNS, which prevents subdomain takeover): repo Settings → Pages → Custom domain `othello.johnnygoodlad.dev` → Namecheap Advanced DNS: `CNAME` host `othello` → `thejrock.github.io.` → wait for the certificate → tick Enforce HTTPS. No `CNAME` file is needed with Actions deploys.
- The server's wildcard DNS (`*.johnnygoodlad.dev` points at the server) doesn't conflict: a specific `othello` CNAME record takes precedence over a wildcard. Never add an `othello.johnnygoodlad.dev` block to the server's Caddyfile.
- `.dev` is HSTS-preloaded, so browsers will only load the subdomain over HTTPS. Until GitHub issues its certificate, it shows a certificate error, so don't link it from the portfolio until HTTPS works.
- *Fallback:* copy `web/dist` into a folder of your portfolio repo.
- **Status (checked Nov 30).** The setup above is all done:
  - Pages builds from GitHub Actions.
  - The custom domain is verified, the `othello` CNAME resolves to `thejrock.github.io`, and the certificate was issued (expires Feb 16, 2027) with HTTPS enforced.
  - The site still serves the empty scaffold from the only deploy, a manual `deploy-demo` run on Nov 19.
  - The current production build passes the headless browser check: the default agent, all 8 models with the ONNX runtime from jsDelivr, the ranks for both agents, the About numbers, and no overflow at 360 px.
  - **Auto-deploy is on** (Nov 30, the user's call). `deploy-demo` now runs on every push to `main` that touches `web/` or the workflow itself, after the web tests pass, and it can still be run by hand. `cancel-in-progress` is now `false`, so a newer push waits for a running deploy instead of cutting it off. The meta description now describes both agents.
  - What's left:
    1. push, which deploys the current demo, since the push touches `web/`;
    2. uncomment the "Live demo" button on the portfolio's Othello RL card.
- Link it from the portfolio home page. Test on desktop Chrome/Safari and on a phone (tap-to-move, fits at 360 px).
- Record a 60–90 s screen capture as a presentation backup.

### 5.6 Recording visitors' games *(added Dec 1)*

**Why now.** The user wants a later project: fine-tune agents on the positions visitors steer them into (the §5.1 idea). That part isn't planned, but the data can only be collected while people visit. Most visits are expected in the next few weeks, while the user shows the demo to friends. So the recording goes live now, and turning games into transitions and training on them waits.

**What doesn't change.** The agents on the page are the class project's results and stay exactly as exported. The recording never touches them. A future fine-tuned agent would be a new export, kept apart from these. This is extra work: it isn't in the report or the talk.

**What's recorded,** one record per game (fields documented in `collector/games.py`, built by `web/src/record.ts`):
- every move, both sides (a pass is n²);
- which agent, run, training stage and ONNX file played;
- the visitor's colour, and which of their moves were made with the ranks showing (those may be the agent's own suggestions, so training may want to drop or down-weight them);
- `finished` or `abandoned`, and the disc counts;
- the site's git commit, and two random ids: one per game, one per page load.

There are no cookies, no ids that outlive the page, and no IP addresses: the collector's rate limiter sees addresses in memory only, and uvicorn's access log is off. The About page says games are saved and what's in them. "Save my games to help train future versions" (on by default) turns it off, and the choice is remembered in that browser.

**When a game is sent.**
- When it ends.
- When it's abandoned: a new game, a change of agent, stage or colour, or the page closing (`pagehide`).
- When the tab is hidden mid-game (`visibilitychange`), because a phone may never fire `pagehide` for a tab it later discards.

A game goes only if the visitor moved, and again only if it has moves the last send didn't. It keeps its id, and the collector keeps the copy with the most moves, from the same page session. Sending is fire-and-forget (`sendBeacon`, as `text/plain` so there's no CORS preflight). If the collector is down, the game is lost and the page is unaffected.

**The collector** (`collector/`): Starlette on uvicorn, about 100 lines, run as its own compose stack on the server's platform (the server repo's README, "Adding a project").
- `POST /games` replays every record through `engine.py`, the same rules training uses: the image copies just that file, so there's no torch. A record with unknown keys, an illegal move, or a score or end that doesn't match the replay is rejected (400). So only legal games against these agents get in.
- It also checks the origin (403), the size (16 KB; 413) and a per-address rate (300 an hour, 3,000 overall; 429). It stores into `games(id uuid, received_at, record jsonb)` in its own database, `othello`, on the platform Postgres. That database is backed up nightly to R2 with the rest. `GET /health` checks the database.
- Served at `https://othello-api.johnnygoodlad.dev` via the wildcard DNS. It's a different name from the demo's `othello` CNAME, which still points at Pages (§5.5).
- *Verified Dec 1, locally:* the image built on arm64 (the server's architecture) with the pinned wheels, against a throwaway Postgres 18. Every response code behaved as above, and the upsert kept the longest copy and ignored other sessions. In headless Chrome on a production build:
  - an abandoned game arrived with its hint flag;
  - a whole game arrived as `finished`;
  - a game hidden mid-way arrived, then was updated when the page closed;
  - with saving off, nothing was sent, and the choice survived a reload;
  - a build without the URL hid the recording UI and sent nothing.
- Tests: `tests/test_collector.py` and `web/tests/record.test.ts` share `web/tests/fixtures/record.json`, so the demo's record and the collector's check can't drift apart.

**Switching it on** (the user's steps; nothing is deployed yet):
1. On the server: `/srv/server/scripts/new-db.sh othello`. Then `cd /srv/othello-rl && git pull`, copy `collector/.env.example` to `collector/.env` with the printed `DATABASE_URL` (`chmod 600`), and run `cd collector && docker compose up -d --build`.
2. In the server repo's `platform/caddy/Caddyfile` (edit on the Mac, push, then `git pull` and reload Caddy on the server):
   ```
   # Othello RL visitor-game collector: TheJrock/othello-rl collector/, deployed in /srv/othello-rl/collector
   othello-api.johnnygoodlad.dev {
   	reverse_proxy othello-web:8000
   }
   ```
3. Check `curl https://othello-api.johnnygoodlad.dev/health` prints `ok`.
4. Set the repo variable `gh variable set GAMES_URL --body https://othello-api.johnnygoodlad.dev/games`, then push, or rerun `deploy-demo`. The build reads it, so until it's set the site records nothing and shows no notice. Unsetting it and redeploying turns recording off.
5. Play one game on the live site and look for it: `docker logs othello-web` on the server, or `make visitor-games SERVER=oracle`, which copies every game to `data/cache/visitor_games.jsonl`, out of git.

**Later, not now:** turn games into transitions (replay each one with `engine.py`), a continue-from-checkpoint training mode, and the eval gate (§5.1's idea note). The plan for all three is below.

#### Fine-tuning on visitor games *(planned Dec 1; nothing built)*

**Decided (the user, Dec 1):**
- **Fine-tune copies.** The exported agents (A: `e6-8x8/env-pool/seed0`, N: `e6-8x8/negamax-naive/seed1`) and their checkpoints are the results of pure self-play and never change. Fine-tuned copies start from the final `.pt` checkpoints. The site gets a toggle between the initial version and the latest fine-tuned one.
- **No filtering.** Every stored game and every move in it is used: abandoned games, games against any training stage, and moves made with the ranks showing. A hinted move is close to the snapshot playing itself, so it counts as self-play data.
- **No reweighting and no de-duplication.** Visitor transitions are sampled uniformly, so how often a position occurs is its weight. Repeated openings count as often as they're played.
- **Both agents learn from the same visitor games.** Each builds its own transitions from them, as `selfplay.cut_transitions` does: N goes from a position to the next one, and A from a position to its next decision after the reply. Each run samples on its own. Exact pairing of draws would add nothing, since each visitor transition is drawn ~20 times a night either way (below). A loses one transition per game abandoned right after the agent's move, because there's no reply to complete it.
- **A learns the visitors as part of its environment, on purpose.** A is off-policy only in its own moves; the reply is part of its dynamics. So A learns how positions turn out against the mix of opponents in its data, self-play copies plus visitors. That's the goal: an A that expects a variety of players. *Expect a trade-off:* visitors blunder, so A's estimates (already optimistic, §5.3) may rise further, and A may come to prefer lines that only work against weak replies. It could get better against people and worse against its snapshot. N doesn't have this: its target assumes best play from the next position whoever moved, so visitor games only add positions.
- **`legal_hidden` and `undos` (Dec 3), kept for analysis, not for filtering.** `legal_hidden` lists the visitor's discs placed with "Show legal moves" off, as indices into `moves`, like `hints`. `undos` counts take-backs. The moves are the line the visitor kept, so taken-back moves aren't stored. Records from before Dec 3 have neither field, which means "not recorded", not "none". Training reads neither: the kept line is a legal game, and off-policy targets don't depend on how the visitor chose.
- **The `hints` flag is kept for analysis, not for filtering.** It marks a visitor's move made while the ranks were showing for that position. Showing the ranks and then hiding them before moving isn't flagged, and nor is a click before the ranks appear. So it means "visible at the move", not "seen".
- **A control per target.** A copy fine-tuned on self-play only, over the same nights and hours. More self-play alone may beat the snapshot: the 8×8 A runs were still gaining head to head until ~800k of 1M games (§4.8 E3). So the visitor effect is the visitor copy's result minus the control's. *(Dec 3, the user's decision: the control rolls back with its visitor copy, to its own counterpart of the visitor copy's restart point, so the pair stays matched. See the rollback rule.)*

**The nightly run, as the user plans it:**
1. One command on the laptop at night (under `caffeinate -i`, in `tmux`) trains for 5–6 h, with as many games as fit.
2. It then runs the evals, saves the checkpoint, and promotes it to the site's "latest" if it passes the gate.
3. The next night continues from the latest checkpoint.

Each copy keeps a separate visitor buffer beside its own replay buffer. A batch draws each transition from the visitor buffer with probability p, and from its own buffer otherwise. The four copies run together on the GPU: A-visitor, A-control, N-visitor and N-control. Only the visitor copies are published.

**Also decided (Dec 1: the user agreed to each recommendation below):**
- **Compute per night.** Four 8×8 runs sharing the GPU ran at ~23k games an hour each (E8: 4 × 1M in 43.6 h). So ~5 h of training is ~115k games per copy, ~12% of the original budget, every night. Save ~30 min for evals. Measure the first night.
- **The visitor buffer: keep every game, and rebuild it each night from the database.**
  - The games are stored permanently, and each night starts with `make visitor-games`, so a buffer file never needs to persist.
  - An 8×8 game gives ~60 transitions (both sides, D2). A few hundred to a few thousand games is under ~200k transitions, ~100 MB as uint8.
  - A capacity of 1M transitions (~16k games, ~470 MB) won't fill during this project. If it ever does, evict the oldest games.
  - Hold out ~10% of games, chosen by a hash of the game id so the split is the same every night, for evaluation only.
- **p: the no-reweighting rule sets it.** p = V / (V + O), where V is the visitor buffer's size and O the own buffer's (6M), makes every transition in either buffer equally likely. That is exactly uniform sampling over both buffers.
  - With 500 games (V ≈ 30k), p ≈ 0.5%. A night samples ~110M transitions (~430k steps of 256), so each visitor transition is drawn ~18 times a night, about what a self-play transition gets in its whole life (~16).
  - Visitor transitions never leave the buffer, so the draws add up over nights (~360 over 20 nights). Expect a small effect.
  - A larger fixed p is a deliberate choice to overweight visitors. At p = 0.05 each visitor transition is drawn ~180 times a night, and a net memorizes at that rate. If p goes up, watch the loss on the held-out visitor games.
- **What "continue" needs: save the full training state each night.** A checkpoint holds the weights and run metadata only: no Adam state, no replay buffer, no rng state (`nets.save_checkpoint`).
  - **Saved each night:** weights, Adam, the 6M own buffer (~2.8 GB), the rng state and the game count. That's ~11 GB for four copies, keeping only the latest night's; the laptop has 684 GB free (Dec 1).
  - **Kept for good:** each night's weights checkpoint, ~0.6 MB each, so every night stays playable and comparable.
  - **Night 1** has no saved state. It starts from the snapshot's weights with a fresh Adam and a warm-up of self-play without gradient steps, until the own buffer holds ~1M transitions. Training on a near-empty buffer would overfit its first few games.
  - *The alternative, warming up every night, was set aside.* The own buffer turns over about once a night anyway (~6.9M new transitions against 6M capacity), so it would work, but it costs time each night and isn't an exact continuation.
  - ε stays at `eps_end` (0.1), and lr at 3e-4. The A copy keeps pool sampling (it's env-pool), with its new nightly checkpoints joining the pool.
- **Train on, publish on a pass.** Continue from the latest checkpoint whether or not it passed, as AlphaZero did with no gate. Promote to the site only on a pass, the way AlphaGo Zero gated the net that generated its data. A single noisy eval then can't stall training. Roll back only if the copy falls clearly behind its snapshot for several nights.
- **The gate, for the visitor copy against the currently published version** (the initial snapshot on night 1):
  - ~~≥ 0.55 head to head over 400 bank games, both colours (SE ≈ 0.025, so 2 SE);~~
  - ~~*(added Dec 5, the user's decision, before any copy had passed)* **and ≥ 0.55 again in a second check** on the same night, played only if the first passes: the same match on 200 different openings (§5.6, "Built Dec 5: the gate's second check");~~
  - ***(Changed Dec 12, the user's decision, after night 11 passed the two checks and was no stronger than the original; §5.6, "Built Dec 12: the three-set gate")*** **≥ 0.55 over three opening sets, against the published version and against the original:**
    - **The sets:** the gate's 200 openings, and two sets of 200 that no game from them reaches (`finetune.gate_sets`).
    - **Each match:** 400 games a set, both colours, and the score over all 1,200 games, which is the mean of the three (SE ≈ 0.014).
    - **Two means must both reach 0.55:** against the published version, and against the original. They're the same match until something is published.
    - **Nights gated before Dec 12 keep their two-check results,** but `make publish` no longer takes them;
  - no drop beyond noise against positional (the numbers are in the next list);
  - the two start-position games logged, but not gated on (one deterministic game per colour).
  - Also log, every night, for all four copies: the score against the initial snapshot, and the held-out visitor metrics (next list).
- **The Lievaart engine stays a held-out test** *(the user, Dec 1)*.
  - **Never trained on:** no Lievaart game goes into any buffer.
  - **Never used for a decision:** not the gate, not the rollback, and not tuning p. Selecting on a benchmark biases it even with no gradient: publishing only versions that beat Lievaart would inflate the published version's Lievaart score with lucky noise, as picking models on a test set turns it into a validation set.
  - **Measured after every night, never acted on** *(revised Dec 1 by the user; it was "once, at the end")*. Each copy plays level 3 (hewgill's Hard) over 200 bank games plus the 2 start-position games: exactly E9's main-result setting, so each night's numbers compare directly with the snapshots' E9 scores. That's ~3 min a copy on the CPU.
  - **What keeps it honest:** no rule reads it, and the user doesn't tune anything on it either. The number to report is the last night's, or a night fixed in advance, never the best night's: the best of many nights is selection again.
  - Positional stays in the gate. It was never held out: it's been the eval metric throughout training.
- **Version every published model; never overwrite one.** Records name the ONNX file that played (`model`), so a file like `models/n/latest.onnx` whose contents change would make stored games ambiguous. Publish `models/n/ft-<date>.onnx`, with the manifest pointing "latest" at it.
  - Publishing is a commit and push, which auto-deploys. Keep it a morning step at first, unless the user decides to let the laptop push at night.
- **Seeds.** The original training's random stream can't be picked up where it ended, because checkpoints don't save the rng state. Re-running a 1M-game run from its seed (~18–22 h alone) would reproduce it, but continuation doesn't need it: fine-tuning is a new experiment.
  - Give each night a new seed (e.g. the night's number), recorded in the run's metadata.
  - Give a visitor copy and its control the same seed each night. That pairs night 1's randomness; after that their weights differ anyway.
- **One pair per target is a single sample.** Seed-to-seed spread in E2 was ~0.5–1 point, about the size of the effects expected here. So one visitor/control pair can show a large effect, like how often the agent still picks the losing moves in held-out wipeout games, but not a 1-point head-to-head difference. Treat it as exploratory. Two seeds per arm (8 runs) would halve each copy's games per night.

**Decided Dec 1 (the user accepted these proposed defaults):**
1. **The gate's "no drop beyond noise", in numbers.** Against positional, the copy's score over 400 bank games is at most 2 SE of the difference below the published version's, on the same openings. At ~0.9 with 400 games each, that's ≈ 0.04. *(Lievaart was in the proposal and was taken out: it's a held-out test, above.)*
2. **The rollback rule.** If the visitor copy scores below 0.45 against ~~its initial snapshot~~ **the published version** (~~400 bank games~~ **the mean over the gate's three sets, 1,200 games**) three nights running, restart it from its last published checkpoint. *(Changed Dec 12, the user's decision: the mean, as the gate uses. A night from before keeps its gate-set score. See "Built Dec 12, later" in §5.6.)* Keep the failed nights' checkpoints for analysis. *(Changed Dec 3, the user's decision, before anything was published: the score is the gate's head to head, against what's live that night, not the initial snapshot. Until a first publish the two are the same match. Against the initial, a copy that lost a published version's gains but still beat the original would never roll back.)* *(Added Dec 3, the user's decision: **the control rolls back with it.** If the visitor copy goes back to the original, so does the control. If it goes back to a published version, the control goes back to its own checkpoint from the same night, which `make publish` saves in `published.json` with that version. Both restart level, with a fresh Adam and an empty buffer, and differ only in visitor data from there. Without this, after a rollback the pair would differ in weights, training length, optimizer and buffer too, and visitor copy minus control would stop meaning anything.)*
3. **The held-out visitor metrics,** logged every night for all four copies:
   - each copy's TD loss on the held-out transitions, under its own target;
   - the repeat rate: in held-out games the agent lost, the share of the agent's moves the copy would still choose. Falling means it learned to avoid those lines;
   - once a fine-tuned version is live, its results against visitors, read from the records (`model` names the version).
4. **When to build it: after the report is submitted (Dec 17),** so it doesn't compete with the report and deck days (Dec 7–15).
   - Nothing is lost by waiting: every game is already stored and will all be used.
   - The GPU is free before then, but the time to build isn't.
   - By Dec 17 there will be two weeks of games from the busiest stretch.
   - *Dec 1: the user moved it up, and it was built the same day (below).*
5. **The nightly Lievaart measure** *(revised Dec 1, as built)* doesn't wait for E9's harness. It plays `LievaartPlayer(3)` through `evaluate.play_match` in exactly E9's main-result setting: the 100 openings of `data/openings_8x8.json` from both sides (200 games), plus the two start-position games. E9's harness should use the same calls, so the numbers compare.

**Decided Dec 1 (the user):**
- **The site offers two versions of each agent:** the initial one (today's, never changed) and the latest fine-tuned one. No older fine-tuned versions.
  - Only the visitor copies are ever published.
  - A superseded `ft-<date>.onnx` can leave `web/public/`, since git history keeps it. A name is never reused, so the records stay unambiguous.
- **One command to remember, run from `othello-rl` on the laptop:** `make nightly`.
  - **It detaches itself:** it starts its own `tmux` session (`nightly`) under `caffeinate -i` and returns. So closing the terminal, or pressing Ctrl-C in it, can't stop the night.
  - **Its schedule:** 5 h of training (`HOURS=` to change it), then the evals, ~30 min.
  - **The morning:** `make morning` prints last night's report. `make publish` puts a version that passed the gate on the site's Learning toggle (checking the exported model against torch); the user then commits and pushes, and the Pages deploy runs the web tests.
- **No set end date.** The nightly runs go on as long as the user wants.
  - **Moving to the server later** (weekly or monthly windows, fully automated) is a possible next step, maybe never.
  - **The server is a tight fit:** 2 ARM cores, no GPU, ~11 GB RAM, and it hosts the web platform. A 6×6 gradient step there is ~39× slower than the laptop GPU (§4.8), and 8×8 is likely no better. So a whole week there is at most ~230k games for one copy, using both cores and starving the sites. That's about two laptop nights for one copy, or half a night each for four.
  - **Memory rules out the current setup:** four 2.8 GB buffers don't fit beside Postgres and the sites. On the server it would be the visitor copies only, or smaller buffers.
  - **Worth checking first:** Oracle's Always Free tier allows up to 4 OCPUs and 24 GB on Ampere A1, so resizing the instance could double both.
  - **Keep the command movable:** `make nightly` takes the hours and the device as settings, so the same command could run there.

**Fallbacks (proposed and accepted Dec 1):**
1. **Pre-flight checks, before anything starts.** The command refuses to start, with a clear message, if:
   - the laptop isn't on AC power (`pmset -g batt`);
   - there's less than 20 GB of free disk;
   - a night is already running (a lock file).
   If the server can't be reached for `make visitor-games`, the night uses the last pulled copy and says so in the report. Games only accumulate, so the next pull catches up.
2. **Atomic nights.** Each night writes its state to a new folder and marks it complete only at the very end.
   - A night cut short by sleep, a crash or a power cut leaves the previous night's state untouched, and the next `make nightly` starts from the last complete night.
   - At most one night is lost, and the saved state is never half-written. The interrupted night's checkpoints are kept, flagged, and never used.
3. **Each copy fails alone.** If one copy's loss goes non-finite or its process dies, that copy stops and keeps its last complete state. The others carry on, and the morning report flags it. A visitor copy and its control are compared only up to the last night both completed.
4. **Watching collection.** The morning report shows how many visitor games arrived since the last pull, and the collector's health check. So a dead collector shows up the next morning, not weeks later.
5. **Safe publishing.**
   - `make publish` writes a new versioned file and checks it against torch before the manifest points at it. *(As built, Dec 2: it compares onnxruntime with torch on every position of 4 random games itself, rather than running the web tests. The web tests run in the Pages deploy anyway.)*
   - The initial version is always on the site.
   - Reverting means pointing the manifest back at the previous file.
6. **Code changes between nights.** Each night records the commit and whether the tree was dirty, as every run does. The report warns when the code changed since the previous night; a change hits both arms alike, but it should be visible.

**Built Dec 1** *(not yet run for real: night 1 is the user's to start)*.
- **The code:**
  - `src/othello_rl/visitor.py`: stored games → transitions, and the fixed holdout split.
  - `src/othello_rl/finetune.py`: one copy's night.
  - `scripts/nightly.py`: the orchestrator, the morning report, and the pull.
  - The Makefile targets.
  - Training itself is untouched. `train.py`, `selfplay.py`, `replay.py`, `pool.py` and `targets.py` are imported, not changed, so the original runs' code is exactly as it was.
- **The commands,** from `othello-rl` on the laptop:
  - **`make nightly`** starts the night in a detached `tmux` session called `nightly`, under `caffeinate -i`, and returns. `HOURS=5` by default; `NIGHT_SERVER=oracle`.
  - **`make morning`** prints the latest report.
  - **`make visitor-games SERVER=oracle`** pulls the games now runs through the same code.
- **The layout** (`runs/ft-8x8/`, which is outside git like all of `runs/`):

  ```
  <copy>/copy.json             agent, arm, source run (fixed on night 1)
  <copy>/nights/0001/          ckpt.pt, log.jsonl, eval.json, meta.json, config.yaml
  <copy>/nights/<latest>/state full training state (only the latest night keeps one)
  <copy>/nights/<k>.failed-<t> a night cut short
  logs/<date>-<copy>.log       each copy's stdout
  reports/<date>.md            the morning report; reports/latest.txt names the newest
  published.json               written on publish: each agent's published checkpoint (absent = initial)
  nightly.lock
  ```

- **How the decisions map to the code:**
  - **Copies:** a-visitor, a-control, n-visitor and n-control, from the manifest's runs: env-pool/seed0 and negamax-naive/seed1.
  - **Each night's config** is the source run's, with seed = the night's number, ε fixed at `eps_end`, and 1 torch thread per copy.
  - **Night 1, or a rollback,** loads the snapshot's weights (a rollback: the published version's), starts a fresh Adam, and warms up: rounds without gradient steps until the own buffer holds 1M transitions (the warm-up's own transitions never trigger steps).
  - **Later nights** load `state/`.
  - **August's pool** is the source run's 51 checkpoints, plus each complete night's.
  - **The visitor share:** each batch row comes from the visitor buffer with probability p = V/(V+O), recomputed at every step. Controls get p = 0.
  - **A non-finite loss** stops that copy, and its night stays incomplete.
- **The evals, after training:** 400 games each (the gate's 200 openings are the seeded 6-ply bank extended, so its first 100 are exactly `data/openings_8x8.json`):
  - against the initial snapshot;
  - against positional;
  - for visitor copies, against the published version and the published version against positional, which feeds the gate (≥ 0.55; positional floor at 2 SE of the difference);
  - ~~*(added Dec 5)* for a visitor copy that passes that, **the gate's second check:** 400 more games against the published version, on `finetune.confirm_bank`. Played after Lievaart, so the matches above draw what they always did;~~
  - Lievaart level 3, in E9's setting (measured only);
  - ***(Changed Dec 12)* the gate's other two opening sets** (`confirm_bank` and `third_bank`, 400 games each), played after Lievaart so the matches above draw what they always did:
    - every copy, controls included, plays the original on them (`vs_initial_sets`, and over all three, `vs_initial_mean`);
    - a visitor copy also plays the published version on them when that's another net (`vs_published_sets`, `vs_published_mean`);
    - the gate decides on the two means;
  - *(added Dec 3)* **every copy, controls included, from the standard start against the published version:** two greedy games, one per colour (measured only; see the Dec 3 entry);
  - **the held-out visitor games:** the Bellman residual (Huber TD error, the net as its own target, no D4 transform) and the repeat rate. The repeat rate only uses games against the final snapshot or a fine-tuned version, not the demo's early stages, at moves with at least two legal actions.
- **Tests:**
  - `tests/test_finetune.py`, 21 tests. They cover the visitor cuts, the holdout split, sampling, the gate, the gate's bank against `data/openings_8x8.json`, the state round trip, and whole two- and three-night runs on 4×4 (continuing, a cut-short night recovered, the control, a restart, the warm-up). They also cover the orchestrator's power check, lock, rollback rule and report.
    - Finished visitor games are cut exactly as training cuts them.
    - Abandoned ones give a prefix of the full game's transitions, none terminal; under env, the last move is dropped exactly when the side's next decision isn't in the record.
  - Planted bugs, one at a time: all 12 were caught. They were an inverted env drop rule, an abandoned last move marked terminal, the holdout at 30%, p = V/O, the same seed every night, old states kept, nightly checkpoints missing from the pool, Adam not restored, the control given visitor data, a gate ignoring positional, the rollback counting nights before a restart, and the warm-up's transitions triggering steps.
- **Smoke test (Dec 1)** on the real 8×8 agents, written to a scratch folder, not `runs/ft-8x8`. It was a 2-minute night with a 20k warm-up and a 20-opening gate bank, using `--allow-battery`, a test-only flag that `make nightly` never passes.
  - The pull fetched 7 games and the collector answered ok. All four copies warmed up, trained (~1.3k games, ~2.9k steps each), evaluated and saved, and the report came out as designed. That took 3 min 46 s.
  - A second night continued from the saved state, through a detached `tmux` session as `make nightly` launches it.
  - The pre-flight check had refused the first attempt, correctly: the laptop was on battery.
  - **Disclosure:** that first smoke night ran the Lievaart measure. So 2-minute fine-tuned copies, nearly the snapshots, were scored against level 3 on E9's exact bank before E9 ran. E9's plan was fixed before any of this and doesn't change. The numbers aren't copied here, and later tests ran with `--no-lievaart`.

**Night 1 (Dec 1–2, the first real night, 5 h on `mps`).**
- **Throughput:** each copy trained ~136k–140k games and ~450k–470k gradient steps in 5 h, including the 1M-transition warm-up. The 115k estimate was low.
- **Visitor data:** 27 games pulled, 24 for training and 3 held out, ~1,000 transitions per target. That's a visitor share of p ≈ 0.03%, as expected this early.
- **Neither gate passed:** August's visitor copy scored 0.444 head to head against the original and Nash's 0.522, against a bar of 0.55. Both cleared the positional floor. So Learning is still the originals.
- **August's visitor copy is below the rollback line** (0.444 < 0.45 against the initial). That's one night of the three in a row that a rollback needs. Its control scored 0.555, so one night's noise is likely (400 games: SE ≈ 0.025).

**Night 2 (Dec 2–3, 5 h on `mps`).**
- **Neither gate passed:** head to head 0.505 (August) and 0.514 (Nash) against the 0.55 bar, with both above the positional floor. Learning is still the originals.
- **August's dip was noise:** its visitor copy went from 0.444 to 0.505 against the original, so the rollback streak ends at one night.
- **No copy is moving:**
  - against the original, all four are 0.505–0.526;
  - against positional, 0.882–0.899;
  - against Lievaart L3, 0.618–0.685, compared with E9's originals at 0.630 (August) and 0.665 (Nash).
  - Every one of these is within noise. After 1M games in the original runs plus ~250k over two nights at the same settings, the copies sit at the originals' level.
- **Visitor copies match their controls.** Visitor data grew ~4.6×: 4,653 and 4,839 transitions from 104 training games (+13 held out). But p only rose to 0.08% against the 6M-transition own buffer. At ~90 new games a day, p reaches 1% in about two weeks. The controls edge ahead on 5 of 6 measures, all within the intervals.
- **Held out:**
  - Residuals can't be compared with night 1, since the held-out set grew from 3 games to 13. Within night 2, the visitor copies are no better than the controls (August 0.0121 vs 0.0099, Nash 0.0069 vs 0.0070).
  - Repeat rate's first data is 66 Nash moves from held-out games he lost. The visitor copy still plays 80.3% of them and the control 72.7%. The original would play all of them, so the copies have drifted on a fifth to a quarter of those moves without changing strength. With so few games behind it, this is rough.
- **Throughput:** 112k–115k games per copy against night 1's 136k–140k. Most of the gap is night 1's warm-up (cheap games with no gradient steps), which a saved buffer skips. In steady state all four copies were ~7% slower (6.2 vs 6.7 games/s, the same steps per game), which points to other work on the laptop rather than training.
- **Visitor games are nearly all Nash's:** 130 of the 145 pulled by the morning. There were no play API games yet.
- **The code-state split showed up:** the report gave 6dd6c6a, read at the start, while each `meta.json` gave 93386aa, a web-only commit made at 02:00 mid-night. Fixed Dec 3 (see "Built Dec 3: the night's code" below).

**Night 3 (Dec 3–4, 5 h on `mps`).** *(The user asked whether they were "getting too excited about the scores".)*
- **Neither gate passed:** head to head 0.532 (August) and 0.534 (Nash) against the 0.55 bar, with both above the positional floor. Learning is still the originals.
- **Against the original, all four copies scored 0.512–0.534.** Each interval holds 0.5 and 0.55. Pooled over the four (1,600 games): 0.528, roughly [0.50, 0.55].
  - **Likely real, but small:** three nights of self-play (~360k more games on top of 1M) have probably made the copies slightly stronger than the originals. *(Correction, Dec 5: night 4 pooled 0.486, so this didn't hold. Over four nights the copies average ~0.51 against the originals, with no gain beyond noise. See night 4.)*
  - **Not from visitors:** the controls are at the same level. Nash + visitors 0.534 vs its control 0.532; August + visitors 0.532 vs its control 0.512.
- **August + visitors over three nights:** 0.444 → 0.505 → 0.532. Its control went the other way (0.555 → 0.517 → 0.512), and night-to-night moves are about one interval. So this is noise around ~0.52, not a climb.
- **Other measures are flat:**
  - against positional, 0.876–0.911;
  - against Lievaart L3, 0.618–0.660, close to E9's originals (0.630 and 0.665).
- **Chances tonight:** if a copy's true score is ~0.53, a 400-game match reaches 0.55 about 1 time in 5 (SE ≈ 0.025). With two visitor copies, that's roughly a 1-in-3 chance that one passes.
  - A pass would be partly luck, and the published version would really be ~0.53, not 0.55.
  - That's still no worse than the original, and the positional floor guards against a step back.
  - Since the controls match, it would mostly show extra self-play, not learning from visitors.
- **From the start against the original (first night of this measure):**
  - **Nash:** both copies lost all four games (visitor copy 16-48 and 18-46, control 6-58 and 21-43).
  - **August:** the visitor copy won as Black (33-31) and lost as White (14-50); the control won both.
  - These are one deterministic game per colour, so only a run of nights means anything. Still, Nash's copies haven't yet found an opening line that beats the original's.
- **Visitor data:** 214 games pulled, 97 of them new. That's 8,753 (August) and 9,106 (Nash) transitions from 189 training games (+25 held out). p roughly doubled, to 0.15%. There were no play API games.
- **Held out (25 games):**
  - **TD residual:** August 0.0100 vs its control's 0.0102; Nash 0.0079 vs 0.0050, so Nash's visitor copy fits the unseen games no better.
  - **Repeat rate on 93 Nash moves from lost games:** the visitor copy plays 75.3% of them and the control 78.5%. Night 2 had the opposite order (80.3% vs 72.7%).
  - The test set grows each night and its moves cluster in a few games, so neither measure separates the copies yet.
- **What would be a real signal:**
  - a visitor copy clearly ahead of its control on several nights, rather than both drifting together; or
  - the visitor copy's repeat rate settling below the control's.
- **Code:** 67aa236 at both the start and the end, so no mid-night change. The report's "changed since the last night" covers four commits since night 2: the rollback rule (c5d12dc), the start games (a4ab098), undo (21a920b) and the UI fixes (67aa236). None changes training. The server's `git pull` doesn't touch the laptop's run. All four copies exited 0.
- **Throughput:** 108k–112k games and 405k–427k gradient steps per copy, about the same as night 2.

**Night 4 (Dec 5, 00:17–05:19, 5 h on `mps`).**
- **Neither gate passed:** head to head 0.495 (August) and 0.454 (Nash) against the 0.55 bar, with both above the positional floor. Learning is still the originals.
- **Night 3's uptick didn't hold:** against the original, all four copies scored 0.454–0.497. Pooled over the four: 0.486, roughly [0.46, 0.51].
  - Head to head by night (nights 1 → 4):

    | Copy | 1 | 2 | 3 | 4 |
    |---|---|---|---|---|
    | August + visitors | 0.444 | 0.505 | 0.533 | 0.495 |
    | August control | 0.555 | 0.518 | 0.513 | 0.498 |
    | Nash + visitors | 0.523 | 0.514 | 0.534 | 0.454 |
    | Nash control | 0.533 | 0.526 | 0.533 | 0.496 |
    | Pooled | 0.514 | 0.516 | 0.528 | 0.486 |

  - **So ~465k–478k more games of self-play haven't made the copies measurably stronger than the originals.** Night 3's "likely real" was one good night.
- **Nash + visitors is the lowest any copy has been since night 1** (0.454 [0.41, 0.50]), 0.04 below its control. That's about one standard error of the difference, so not a visitor effect yet. It's just above the 0.45 rollback line, so there's no streak.
- **Other measures are flat:**
  - against positional, 0.861–0.917. August control's 0.861 is the lowest of any copy so far and below the floor a visitor copy would need (0.865). Controls aren't gated, so nothing follows from it; one to watch.
  - against Lievaart L3, 0.595–0.670, the same range as before.
- **Visitor copy vs control is mixed:** the visitor copies lead on positional and Lievaart, and the controls lead head to head. Every gap is inside the intervals.
- **From the start against the original:** both visitor copies won both games (August 43-21 and 46-18, Nash 35-29 and 39-25). The August control lost both (15-49, 26-38), and the Nash control split (won 49-15, lost 25-39). On night 3 both Nash copies lost all four, so this flipped completely in one night. These are single deterministic games, as noted before.
- **Visitor data:** 248 stored, 34 new since night 3 (night 3 had 97 new). That's 10,324 (August) and 10,765 (Nash) transitions from 220 training games (+28 held out), and p ≈ 0.17–0.18%. Still no play API games.
- **Held out (28 games):**
  - **TD residual:** August 0.0122 vs its control's 0.0127; Nash 0.0077 vs 0.0059. Nash's visitor copy fits the held-out games worse than its control for the second night running (0.0079 vs 0.0050 on night 3). The held-out set mostly carries over from night to night, so the two nights aren't independent.
  - **Repeat rate on 100 Nash moves from lost games:** the visitor copy plays 79.0% and the control 76.0%. That's flipped every night (80.3/72.7, 75.3/78.5, 79.0/76.0), so there's no signal.
- **Code:** 4dc44ef (a spec-only commit, made a minute before the start). Nothing changed training. All four copies exited 0.
- **Throughput:** 107k–113k games and 403k–425k gradient steps per copy, the same as night 3. The visitor copies ran slightly fewer games than their controls (107.5k vs 113.4k for August, 109.1k vs 111.6k for Nash).

**Night 5 (Dec 5–6, 22:06–03:08, 5 h on `mps`; the first night with the second check).**
- **The second check stopped a lucky pass.** Nash + visitors scored 0.578 [0.53, 0.62] on the gate's openings, the highest any copy has scored, and cleared the positional floor (0.881 vs 0.859). On the second check's openings it scored 0.514 [0.46, 0.56] (200-11-189), so it didn't go live. Under the old one-check rule it would have been published. 0.514 is about the ~0.51 level the copies have shown all along.
- **August + visitors:** 0.525 head to head, so it failed the first check and played no second.
- **Against the original, all four:** 0.492–0.578, pooled 0.532. Nash + visitors 0.578 vs its control 0.534; August + visitors 0.525 vs its control 0.492.
- **Other measures:**
  - against positional, 0.853–0.906. **August control is below the 0.865 floor for the second night running** (0.861, then 0.853). Controls aren't gated; still one to watch.
  - against Lievaart L3, 0.635–0.695, the same range as before.
- **From the start against the original:** Nash + visitors won both again (39-25, 42-22); August + visitors lost both (18-46, 30-34). The August control won both, and the Nash control split.
- **Visitor data: 1 new game** (249 stored). No game has reached the collector since Dec 5 14:21 UTC, though the user played that day (see "Dec 6: no games since Dec 5" below).
- **Held out (28 games):** TD residual August 0.0126 vs control 0.0123, Nash 0.0069 vs 0.0063; repeat rate on 100 Nash moves, 80.0% vs 78.0%.
- **Code:** 8c1fe71 (the second check, and the About text's "two 400-game matches"). All four copies exited 0. Throughput is the same as before.

**Night 6 (Dec 6–7, 5 h on `mps`).**
- **The second check stopped Nash + visitors again:** 0.552 [0.50, 0.60] on the gate's openings, then 0.509 on the second check's. August + visitors failed the first check (0.497).
- **On the second check's openings Nash + visitors has been flat:** 0.519 (night 4's dry run), 0.514 (night 5), 0.509 (night 6). On the gate's it went 0.454 → 0.578 → 0.552 over the same nights. Each bank is fixed, so a copy can do better on one bank's 200 openings than on the other's. That gap moved from −0.065 to +0.064 to +0.044 as the copy changed, so it's noise in which openings suit it, not a trend. The best reading is that Nash + visitors is ~0.51–0.53 against the original, about where its control is (0.531 on the gate's openings; 0.496–0.534 over six nights).
- **Against the original, all four:** 0.497–0.552, pooled 0.522.
- **August control is back above the positional floor** (0.886, after 0.861 and 0.853), so that was noise.
- **Lievaart L3:** 0.627–0.690. Nash + visitors has been at or above its control on 4 of 6 nights (0.665–0.695 vs 0.637–0.680), and ahead on each of the last three (by 0.03, 0.02, 0.05). Each is well inside the ±0.065 intervals, so it's not a result. Lievaart is measured only and never used for a decision.
- **From the start against the original:** both visitor copies lost both games; the Nash control won both (51-13, 60-4).
- **Visitor data:** 7 new games (256 stored), recording again after Dec 5's gap. 227 training games (+29 held out), p ≈ 0.18%.
- **Held out (29 games):** TD residual August 0.0114 vs control 0.0122, Nash 0.0078 vs 0.0064; repeat rate on 100 Nash moves, 76.0% vs 79.0%.
- **Code:** 130ef55 (a spec-only commit). All four copies exited 0; throughput is the same as before.

**Night 7 (Dec 8, 02:35–07:37, 5 h on `mps`).**
- **Neither visitor copy passed the first check** (August + visitors 0.501, Nash + visitors 0.532), so no second check was played and Learning is still the originals.
- **August's control scored 0.552 against the original,** above the bar. Controls aren't gated, so nothing follows. It's what one 400-game match does now and then at the copies' ~0.52 level.
- **Seven nights against the original** (the gate's openings):

  | Copy | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Mean |
  |---|---|---|---|---|---|---|---|---|
  | August + visitors | 0.444 | 0.505 | 0.533 | 0.495 | 0.525 | 0.497 | 0.501 | 0.500 |
  | August control | 0.555 | 0.518 | 0.513 | 0.498 | 0.492 | 0.509 | 0.552 | 0.519 |
  | Nash + visitors | 0.523 | 0.514 | 0.534 | 0.454 | 0.578 | 0.552 | 0.532 | 0.527 |
  | Nash control | 0.533 | 0.526 | 0.533 | 0.496 | 0.534 | 0.531 | 0.492 | 0.521 |

  Nash + visitors' second checks: 0.514 (night 5) and 0.509 (night 6).
  - **All four average 0.517 over seven nights.** After ~790k–815k more games each (about 80% of the original 1M again), the copies are at most slightly stronger than the originals.
  - **No visitor effect:** visitor copy minus control is +0.007 for Nash and −0.019 for August, both well inside the noise.
- **Positional:** 0.881–0.922. Nash + visitors' 0.922 is the highest of any copy so far. For scale, the original itself, the same fixed net, scored 0.870–0.917 against positional across the seven nights, so gaps of ~0.03 there are noise.
- **Lievaart L3:** 0.640–0.685. Nash + visitors (0.672) is behind its control (0.685), so his run of three nights ahead (night 6's note) has ended. He's at or above it on 4 of 7.
- **From the start against the original:** both controls won both games; August + visitors lost both, and Nash + visitors split.
- **Visitor data:** 4 new games (260 stored), 230 for training (+30 held out), p ≈ 0.18–0.19%. Still no play API games.
- **Held out (30 games):**
  - **TD residual:** August 0.0119 vs control 0.0107; Nash 0.0076 vs 0.0066. **Nash's visitor copy has fit the held-out visitor games worse than its control on six of seven nights** (night 2 tied: 0.0069 vs 0.0070). That's the opposite of what training on visitor games should do. The held-out set mostly carries over and each night continues the last, so the nights aren't independent, but it's consistent. August's pair is mixed.
  - **Repeat rate on 100 Nash moves:** 73.0% (visitor copy) vs 68.0% (control). Which one is lower has kept changing (nights 2–7), so there's no signal.
- **Code:** 6e46a24 (spec only: the reward note). All four copies exited 0; throughput is the same as before.

**Night 8 (Dec 8–9, 23:48–04:50, 5 h on `mps`; the first pass).** *(The user: "it looks to me though that August isn't any better than the control".)*
- **August + visitors passed both checks:** 0.557 on the gate's openings, then 0.565 on the second check (222-8-170). Against positional it scored 0.891, level with the original's 0.892 (floor 0.849). It's the publish candidate (`runs/ft-8x8/a-visitor/nights/0008/ckpt.pt`). Nash + visitors scored 0.541 and didn't pass.
- **Not published yet:** that's the user's `make publish`, then commit `web/public` and push. Publishing changes what the site and the play API serve and what the next gate plays against. Neither copy's training changes.
- **The control is as good, so the pass isn't a visitor effect.** August's control scored 0.564 on the gate's openings. The second check was also played offline, Dec 9, outside the nightly (`finetune.match` on `confirm_bank`, the same as the nightly; it reproduced August + visitors' 0.565 exactly):

  | Night 8, offline | Gate openings | Second-check openings |
  |---|---|---|
  | August control vs the original | 0.564 (nightly) | 0.551 (214-13-173) |
  | Nash control vs the original | 0.522 (nightly) | 0.510 (199-10-191) |
  | August + visitors vs August control | 0.507 (194-18-188) | 0.477 (182-18-200) |
  | Nash + visitors vs Nash control | 0.490 (192-8-200) | 0.504 (196-11-193) |

  - **Gated, August's control would have passed both checks too.**
  - **Head to head, each visitor copy is level with its control** (August 0.492 and Nash 0.497 over 800 games each).
  - **So the gain comes from the extra self-play:** ~900k more games each, about 90% of the original 1M again. That's expected, since visitor games are ~0.18% of each batch, about 1 sample in 550.
- **Is August really stronger than the original?** Probably, slightly. Over both checks it scored 0.561 in 800 games, ~3.4 SE above 0.5 (about +40 Elo). Her control's 0.564 and 0.551 point the same way.
- **Eight nights against the original** (the gate's openings):

  | Copy | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Mean |
  |---|---|---|---|---|---|---|---|---|---|
  | August + visitors | 0.444 | 0.505 | 0.533 | 0.495 | 0.525 | 0.497 | 0.501 | 0.557 | 0.507 |
  | August control | 0.555 | 0.518 | 0.513 | 0.498 | 0.492 | 0.509 | 0.552 | 0.564 | 0.525 |
  | Nash + visitors | 0.523 | 0.514 | 0.534 | 0.454 | 0.578 | 0.552 | 0.532 | 0.541 | 0.528 |
  | Nash control | 0.533 | 0.526 | 0.533 | 0.496 | 0.534 | 0.531 | 0.492 | 0.522 | 0.521 |

  - **All four average 0.520.** Visitor copy minus control: +0.007 for Nash, −0.018 for August.
  - **August's two copies scored their highest on night 8,** and her control has been above 0.55 two nights running. That fits August slowly improving with more training. One night isn't enough to call it a trend.
- **Positional:** 0.891–0.917. The original scored 0.873 (Nash) and 0.892 (August) this night.
- **Lievaart L3:** August + visitors fell to 0.583. That's its lowest since night 1 (0.585), and below its control (0.672) and E9's original August (0.630). With 200 games, ±0.07, so it's within noise. Still, it's the one score where the candidate looks worse than the original, so it's worth watching once it's live. Nash's control reached 0.730, the highest of any copy so far.
- **From the start against the original:** Nash's control won both games (50-14, 38-25). August + visitors and Nash + visitors each split, and August's control lost both.
- **Visitor data:** 3 new games (263 stored), 233 for training (+30 held out), p ≈ 0.18–0.19%. Still no play API games.
- **Held out (30 games):**
  - **TD residual:** August 0.0109 vs control 0.0124, the visitor copy better this time. Nash 0.0090 vs 0.0060, so **Nash's visitor copy is now worse than its control on seven of eight nights** (night 2 tied).
  - **Repeat rate on 100 Nash moves:** 74.0% (visitor copy) vs 77.0% (control). Still no signal.
- **Code:** 103bba3 (spec only). All four copies exited 0.

**Published Dec 9 (17:57 UTC, e905c6b): August's night 8** is the site's Learning version (`models/a/ft-0008.onnx`), and the next gates are against it. Its control's night 8 is saved as the rollback point. Nash still has nothing published.

**Night 9 (Dec 9–10, 5 h on `mps`; the first gate against a published version).**
- **Neither visitor copy passed.** August + visitors scored 0.521 against August's night 8 (0.502 against the original). Nash + visitors scored 0.534 against the original.
- **August + visitors fell from 0.557 to 0.502 against the original.** Two independent 400-game matches differ by ~0.035 SE, so that's ~1.6 SE: within noise.
- **August's control is above 0.55 against the original for the third night running** (0.552, 0.564, 0.554).
- **Nine-night means against the original:** August + visitors 0.507, August control 0.528, Nash + visitors 0.529, Nash control 0.522; all four 0.521.
- **Every copy is now past 1M extra games** (1.00–1.04M), double the original training.
- **Positional:** 0.886–0.907.
- **Lievaart L3:** 0.608–0.725. August + visitors is back to 0.632 from night 8's 0.583, so that drop was noise.
- **Visitors against the published August:** 6 games so far, and the agent won all 6.
- **Visitor data:** 8 new games (271 stored), 240 for training (+31 held out). Still no play API games.
- **Held out (31 games):**
  - **TD residual:** Nash's visitor copy beat its control for the first time (0.0056 vs 0.0102), ending night 8's seven-of-eight pattern. August's pair is level (0.0117 vs 0.0114).
  - **Repeat rate on 100 Nash moves:** 69.0% (visitor copy) vs 74.0% (control).
- **Code:** e905c6b (the publish). All four copies exited 0.

**Dec 10: wipeouts in self-play** *(the user: "I want to see if the agents ever experience wipeout victories/losses on their own")*. Scratch scripts, not in the repo.
- **What's kept:**
  - **The original training saved no games:** only the log every 20k games (eval scores, ε, buffer size) and a checkpoint every 20k games.
  - **A nightly copy's replay buffer** (`state/buffer/`) holds the latest night's last ~100k self-play games as transitions. Each night overwrites it.
  - **A game's final board is in the buffer:** a done transition's s2 is the final position. Under `env` (August), both sides' last transitions are done; under `negamax` (Nash), only the last mover's.
  - **Whole games can be rebuilt** from August's buffer, because each game's Black transitions are stored together, then its White ones. Each rebuilt game is checked by replaying it in the engine.
- **The nightly games (night 9's buffers, ε = 0.1):**

  | Copy | Games | Wipeouts |
  |---|---|---|
  | August + visitors | 100,116 | 124 (0.12%) |
  | August control | 100,104 | 102 (0.10%) |
  | Nash + visitors | 98,374 | 33 (0.03%) |
  | Nash control | 98,367 | 30 (0.03%) |

  - **The shortest game Othello allows,** 9 moves to 13–0, happens: `e6 f6 g6 d6 c4 c5 c6 c3 b2`.
  - **So does 64–0 on a full board,** won by White, with Black passing 7 times.
  - **Margins:** 27–29% of games end within 10 discs and 0.5–0.9% by more than 50. Draws are 2.7–2.8%.
- **The original training, replayed:** each checkpoint against itself at the training's ε at that point, 10,000 games each. The real games were partly against past versions (August's pool), so these are close but not the same games.

  | Games trained (ε) | 0 (1.0, random) | 40k (0.82) | 100k (0.55) | 200k (0.10) | 500k (0.10) | 1M (0.10) |
  |---|---|---|---|---|---|---|
  | August wipeouts | 5 | 4 | 4 | **150** | 0 | 3 |
  | Nash wipeouts | 5 | 2 | 3 | 0 | 1 | 2 |

  - **Random play wipes out about 1 game in 2,000.** The trained agents stay around that rate or below.
  - **Lopsided games grow with training:** games won by more than 40 discs go from 1.9% (random) to 5.0% (August) and 8.1% (Nash) at 1M.
- **August's 200k spike is one missed win:**
  - At 200k her greedy opening against herself went `e6 f6 g6 d6 c4 c5 c6 e3`. That leaves Black e2, which wipes White out at once (13–0).
  - Her net rated all five legal moves at +0.83 and played f5, going on to lose 6–58. Every one of those wipeouts came from an exploration move landing on e2 (31 of 37 in a 3,000-game sample were that exact game).
  - By 500k her opening had changed, so the position stopped arising.
  - **The final net still doesn't know it.** At 1M it ranks e2 last of five at +0.40, for a guaranteed win (500k: fourth, +0.54).
  - **For the report:** a value net only learns the positions it keeps visiting. A one-move win that self-play stopped reaching never gets its +1. That's an example for §8's limitations, next to the saturated values ("every move is 1").

**Night 10 (Dec 10–11, 5 h on `mps`).** *(The user: "she already went .585 h2h and I'm worried that is against the original".)*
- **August's gate was against the published version.** `eval.json` names `a-visitor/nights/0008/ckpt.pt` as `published`, and the 0.585 is that match. Against the original she scored 0.514 (the evaluation table's first column).
- **Both visitor copies passed the first check and failed the second:**

  | | Opponent | First check | Second check |
  |---|---|---|---|
  | August + visitors | August's night 8 | 0.585 | 0.516 |
  | Nash + visitors | the original | 0.559 | 0.509 |

  Neither published.
- **The second check so far, every first-check pass:**

  | Night | Copy | First check | Second check | Published |
  |---|---|---|---|---|
  | 5 | Nash + visitors | 0.578 | 0.514 | no |
  | 6 | Nash + visitors | 0.552 | 0.509 | no |
  | 8 | August + visitors | 0.557 | 0.565 | yes |
  | 10 | August + visitors | 0.585 | 0.516 | no |
  | 10 | Nash + visitors | 0.559 | 0.509 | no |

  - **The four that failed all fell to 0.51–0.52 on fresh openings.** That's the copies' usual level, so each first-check score was the lucky high end of one 400-game match. Without the second check, four of these five would have gone live.
  - **Only night 8 held up.**
- **A loop on the gate's openings?** August + visitors beat night 8 by 0.585 but the original by only 0.514, while night 8 beat the original 0.557, all on the same openings. Taken at face value that's a loop, but the second check (0.516 against night 8) says the 0.585 was mostly luck.
- **Against the original:** August + visitors 0.514, August control 0.529, Nash + visitors 0.559, Nash control 0.506.
- **Positional:** 0.877–0.902.
- **Lievaart L3:** 0.625–0.723.
- **From the start against the published version:** August + visitors lost both to night 8, 25-39 and 8-56.
- **Visitor data:** 1 new game (272 stored). The published August is 7–0 against visitors. Still no play API games.
- **Held out:** Nash's visitor copy is behind its control again (0.0077 vs 0.0059).
- **Code:** 67560b6. All four copies exited 0.

**Night 11 (Dec 11–12, 5 h on `mps`; August's second pass).** *(The user: "august passed and published again, but her score against the original is about .5, what does this tell us?")*
- **August + visitors passed against her night 8:** 0.550 on the gate's openings, exactly the bar, then 0.557 on the second check.
  - **Against the original she scored 0.509.**
  - **Against positional:** 0.866, under night 8's 0.890 but above the floor (0.844).
  - **Lievaart L3:** 0.645.
- **`make publish` ran Dec 12 (13:42 UTC):** `published.json` names night 11, so the next gates are against it. The site serves it once the user commits and pushes `web/public`.
- **Nash + visitors:** 0.527 against the original, not passed.
- **Round-robin, played offline Dec 12** on three opening sets: the gate's, the second check's, and a third built the same way as the second with seed 2 (`CONFIRM_SEED = 2`). That's 400 games each, 1,200 per pair:

  | | Gate | Second | Third (fresh) | Mean |
  |---|---|---|---|---|
  | Night 8 vs the original | 0.557 | 0.565 | 0.532 | 0.552 |
  | Night 11 vs night 8 | 0.550 | 0.557 | 0.507 | 0.538 |
  | **Night 11 vs the original** | 0.509 | 0.504 | 0.494 | **0.502** |
  | August control 11 vs the original | 0.504 | 0.534 | 0.492 | 0.510 |
  | Night 11 vs August control 11 | 0.444 | 0.440 | 0.504 | 0.463 |

- **The gains don't add up.** Night 8 beats the original and night 11 beats night 8, but night 11 is level with the original: 0.502 over 1,200 games (±0.03).
  - **What adding up would predict:** if strength were one number (Elo-like), 0.552 and 0.538 would make night 11 about 0.59 against the original. 0.502 is ~3.5 SE short.
  - **So each pass found a version that beats the last one, not one that's stronger overall.** That's the cycling self-play is known for, and what pool sampling is meant to damp (E6's subject).
- **Some of it is also the gate's own luck.** Night 11 is here because it did well on the gate's two opening sets. On the third, fresh set its edge over night 8 is 0.507, and night 8's over the original is 0.532. Even so, scoring 0.55+ on both checks takes a true edge of about 0.53, so the loop isn't all luck.
- **August's control, never gated, beats night 11** (0.463 from night 11's side). The control is level with the original too (0.510).
- **What the gate can't see:** it compares a night only with the published version, so a chain of passes can drift sideways. Night 11 is no stronger than the original, and weaker against it than night 8 (0.502 vs 0.552).
- **Options put to the user:** (a) add a condition against the original; (b) keep night 8 live; (c) leave night 11.
- **Decided Dec 12** *(the user: "go ahead and do a and b")*:
  - **(a)** became the three-set gate ("Built Dec 12" below). The user asked whether the third set should join the gate, noting that night 8 would fail on it alone but not on the mean of three.
  - **(b) Night 8 is live again.** `web/public` was restored from git (`ft-0008.onnx`, and the manifest's night 8 entry), and the night 11 export was removed. Night 8's record went back in `published.json` (its checkpoint, its control's night 8 for a rollback, and its Dec 9 entry). Night 11 was never pushed, so the site served night 8 throughout. The night 11 record is kept in the session's scratch dir only.
- **The round-robin's third column above used a first draft of the third set:** seed 2 without excluding the second set's openings, which it shared one of. Excluding it shifts the seeded draw, so the final set (`finetune.third_bank`) differs in 91 openings. On it: night 8 vs the original 0.530, night 11 vs night 8 0.510, night 11 vs the original 0.494 (`tables/ft-8x8/three_sets.txt`).

**Night 12 (Dec 12–13, 23:54–04:56, 5 h on `mps`; the first night under the three-set gate, and Nash's first pass).** *(The user: "Nash passed last night!")*
- **Nash + visitors passed against the original:**
  - 0.552 on the gate set, 0.570 on the second, 0.540 on the third: a mean of 0.554 over 1,200 games;
  - nothing was published for Nash, so the head-to-head and the original are the same match;
  - positional 0.896, against the original's 0.900 (floor 0.857).
- **Published by the user Dec 13** (`make publish` at 16:22 UTC, commit `f3d099c`, pushed).
  - **On the test set, Nash's night 12 scores 0.517** (602–36–562, 95% CI 0.488–0.545). The caption reads "Scores 0.52 against the Original".
  - His control's night 12 is saved for a rollback.
- **The winner's curse again:** 0.554 on the sets that chose him, 0.517 on the test set. August's night 8 went 0.551 → 0.507.
- **Nash's control did as well:** 0.558 on the three sets, 0.529 on the test set. Controls aren't gated, so nothing follows. As with August's night 8, the first pass shows no visitor effect.
- **August + visitors had her best night against the original,** 0.554, but scored 0.523 against night 8 (0.510, 0.547, 0.512), so she didn't pass.
- **All four copies had a high night:** 0.537–0.558 against the original, the first night all four are above 0.53. 12-night means against the original: August + visitors 0.522, control 0.520; Nash + visitors 0.523, control 0.525 (`make three-sets`, now with night 12).
- **From the start against the published version** (the original, for Nash): Nash + visitors lost both, 22-42 and 17-47; his control won both. One greedy game per colour, so one line each, measured and never used to decide.
- **Positional:** 0.891–0.915. **Lievaart L3:** 0.618–0.700.
- **Visitor data:** 6 new games (300 stored). August's night 8 is 9–3 against visitors on the site. Still no play API games.
- **Held out:** Nash's visitor copy is behind its control again (0.0059 vs 0.0055); repeat rate 76% vs 77%.
- **Code:** 886d837, the three-set gate, test set and rollback on the mean, clean at the start of all four copies.

**Night 13 (Dec 13–14, 22:25–03:27, 5 h on `mps`; Nash's first gate against his own published version).** *(The user: "take a look at last night's results and update the spec".)*
- **Neither passed:**

  | | Against | Gate | Second | Third | Mean | Mean vs the original |
  |---|---|---|---|---|---|---|
  | August + visitors | August's night 8 | 0.490 | 0.490 | 0.481 | **0.487** | 0.548 |
  | Nash + visitors | Nash's night 12 | 0.504 | 0.529 | 0.529 | **0.520** | 0.524 |

- **August beats the original (0.548) but loses to night 8 on all three sets (0.487).**
  - On openings that didn't pick night 8 (the third set and the test set, 1,600 games), night 8 is ~0.513 against the original.
  - If strength added up, 0.487 against night 8 would put night 13 at ~0.50 against the original, not 0.548.
  - That's about 2 SE off: the same non-transitivity as night 11, the other way round, and weaker evidence.
- **Nash fell back to 0.524 against the original,** from night 12's 0.554. That matches night 12's test-set 0.517: night 12's gate scores ran high.
- **Against the original (means over 1,200 games):** August + visitors 0.548, August control 0.505, Nash + visitors 0.524, Nash control 0.544.
  - 13-night means: August + visitors 0.524, control 0.519; Nash + visitors 0.523, control 0.526.
  - August + visitors' last two nights are her two highest (0.554, 0.548). Her 13-night mean edges her control's by 0.005, well within noise.
- **Positional:** 0.887–0.925. August + visitors' 0.925 is the highest of any copy so far.
  - **Night 8's own positional score has ranged 0.875–0.904 over nights 9–13,** on the same openings: positional breaks its last ties at random. So the gate's floor moves by up to ~0.03 from night to night for that reason alone.
- **Lievaart L3:** 0.625–0.728. (The highest so far is Nash's control's 0.743 on night 11.)
- **From the start against the published version:** August + visitors lost both to night 8 (16-48, 29-35). Nash + visitors split with his night 12 (lost 22-42 as Black, won 46-18 as White).
- **Visitor data:** 23 new games (323 stored). Still no play API games.
- **Visitors are now 15–10 against August's night 8,** from 3–9 the night before. They won 12 of the 13 new finished games, and 14 of their 15 wins against night 8 are wipeouts, from lines repeated move for move:
  - **c4 c3 c2 c5 c6 d6 e6 b4 a4** (the visitor as Black wins 13–0 in 9 moves): 8 times, from 4 sessions, first on Dec 11;
  - **d3 c5 d6 c3 c4 e3 c6 c7 d7 d8** (the visitor as White, 14–0): 3 times;
  - **d3 c3 c4 c5 b4 a3 c2 c1 b3 e3** (the visitor as White, 14–0): twice.
  - **The site's agents play greedily,** so a line that wins once wins every time until the live version changes. August's stays night 8 until a night passes.
  - **Over all visitor games, 65 of 255 finished games are wipeouts: 64 of visitors' 85 wins, and one Nash win on Dec 4.** Dec 3 alone had 31, in 135 finished games. *(Corrected Dec 16: this first said 64 of 255.)*
- **Would each net still lose visitors' winning lines move for move?** *(Scratch script, not in the repo.)* Each visitor win was replayed against every night's nets, checking the agent's greedy reply at each of its turns:

  | Net | August: 19 distinct lines (29 games) | Nash: 52 distinct lines (56 games) |
  |---|---|---|
  | Original | 11 | 49 |
  | Night 8, visitor copy | 5 (the lines found against it) | 1 |
  | Night 12, visitor copy / control | 0 / 0 | 2 / 1 |
  | Night 13, visitor copy / control | 0 / **2** | 2 / 3 |

  - **One night of fine-tuning breaks almost every line, with or without visitors' games:** Nash's night-1 visitor copy and control still lose only 4 and 5 of his 56 games. Any training changes some reply along a line, so exact-line replay mostly measures drift, not learning from visitors.
  - **August's visitor copy avoided the Dec 13 lines before it trained on them** (nights 11 and 12 had never seen them), so its night 13 shows nothing either.
  - **August's control at night 13 falls for exactly the two lines repeated against night 8** (the 9-move line and the first 10-move one, 11 games), though it never trains on visitors' games. It has drifted back into night 8's replies on both.
  - **The limit:** a net that answers differently can still lose. The held-out repeat rate below is the per-move version.
  - **No visitor effect shows here either.**
- **Held out:** TD residual: August 0.0129 vs control 0.0132; Nash 0.0086 vs 0.0080, Nash's visitor copy behind again. Repeat rate:
  - August 75% vs 80%, of 20 positions: the first night August's held-out games include ones she lost;
  - Nash 72% vs 75%, of 100.
- **Code:** 9eabb04 (docs and tables since 886d837), clean at the start of all four copies. `make three-sets` now includes night 13.

**Night 14 (Dec 14–15, 23:47–04:49, 5 h on `mps`).** *(The user: "tell me if anything from last night's training run stands out to you".)*
- **Neither passed:** August + visitors scored 0.490 against her night 8 (0.514, 0.489, 0.466 on the three sets); Nash + visitors scored 0.503 against his night 12 (0.546, 0.465, 0.499).
- **Against the original (means over 1,200 games):** August + visitors 0.531, August control 0.562, Nash + visitors 0.516, Nash control 0.517. August's control's 0.562 is one of its two highest, with night 8's 0.564; controls are never gated. `make three-sets` wasn't rerun for night 14 until Dec 16, with night 15.
- **Positional:** 0.879–0.924. **Lievaart L3:** 0.598–0.705.
- **From the start against the published version:** Nash + visitors lost both to his night 12 (21-43, 18-46). August + visitors split with her night 8.
- **Visitor data:** 9 new games (332 stored). Visitors are 5–2 against Nash's night 12 (3 of the 5 are wipeouts, in 15–23 moves, all different lines). Nobody played August's night 8 since night 13: still 15–10.
- **August's visitor copy falls for the 9-move wipeout again** (c4 c3 c2 c5 c6 d6 e6 b4 a4, night 13's entry). *(Scratch script, not in the repo, as for night 13.)*
  - **It would lose all 8 games of that line move for move:** the 6 it trains on and the 2 held out. Night 13's visitor copy lost none. The control went the other way: it fell for two lines at night 13 and none at night 14.
  - **Every net checked is near a tie at every step of the line:** the agent's move leads by 0.000–0.022, or trails by as little, so ordinary training flips it from night to night.
  - **The visitor data says the right thing:** b4 there is a transition with r = −1 and done. The visitor data has 8 such transitions. Each visitor transition was drawn ~18 times that night (228,118 visitor rows over 12,797 transitions), each time as 1 row of 256. The visitor copy still values b4 at +0.83 (the original: +0.87; night 8: +0.81). At ~0.2% of each batch, visitors' games don't move even a value they've shown to be a loss six times.
  - **Neither agent sees one-move wipeouts:** after c4 c3 c2 c5 c6 d6 e6, four of White's six moves (b2, b4, f4, f6) let Black wipe White out next move. Every net puts a losing move first. August's night 8 values the six moves at +0.65 to +0.81. Nash's night 12 has b4 and f6 at +0.40, ahead of the two safe moves (b6 +0.28, d7 +0.33). One ply of search would avoid it (§5.1, lookahead).
  - **It explains the held-out repeat rate's jump:** 8 of August's 20 held-out positions come from the line's 2 held-out games.
  - **The deck has it as backup slide B2, next to the visitor slide** *(Dec 15, the user's request)*.
- **Held out:** TD residual: August 0.0130 vs control 0.0131; Nash 0.0069 vs 0.0084. Repeat rate: August 90% vs 65%, of 20 (the line above); Nash 76% vs 71%, of 100.
- **Code:** fe61cb8 (the Dec 14 Lievaart curve, Edax ladder and endgame grading), clean at the start of all four copies. The nightly uses only `evaluate.play_match` from it, which plays the same games in the same order.

**Night 15 (Dec 16, 00:09–05:11, 5 h on `mps`; it started after midnight, so its report is dated Dec 16).** *(The user: "I just ran the nightly again last night, go ahead and update everything with last night's results".)*
- **Neither passed:**

  | | Against | Gate | Second | Third | Mean | Mean vs the original |
  |---|---|---|---|---|---|---|
  | August + visitors | August's night 8 | 0.507 | 0.506 | 0.534 | **0.516** | 0.552 |
  | Nash + visitors | Nash's night 12 | 0.476 | 0.460 | 0.486 | **0.474** | 0.560 |

- **Nash + visitors had his best night against the original (0.560) but lost to his night 12 on all three sets (0.474).**
  - If strength added up: night 12 scores 0.517 against the original on the test set, the only openings that didn't pick him, so 0.474 against night 12 would put night 15 at ~0.49 against the original. 0.560 is ~2.8 SE above that.
  - With night 12's 0.554 on the three sets instead (which picked him, so it runs high), the prediction is ~0.53, ~1.3 SE below.
  - Either way it's the non-transitivity of August's nights 11 and 13 again, now in Nash. August's night 15 fits: night 8's test-set 0.507 and her 0.516 against it predict ~0.52 against the original, and she scored 0.552 (~1.2 SE).
- **Against the original (means over 1,200 games):** August + visitors 0.552, August control 0.549, Nash + visitors 0.560, Nash control 0.512.
  - Nash + visitors' 0.560 is the second-highest of any copy, after August's control's 0.562 on night 14.
  - 15-night means: August + visitors 0.526, control 0.524; Nash + visitors 0.525, control 0.525. All four are at ~0.525, and there's still no visitor effect.
- **Positional:** 0.873–0.943. Nash + visitors' 0.943 is the highest of any copy so far (night 13's 0.925 was). **Lievaart L3:** 0.640–0.718.
- **From the start against the published version:** August + visitors lost to her night 8 as Black (30-34) and drew as White (32-32). Nash + visitors beat his night 12 as Black (37-27) and lost as White (31-33).
- **Visitor data:** no new games (332 stored). The newest arrived Dec 15 02:46 UTC, before night 14's pull; the collector's health check is ok. Still 15–10 against August's night 8 and 5–2 against Nash's night 12. Over all visitor games, 68 of 263 finished games are wipeouts: 67 of visitors' 90 wins, and Nash's one on Dec 4.
- **The 9-move wipeout** (night 13's and night 14's entries). *(Scratch scripts, not in the repo.)*
  - **Night 15's copies avoid all three repeated lines against night 8.** The visitor copy changes its first reply in each, so it falls for none: 0 of 23 trained-on and 0 of 3 held-out games replay identically. Its control avoids them too.
  - **That's drift in the opening, not learning:** in the line's position (after c4 c3 c2 c5 c6 d6 e6), every night-15 copy still puts a losing move first. The visitor copy values b4 at +0.850 (night 14: +0.835) and plays f6 (+0.857), which also lets Black wipe White out; its control plays f4. Nash's night-15 copies play f6 and f4. A visitor who reaches that position still wins.
- **Held out (40 games):** TD residual: August 0.0131 vs control 0.0133; Nash 0.0078 vs 0.0074. Repeat rate:
  - August 50% vs 45%, of 20: down from night 14's 90%, because the visitor copy no longer replays the line's two held-out games;
  - Nash 70% vs 70%, of 100.
- **`make three-sets` rerun Dec 16:** it now includes nights 14 and 15. The 52 earlier rows are unchanged.
- **Lievaart curve and endgame grading refreshed Dec 16** with nights 14 and 15 (F13, F14; E9's and E10's entries).
- **Code:** c3b922d (night 14's spec entry), clean at the start of all four copies.

**Dec 6: no games since Dec 5** *(the user: "it says only 1 new game, but I'm pretty sure I played multiple times yesterday")*.
- **What the data shows:** a fresh pull at 13:10 MST on Dec 6 still had 249 games, the newest received Dec 5 14:21 UTC (07:21 MST). Every stored game has site 67aa236; none has 8c1fe71, which went live at 20:23 UTC Dec 5. Before that, 15–156 games arrived a day.
- **Checked and fine:**
  - the live site is the 8c1fe71 build with the collector's URL, and "Let the agents learn from my games" is on by default;
  - in headless Chrome, two moves on the live site and a page hide produced one beacon to `https://othello-api.johnnygoodlad.dev/games`, caught in the page and never sent. The collector's own `check_record` accepts the record;
  - the collector answers `/health` "ok", allows the site's origin (preflight), and rejects an empty record with a 400. That 400, at ~20:12 UTC Dec 6, is the only test request that reached it; nothing was stored;
  - the rate limit is 300 games an hour per address, far above anything a visitor plays.
- **The collector's log settles where they were lost** (the user ran `docker logs --since 2026-12-05T14:00:00 othello-web` on Dec 6). It has two lines: the last stored game (14:21 UTC Dec 5) and the test 400 above. No POST arrived in between, not even a rejected one, so no browser sent a game in those 30 hours. Nothing failed on the server.
- **The site's code didn't change:** between 67aa236, which recorded all 249 games, and 8c1fe71, the only change under `web/` is the About paragraph's text. And the live build does send (the headless check above).
- **So the cause is in the browser where the user played,** not the site or the collector. Candidates: a local preview (`npm run dev` has no collector URL, so it records nothing and hides "Your games"); saving turned off in that browser (remembered per browser); or a content blocker stopping beacons to `othello-api`. No other visitors in 30 hours fits a weekend after the Dec 1–4 sharing (40 games on Dec 4).
- **The test (the user's):** on the device they played on, open the live site, check that "Your games" is there and ticked, play a few moves, switch tabs, then run `docker logs --since 5m othello-web` on the server. A "stored" line means that browser records.
- **Result (Dec 6, 22:30 UTC):** the user's test game was stored (8 moves, abandoned, Nash Final as Black), so the live site, the collector and that browser all work. Dec 5's missing games were most likely played on a local preview or with saving off. That test game is ordinary visitor data and trains tonight.

**Built Dec 5: the gate's second check** *(the user's decision, after night 4; nothing had passed yet)*.
- **Why:** over four nights the copies averaged ~0.51 against the originals. At that level, one 400-game match comes out at 0.55 or higher ~5% of the time (SE ≈ 0.025), so with two visitor copies a night, a lucky publish by Dec 16 was about 2 in 3. A higher bar would cut that but block real gains too: at 0.58, a copy truly at 0.55 passes 12% of nights. Passing 0.55 twice cuts a ~0.51 copy to ~0.3% a night (~6% by Dec 16), and a copy truly at 0.55 still passes 25% of nights. These figures treat games as independent coin flips and ignore the 2–3% draws.
- **The rule:** the first check is unchanged (≥ 0.55 head to head on the gate's 400 games, and the positional floor). If it passes, the copy plays the published version again the same night, 400 games on `confirm_bank` (200 openings, both colours), and goes live only if that also scores ≥ 0.55. The positional floor is checked once, on the gate's openings.
- **The openings** (`finetune.confirm_bank`): positions after 8 random plies with no pass, distinct up to the board's 8 symmetries, seeded, so the same 200 every night (as the gate's are).
  - **Why 8 plies, not 6:** the play API's openings (`collector/play_openings_8x8.json`, 1,582) are every 6-ply position not symmetric to a gate opening, so any new 6-ply bank would be play API openings, whose games go into visitor training. A 6-ply position has 10 discs and these have 12, so none can be a gate, E9 or play API opening, and the collector doesn't change.
  - **No shared games either:** a position, or its mirror image, that any game from a gate opening can reach is skipped (8,680 classes, passes included), so no gate game passes through a second-check opening and the second check never replays part of the first.
- **Tried on night 4's visitor copies** (against the original, on CPU, ~4 s for 400 games, so it adds nothing to a night): Nash + visitors 0.519 [0.47, 0.57] on the new openings vs 0.454 on the gate's, and August + visitors 0.501 vs 0.495. Nash's 0.065 gap is the same copy against the same opponent, with only the openings different. That's about 2 SE, the kind of swing the second check is there to catch.
- **The report and `make publish`:** the gate table has a "second check" column ("–" when it isn't played). `make publish` takes a night only if both checks passed. A night from before Dec 5 has no second check, so it doesn't count. That changes nothing in practice, since none passed.
- **Tests:** 7 new or changed (`tests/test_finetune.py`, `tests/test_publish.py`). They cover the decision, the bank's guarantees checked by brute force over exact states and the play API file, passes, the night's wiring (only after a first pass, against the live version, on the new bank), the other evals left as they were, the report cell, and `make publish`. Planted bugs, one at a time: all 9 were caught. They were a 6-ply bank, gate-reachable positions kept, mirror images within the bank, passes not followed, the decision ignoring the second check, the second check against the initial version or on the gate's own openings, `make publish` trusting a one-check pass, and the report hiding the score. (The report one first got through, because the test night never passes its first check; a test with a second-check score was added.)
- **The site's About text** still says a version replaces Learning "if it scores at least 55% … over 400 games". That's the user's wording to update.

**Built Dec 12, later: the test set, the rollback on the mean, a shorter caption, the About text** *(the user's requests)*.
- **The test set** (`finetune.testing_bank`, seed 3):
  - 600 openings (three times the gate's 200), 1,200 games, built like the second set;
  - no opening shared with the second or third set, even mirrored, so no game overlaps any of the gate's;
  - **played only by `make publish`, after a version has passed:** the published night against the original's final net, greedy, on CPU, ties broken by a generator seeded with 3 (`publish.testing_match`). No night plays it, so no decision can see it.
  - **Its score is the site's `score_vs_original`,** and `published.json` keeps the full match under `test`.
  - **A version published before it existed** gets its test score on the next `make publish`, once, without moving Learning.
- **Night 8 scores 0.507 on it** (588–41–571, 95% CI 0.479–0.535), against 0.551 on the gate's three sets.
  - **The test set isn't harder.** Every copy at nights 8 and 11, played the same way:

    | Copy, night | Three sets | Test set |
    |---|---|---|
    | August + visitors, 8 | 0.551 | 0.507 |
    | August + visitors, 11 | 0.502 | 0.525 |
    | August control, 8 | 0.550 | 0.527 |
    | August control, 11 | 0.509 | 0.519 |
    | Nash + visitors, 8 | 0.532 | 0.529 |
    | Nash + visitors, 11 | 0.535 | 0.524 |
    | Nash control, 8 | 0.530 | 0.520 |
    | Nash control, 11 | 0.510 | 0.550 |

    The averages are 0.527 and 0.525.
  - **Night 8 drops the most, and it's the one that was picked.** It scored 0.557 and 0.565 on the two sets that chose it, 0.530 on the third, which didn't, and 0.507 on the test set. That's the winner's curse plus noise: the drop is ~2 SE, and Nash's control at night 11 moved as far the other way.
  - **Every copy sits at ~0.52–0.53 against the original on games no decision saw.** That's a small gain from the nights, the same with or without visitors' games.
  - **For the gate:** at a true 0.525, a night's mean reaches 0.55 about 4% of the time, before the head-to-head condition. Passes will be rare and their captions modest until a copy really improves.
- **The rollback rule uses the mean** against the published version, below 0.45 three nights running *(the user's decision: they asked for a reason not to, and there wasn't one)*.
  - **Why:** 1,200 games instead of 400 makes it better on both sides. At a true 0.50, a false rollback goes from ~1 in 85,000 to effectively never. At a true 0.42, a real collapse is caught 95% of the time instead of 70%. (Ignoring draws.)
  - **A night from before the mean existed** counts by its gate-set score, so the window can mix the two (`rollback_due`).
  - **Against the published version only, not the original.** It's for a copy that has lost what's live; the gate already keeps the original in view.
- **The caption is brief now** *(the user's request: the gate's details go in the "I'm a Nerd" section)*: "August keeps training overnight, including visitors' games. Updated Dec 9. Scores 0.51 against the Original." The score shows to two decimals. *(First drafted as "Performs with a 0.51 win rate", the user's suggested phrasing. Changed the same day, the user's decision: a draw counts as half a point, so the number is a score, not a win rate. Night 8 went 588–41–571 on the test set: score 0.507, plain win rate 0.49. The half-point rule goes in the "I'm a Nerd" section.)* Nash's caption, with nothing published, is unchanged.
- **The About text** now says a new night's version replaces Learning "if it scores at least 55% against both the current Learning version and the Original over 1,200 games", in the user's wording, about as long as before.
- **The facts comment** under "Learning from your games" (`web/index.html`) now has the current gate, its Dec 12 change, the test set, and the visitor-vs-control means, for the user's write-up.
- **Checked on the real runs, on a scratch copy of the site:** `make publish` changed only August's `score_vs_original` in the manifest (0.5575 → 0.5071), kept night 8 live, and touched no model. The real `web/public` and `published.json` are unchanged. Running `make publish` is the user's step.
- **Tests:** 6 new or changed:
  - the test set against the gate's, by brute force;
  - the test set against the second and third sets;
  - no night playing it, visitor copy or control;
  - the rollback on the mean, with old nights mixed in;
  - `make publish` playing the new version against the original (not the version it replaces) on the test set, once;
  - an older published version getting its score once.
  - The web test checks that the caption shows the score.
- **Planted bugs:** all 10 caught, one at a time.
  - **`make publish`:** the score from the gate's mean; the test match against the live version; no update for an older version; replaying it every run.
  - **The set:** the second set's openings; no exclusion of the third set; one gate set's size.
  - **The rollback:** the gate set alone; no fallback for old nights.
  - **Nights playing the test set.**
  - Two first showed as missed, but only because the run's `-k` filter didn't match the new test's name. Re-run with the right filter, both were caught.
- **Suite:** 486 passed, 53 web tests passed, lint and format clean.

**Built Dec 12: the three-set gate** *(the user's decision, after night 11; see its entry)*.
- **The rule:** a visitor copy goes live if its score over three opening sets is ≥ 0.55 **against the published version and against the original**, and it isn't clearly worse against positional (unchanged).
  - **The sets** (`finetune.gate_sets`):
    - the gate's 200 openings;
    - the second check's 200 (`confirm_bank`, seed 1);
    - a third 200 (`third_bank`), built the same way with seed 2 and sharing no opening, even mirrored, with the second.
  - **No game on one set reaches another's openings.**
  - **400 games a set, scored over all 1,200.** That's the mean of the three, SE ≈ 0.014.
- **Why the mean of three, not each set ≥ 0.55:** each set alone is a 400-game match, as noisy as before. Requiring all three would stop real improvements, since a copy truly at 0.55 would pass only 1 time in 8. Taking the mean is one bigger match. Ignoring draws:

  | True score | Old (two checks) | All three ≥ 0.55 | Mean ≥ 0.55 (now) |
  |---|---|---|---|
  | 0.50 | 0.05% | 0.001% | 0.03% |
  | 0.52 | 1.3% | 0.15% | 1.9% |
  | 0.55 | 25% | 12.5% | 50% |
  | 0.58 | 79% | 70% | 98% |

  So a lucky pass at the copies' usual ~0.52 is about as rare as before, and a version that's really better passes far more often. The median of three was also computed for the record, but it isn't used to decide: it throws away two of the three matches.
- **Why against the original too:** night 11 beat night 8 but not the original. The gate only compared each night with the published version, so passes could drift sideways. Now every published version has beaten the original by the bar.
- **Changing the gate after the fact** *(the user asked whether that's wrong)*:
  - **It's an engineering rule for what goes on the site, not a hypothesis test, so fixing it once it's shown a flaw is fine.** The research comparison, visitor copy against control, doesn't depend on it: the gate trains nothing. It only picks what's published and what the next gate plays.
  - **What would be wrong:** rewriting history or hiding the change. Past nights' `eval.json` keep their two-check results as decided. The three-set results for them are separate (below), labelled as what the new rule says. This entry records the date and the reason.
  - **One honest caveat for the report:** the rule was changed after seeing a result it would have blocked.
- **`eval.json`, every night:**
  - every copy: `vs_initial_sets` and `vs_initial_mean`;
  - a visitor copy: also `vs_published_sets` and `vs_published_mean`;
  - the gate: `vs_original`, plus `h2h` (now the mean against the published version) and `sets`. The old `first_passed` and `confirm` are gone.
- **Unchanged:**
  - `vs_initial` is still the gate set's match against the original. It's played first, in the same order, so the gate set's matches and Lievaart draw what they always did.
  - ~~The rollback rule still reads `vs_published` (the gate set alone, below 0.45 three nights running). Moving it to the mean is the user's call.~~ *(Moved to the mean later on Dec 12, the user's decision: "Built Dec 12, later".)*
  - Positional is still on the gate set.
- **Costs a few extra matches a night:** 2 per control, 2–4 per visitor copy. Night 11 re-evaluated this way took 25 s on CPU without Lievaart.
- **`make publish`:**
  - takes only nights that passed the three-set gate (`gate.vs_original` present); two-check nights don't count;
  - its line shows both means;
  - ~~the site caption's `score_vs_original` is now the three-set mean (the gate set alone for a night from before).~~ *(Later on Dec 12: it's from the test set.)*
  - ~~**Night 8's live entry still says 0.5575, from the gate set.** Its three-set mean is 0.551. Re-publishing to update it is the user's call.~~ *(Later on Dec 12: `make publish` gives it its test-set score, 0.507.)*
- **The morning report:**
  - **The gate table** shows each set against the gate's opponent, the mean, and the mean against the original.
  - **A night from before is marked "(2 checks)"** and is never listed as a publish candidate.
  - **"vs the original" in the evaluation table is now the three-set mean.**
- ~~**The site's About text** describes the old gate ("two 400-game matches"). That's the user's wording to update.~~ *(Updated later on Dec 12, at the user's request.)*
- **History under the new rule** (`make three-sets` → `scripts/three_sets.py` → `tables/ft-8x8/three_sets.{txt,json}`):
  - **How it was built:** every copy's every night against the original on all three sets, and each August night 9–11 against night 8. Matches a night already played were reused from `eval.json`; the rest were played Dec 12, greedy, on CPU. Re-running only adds new nights.
  - **Checked against what was recorded:** night 11 re-evaluated through the new `evaluate_night` reproduced it exactly (0.5021 against the original, 0.5392 against night 8).
  - **Only August's night 8 would have passed** (0.551 on both means, since the published version was the original). So the new rule agrees with every past decision except night 11's.
  - **The near misses:** August night 10 (0.547 against night 8, 0.532 against the original) and August night 11 (0.539, 0.502). Nash's best mean was 0.540 (night 10), and he never passed under either rule.
  - **Visitor copy against control, 11 nights at 1,200 games each against the original:**
    - August + visitors 0.519, August control 0.519;
    - Nash + visitors 0.520, Nash control 0.522.
  - **No visitor effect at all, and all four copies sit at ~0.52 against the originals.**
- **A held-out set for honest scores** ~~**(not built)**~~: a version is published because it did well on these three sets, so its scores there run a little high (the winner's curse). Night 8 is 0.557 on the gate set, 0.551 over all three, and probably a bit under that in truth. A fourth set, never used to decide, would give unbiased numbers for published versions. ~~It's cheap to add if the report needs it.~~ *(Built later on Dec 12, the user's request: the test set. Night 8 scores 0.507 on it.)*
- **Tests:**
  - the decision;
  - both new sets against the gate's, by brute force over exact states;
  - the third set against the second;
  - the night's wiring: each set once against the live version and once against the original, and the decision on the means;
  - with nothing published, the original played once per set;
  - the other sets played after the gate set's matches;
  - the report, for a three-set pass and an old two-check night;
  - `make publish`: only three-set passes, both means shown, the caption's mean.
- **Planted bugs:** all 10 caught, one at a time.
  - **The decision:** ignoring the original; deciding on the gate set instead of the mean; the mean being the gate set alone.
  - **The sets:** the third set allowed to repeat the second; the other sets played against the original instead of the live version.
  - **The report:** its mean column showing the gate set; listing two-check passes as candidates.
  - **`make publish`:** taking two-check nights; the caption using the gate set.
  - **Order:** the extra sets played first.
  - **The first ordering test missed the last one,** because random draws only matter on exact ties, which tiny test nets rarely make. It was replaced by one that checks the order of the calls. The Dec 5 second-check test had the same blind spot.
- **Suite:** 480 passed, lint clean.

**Built Dec 11: the gate table names its opponent** *(the user's request, after night 10's 0.585 looked like it might be against the original)*.
- **An "against" column** before "head to head" in the morning report's gate table: "night 8" when the gate played a published night, "the original" before any publish. It's read from `eval.json`'s `published`, so `make morning` shows it for past nights too.
- **Tests:** `test_report` checks "the original", and a new test checks "night 8". Three planted bugs were all caught: always "the original", always a night number, and the column ignoring `eval.json`.

**Built Dec 2: `make publish` and the site's Learning version.**
- **`make publish`** (`src/othello_rl/publish.py`). For each agent, it takes the newest night of its visitor copy whose gate passed **against the version the site serves now**: eval.json's `published` must be the live checkpoint. A night that passed against an older version never met what's live, so it doesn't count. That night is then:
  - exported to `web/public/models/<a|n>/ft-<night>.onnx`, named by night rather than by date, since nights are unique and ordered and the date is in the manifest;
  - checked against torch;
  - set as the agent's manifest `learning` entry (`model`, `night`, `updated`, `games`, `score_vs_original`, `score_vs_positional`);
  - recorded in `runs/ft-8x8/published.json`, which the next night's gate reads.
- **Only the original and the latest are kept:** older `ft-` files are removed.
- **Re-running is safe:** a published version that `make demo` wiped is exported again. `make demo` now writes `learning: null`.
- **Run for real on Dec 2:** nothing passed, so both agents got `learning: null`, the only change.
- **Publish tests** (`tests/test_publish.py`, 5 tests): nothing passed; newest passing night; a night gated against an older version doesn't count; restoring after `make demo`; an export that disagrees with torch is refused, with nothing written. All 7 planted bugs were caught.
- **The site:**
  - `web/src/versions.ts`: `learningSnapshot` is the published net, or the original's final net under the id `learning`. So a game records which version the visitor chose (`snapshot: "learning"`) and which net actually played (`model`). `visitor.py` counts "learning" as a full-strength agent.
  - `versionCaption` in `labels.ts` holds the caption wording, the user's to change.
  - `web/tests/versions.test.ts` checks behaviour, not wording. The date test passes in the time zones furthest from UTC on both sides.
- **Headless Chrome, 17 checks passed:**
  - **Nothing published:** Learning hides the ladder, plays `models/n/final.onnx`, and records `snapshot: learning`.
  - **Switching:** changing agents keeps Learning, and the Original keeps its chosen stage through a Learning detour.
  - **Published (simulated by rewriting the manifest in flight):** August's Learning loads the published net, captions "Dec 5", and records `snapshot_games` 1.4M. Nash, with nothing published, keeps his own caption.
  - **"I'm a Nerd":** it scrolls to the section; all 6 figures load; the six numbers in its text are filled from the manifest; no fact note shows as text; no horizontal scroll at 360 px.

**Dec 2: the morning report as tables** *(the user's request, "like game-stats")*. `make morning` prints fixed-width tables:
- **Training:** night, time, games, in all, gradient steps, and visitor transitions, games and share p.
- **Evaluation:** vs the original, vs positional, vs Lievaart L3 with Wilson 95%, and Lievaart's start games as W-D-L.
- **Gate:** the visitor copies' head to head against the bar, and positional against the floor, with a list of publish candidates.
- **Held-out visitor games:** TD residual and repeat rate.
- **Visitors against the fine-tuned versions:** per model and source.
- **Play API:** day, key, agent, openings played, won, lost and drawn, the two games from the start, and the model.

Failures (with the log's tail) and per-copy notes come after the tables. Each night now saves the report's data (`reports/<name>.json`: notes, exit codes, which night of each copy, games file, new game ids), and `make morning` renders it fresh, so format changes reach old reports too. Night 1's report predates that and is rebuilt from its notes (`doc_from_markdown`). The `.md` is still written, as a plain-text copy. Tests check table cells against the night's files, not wording. 431 Python tests pass.

**Built Dec 2: `make game-stats`** *(the user asked for visitors' games by setting; visit counts were offered and declined)*.
- **What it shows:** `scripts/game_stats.py` pulls the latest games (read-only), then counts each game as abandoned, won, lost or drawn from the visitor's side. Shares of abandoned are out of all games; shares of won, lost and drawn are out of finished games. The counts are by agent, version, agent and stage, visitor's colour, and move hints, plus colour × hints against the trained agents, games a day, and the median length of an abandoned game. Play-API games are counted apart, per key.
- **How finished games ended** *(added Dec 2)*: by agent and stage, each finished game is board full, a wipeout either way (one side has no discs), or blocked (squares empty but neither side can move), with each kind's median length. **First look: visitors wiped out Nash's Final in 11 of 54 finished games, at a median of ~17 moves**, and that's most of their wins. It's the weakness the Dec 1 wipeout discussion predicted: self-play rarely produces early wipeouts. None so far against Learning (4 games). Six Final games ended blocked, at 63 discs with one square nobody could play.
- **Not recorded:** "Show legal moves", so the stats can't split by it. Adding it would mean changing the record format and redeploying the collector. *(Recorded since Dec 3, with take-backs: `make game-stats` now splits by both, with older games as "not recorded".)*
- **First run (65 site games, Dec 1–2):**
  - 14% abandoned, at a median of 14 moves in;
  - visitors won 16 of 56 finished games (29%), with no draws;
  - with the move hints they won 6 of 12, without them 10 of 44;
  - Nash got 62 of the 65 games.
- **Report fix found on the way:** the morning report's "new since the last pull" compared against the shared local copy of the games, so any pull in between (`make game-stats`, `make visitor-games`) made the next report undercount, and could drop play-API games from its section. Each night now saves the ids its pull saw (`runs/ft-8x8/pulled_ids.json`) and counts new games from those. Before that file exists, it falls back to the games received before the newest night started, which reproduces night 1's 27 exactly. The wording is now "since the last night". Tested.
- **A second bug, also fixed:** the report's summary helper loaded `collector/play.py` without registering it in `sys.modules`, so its dataclasses failed. The test had passed only when another test file loaded it first. In use, the report would have crashed once it had a play-API game. 429 Python tests pass.

**Built Dec 2: the play API** *(the user's request: his boss's Claude-written move-suggester beat Nash and he offered to run it continually)*. It lets a program play the agents over HTTP, and its finished games go into the same `games` table as visitors', for the nightly fine-tuning. It's built into the collector's container: `collector/play.py` holds the logic, `collector/app.py` the routes and SQL, and `collector/PLAY_API.md` is the players' guide.
- **The server chooses every game**, since two deterministic players would replay one game forever (the user's requirements):
  - **Each opening from both sides:** each day (UTC) a key gets the next 50 openings of a fixed bank and plays each once as Black and once as White (`PLAY_OPENINGS_PER_DAY`).
  - **Plus two games from the standard start** *(added Dec 2, the user's request)*: one from each side, played first so they happen even on a short day. They show how the agents do in their own openings. That makes **102 games a day per key and agent**.
    - They repeat while neither player changes, so the visitor data gets two near-identical games a day, about 2% of the API's games. Kept under the no-de-duplication rule; the user can ask for repeats to be skipped.
    - Their records have `opening` 0, so every move counts for training.
  - **The bank** (`collector/play_openings_8x8.json`, from `scripts/make_play_openings.py`): every 6-ply position, merged under the 8 symmetries, minus anything symmetric to the 200 gate openings (whose first 100 are every experiment's bank and E9's). That leaves 1,582 openings, about a month before they repeat. Each is turned by a symmetry that keeps the start fixed, so all four first moves appear.
  - **Why exclude the gate openings:** training on games from them would leak into the gate and the evaluations.
- **The opponent is the latest version:** the agent's Learning version, whichever net the live site's manifest names (`make publish` + push). It's fetched from the site and checked again every 10 minutes, with no redeploy. Moves follow the site's rule: greedy on Q, and the only legal move when there's one.
- **Training skips the random opening moves.** Records carry `opening` = 6, and `visitor.py` takes no transitions from those plies; the positions they reach still count. Records are tagged `site: "api/<key name>"`. `games.check_record` refuses both the field and the tag on the demo's `POST /games`, so the tag always means the server played the agent's side. The morning report counts play-API games separately and tallies their results apart.
- **Limits:** keys are per player, and the server holds only their SHA-256 hashes (see "Keys from the laptop" below). Other limits:
  - 4 games in progress per key and agent;
  - a game with no move for an hour is abandoned and its slot reopens (abandoned API games aren't stored);
  - 3,600 requests an hour per key.

  Starts for one key are serialized with a Postgres advisory lock, after the end-to-end test caught a race: five simultaneous starts gave four 201s and a 503 instead of a 429.
- **Tests:** `tests/test_play_api.py` (15) covers:
  - squares, and the bank being exactly the generator's output: legal, distinct up to symmetry, no gate openings, all four first moves;
  - the schedule (both colours each; no repeat within the bank's length);
  - the net's Q matching the web fixture, and its moves;
  - the manifest following a publish, with the cache and the site-down fallback;
  - game flow, records passing `check_record(api=True)` and refused without it;
  - the opening skip in training, for both targets, and keys.

  `tests/test_finetune.py` covers the report's separate tally. All 415 Python tests pass.
- **End to end, in Docker** (the real image and Postgres 18, the demo's files served as the site, 3 openings a day), 23 checks passed:
  - 401 without or with a wrong key;
  - five simultaneous starts give four games and a 429, and 8 at once give 4 and 4 in all 10 trials;
  - illegal and garbled moves get 400 with the legal moves; a move after the end gets 409;
  - an abandoned game's slot is replayed;
  - a 7th game gives a 429 with `resets_at`, and the day's 6 slots are 3 openings × both colours;
  - 6 records are stored with `api/` and `opening` 6, and **all 168 of Nash's moves equal the site's net's**;
  - the nightly pull format loads into training; the demo's route still works and refuses a faked API record.

  With a manifest naming another net (a simulated publish), all 28 of the agent's moves came from it, against 12 of 28 for the original. The container used 55 MB of its 256 MB.
- **Deploying (the user's):** `git pull` and rebuild (`docker compose up -d --build`). Caddy already routes the whole subdomain, so nothing else changes. Then `make play-key NAME=…` from the laptop.
- **Keys from the laptop** *(Dec 2, the user's choice after weighing self-serve keys)*.
  - **Why not self-serve:** a form that emails keys automatically was considered and rejected for now. Free keys would defeat the per-key daily limit (one person, many keys). Strangers' bots could swamp, or deliberately poison, the visitor data. And the server sends no email. Requests are expected to be a handful.
  - **Keys live in the database** instead: a `play_keys` table of SHA-256 hashes, created by the collector at startup, with a partial unique index so a name can be reissued after a revoke and keep its `api/<name>` tag. The `PLAY_KEYS` env setting is gone.
  - **The commands** (`scripts/play_keys.py`): `make play-key NAME=…` makes a key on the laptop, prints it once with the guide link, and inserts only the hash over ssh, the same route as the nightly pull. It works at once, with no restart. `make play-keys` lists keys with each one's games in all and today; `make revoke-key NAME=…` turns a key off at once.
  - **Checked end to end** in Docker against the real image:
    - errors explained for "the collector isn't deployed yet", a duplicate name and a bad name;
    - the raw key is never in the database;
    - the key works at once, the listing counts its games, a revoked key gets 401 at once, and the name can be reissued with the daily quota carried over (it's per name).

    The run caught two bugs, both fixed: psql's "UPDATE 0" line read as a row, so revoking twice claimed success (now `psql -q`); and the listing's "today" counted the previous key's games.
  - **On the site** *(Dec 2)*: a last "I'm a Nerd" topic, "Play with your own program". It has two portfolio-style buttons: "Email me for a key", a mailto to contact@johnnygoodlad.dev with a subject and a prompt asking what they'll play with, and "Read the API guide", linking `collector/PLAY_API.md` on GitHub, which works once pushed. The menu picks the topic up from its heading.
- **Summaries** *(added Dec 2, the user's request)*.
  - **What it says:** the random openings won, lost and drawn, and the two games from the start with scores, per agent and day. It comes in four forms: `play.summarize` / `summary_text`, plus a one-line `text`.
  - **For the player:** in `GET /play/today`, as `day_summary` with the day's last game, as `summary` in the "today's games are done" 429, and for any day at `GET /play/summary?day=…`.
  - **For the user:** a "Play API (games since the last pull)" section in the morning report, per key and UTC day, built from the pulled records (no new server access).
  - **Storage:** `play_games` now stores each game's final disc counts for it. The table was changed before its first deploy, so there's no migration.
  - **Checked:** in Docker, 28 end-to-end checks passed, with the schedule now 2 + 3 × 2 = 8 games a day at the test setting. They covered the start games first, the summary in all four places, the report line, and all 228 of Nash's moves matching the site's net. 425 Python tests pass.
- **Open:**
  - ~~whether the boss's script is a local engine or calls Claude per move (he's asking)~~ *Answered Dec 4, below;*
  - whether bot games should stay in the visitor data. They're tagged, so they can be separated later.
- **How the boss beat Nash** *(Dec 4, from him)*:
  - **How the game went:** he played with a Claude session, sending a screenshot and then move coordinates. Partway in, the session said a search script would be easier for the rest of the game, and with it he won.
  - **The script he sent:** a pure-Python, local engine with no network and no dependencies.
    - **Mid-game:** iterative-deepening alpha-beta for a set time (5 s a move by default), with a hand-written evaluation: corner/edge weights, mobility and frontier discs.
    - **Endgame:** an exact solve once 12 or fewer squares are empty.
    - **Use:** it doesn't play the site. The user types both sides' moves, and it ranks the side to move's options. It starts from the standard position, a move list (`--moves`), or any board (`--board` with `--turn`).
    - **Coordinates and start position:** the same as the site's, so the site's move names go straight in.
  - **Why it wins:** the agents choose each move from their Q-values with no search, so from a close position with ~12 empties the exact solve finds the win.
  - **Stored in `third_party/private/`, gitignored:** private engines and scripts players send go there (`.gitignore`). It has no license, and the repo is public, so it stays out until its author agrees to publishing.
  - **If he agrees, the Lievaart pattern:** a port with attribution in `src/othello_rl/` as a `Player`, and the original left out of git.
- **Tried against the original Nash** *(Dec 4, the boss asked the user to try it)*. One game from each side at the script's defaults (5 s a move, an exact solve at ≤12 empties) against the source run's final checkpoint (`g1000000.pt`, the site's Final), greedy. Both games were run twice. The harness was a scratch script, not committed.
  - **The script won all four:** 59-5 and 44-20 as Black, 47-17 both times as White. Each game took ~2 minutes.
  - **Not deterministic:** it has no randomness, but it searches for a fixed time, not to a fixed depth. As Black, the two runs split at move 7: the script reached depth 9 instead of 8 in its 5 s and chose d2 instead of c2. As White, both runs reached the same depths at every move, so the games were identical. Nash's greedy play is the same every time, so all the variation comes from the script. A fixed depth would make it repeatable.
  - **Won by the search, then the solve:**
    - It searched 6–12 moves ahead in the mid-game.
    - The exact solve started around move 49 and already saw a forced win, by 20–52 discs.
    - In the second Black game it was behind 19-33 on discs at move 48, with Nash holding two corners, and still won 44-20. Mid-game disc counts don't show who's winning; the search does.
  - **Even a shallow search won once:** a quick check at 0.05 s a move (about depth 6, exact solve only at ≤6 empties) beat Nash 57-7 as White and lost 29-35 as Black.
  - **How this fits the other results:** Nash scores ~0.66 against Lievaart L3, which searches 4 plies with a cruder evaluation. This script searches deeper, evaluates better and solves endgames exactly, so it's a much stronger opponent than anything in the evals.
- **A possible later measure, not planned** *(Dec 4, the user asked)*. A match against this script is literally how a visitor beat the agents, so it would be a fair test. Four things to settle first:
  1. **Thinking time:** it thinks for a set time, so its depth depends on the machine. A match would fix the depth instead.
  2. **Speed:** it's pure Python. A few seconds a move is roughly 2–3 minutes a game, so hours for a 200-game match.
  3. **What to report:** the exact endgame decides most close games. Report results with and without it, or at a few depths.
  4. **Results must be reproducible,** so a measure in the report needs the code committed, with the author's permission.
  - E9 (Lievaart) already covers a classic search engine and isn't finished, so this would come after it, if at all.

**Built Dec 3: the night's code** *(the user noted it Dec 3, to be done once night 2 finished)*.
- **The bug:** `finetune.run_night` read `rundir.git_info()` when it wrote `meta.json` at the night's end, so a commit or edit made mid-night, even a web-only one, was recorded as the night's code. Night 2 showed this (see above).
- **The fix:**
  - `run_night` now reads the code state first thing and stores that in `meta.json`.
  - `nightly.py run` reads it again once the copies finish. If a commit or an uncommitted edit came in meanwhile, the report gets a "code:" note with both commits (`code_changed`).
- **The report's play API wording:** "(of those, 0 and 0 from the play API)" now reads "(play API games among them: 0 stored, 0 new)". Night 2's saved report keeps its old line.
- **The rollback rule now compares against the published version** *(the user's decision, the same day)*. `rollback_due` reads each night's `vs_published` (the gate's head to head) in place of `vs_initial`. Nothing has been published, so the two are the same match on nights 1–2 and no past decision changes. A new test gives the nights different scores against each version, so it can tell which one the rule reads. It fails under the old rule.
- **The control rolls back with its visitor copy** *(the user's decision, the same day)*.
  - **On publish:** `make publish` saves the control's counterpart in `published.json` as `control_checkpoint`. That's the control's checkpoint after the same night, so the same number of nights and the same seeds (`publish.matching_control`). If the control hasn't completed that night, it's the newest night before it, and the publish output says so. If the control has no night at all, it's the original. Every night's `ckpt.pt` is already kept (637 KB each on 8×8), so nothing is copied.
  - **On a rollback:** `nightly.restarts` decides who restarts. The visitor copy restarts from the published version, and its control from `finetune.published_control_checkpoint`. Until a first publish, both restart from the original. The control follows only when both copies run that night, so running a subset can't roll it back twice. The report notes "rolling back with its visitor copy".
  - **Tests:** the pair's restart points with nothing published and after a publish; a control running without its visitor copy; a visitor copy that isn't due; and publish saving the same-night control even when the control has run further, or the newest before it when it's behind. Three planted bugs were all caught: the control never following, the control restarting from the visitor's checkpoint, and publish saving the control's newest night.
- **From-the-start games against the published version** *(the user's design, the same day)*.
  - **The gap they cover:** every gate game starts after 6 random plies, so the agents' own first 3 moves per side are never tested. Every visitor game starts from the standard position, so that's where visitor copies could learn something the gate can't see.
  - **The option the user turned down:** an "own openings" match, sampling near-best moves for the first 6 plies to get variety. The user's reason: the agents never play near-best moves against visitors, only their top move, so "I'm not interested in what they almost learned, but what they did learn."
  - **What was built:** each copy, visitor or control, plays the published version (the original until a publish) from the standard start, greedily, once as each colour (`evaluate.start_games`). eval.json stores it as `start_vs_published`, with each game's result and disc count, the copy's first. The report shows it as its own table after Evaluation. It is measured only and never used for a decision. It runs after every other match, so the gate's random tie-breaks are unchanged.
  - **Tests:** one game per colour that mirrors when a net plays itself, with results consistent with the disc counts; every copy gets it, controls included; the other evals are identical with and without it; the report's cells match eval.json. Four planted bugs were all caught: played before the gate's matches, visitor copies only, the score reversed, and the report's columns swapped. 438 Python tests pass.
  - **Nights 1–2, computed afterwards for a check (printed, not written to their eval.json):** August + visitors lost both games on night 1 and won both on night 2. Nash + visitors went from a loss and a draw to two losses. August control went win/loss → loss/win, and Nash control win/win → loss/win. So this is two deterministic games: one changed opening move changes the game. A run of nights is the signal, not one night. The originals against themselves: August's line is a Black win 46-18, and Nash's is a White win 57-6.
- **Kept as is (the user's call, the same day):** the visitor copies train on every visitor game, whoever the visitor played. That includes games against a published version, which is the copy's own earlier self. Q-learning is off-policy, so any game's transitions are valid targets. The repeat rate also stays as is. After a publish it will count games where the visitor copy's own earlier snapshot made the moves. The visitor copy descends from that snapshot, so it tends to repeat those moves more than the control does. Read its repeat rate with that in mind, or split by the record's `model` when writing it up.
- **Tests:** a commit landing while a copy trains leaves `meta.json` at the start's commit. This test fails on the old code. `code_changed` notes a new commit and a newly dirty tree, and stays quiet otherwise. 436 Python tests pass, and ruff is clean.

**Built Dec 3: undo, and recording "Show legal moves"** *(the user's request; defaults agreed: no undo after the game ends, and undo back to the first disc)*.
- **The page:** see §5.1 "Undo".
- **The record** gains `legal_hidden` and `undos` (§5.6, the fields). `RECORD_VERSION` stays 1: the collector accepts records with or without the two fields, so pages loaded before the deploy still send valid games.
- **The collector:**
  - **`games.check_record`** validates both fields. `legal_hidden` is strictly increasing, the visitor's own moves only, and in range, like `hints`. `undos` is an integer from 0 to 100,000. `opening` stays play-API-only.
  - **Which copy is kept (`app.py` UPSERT):** a game sent more than once used to keep the copy with the most moves, which assumes a game only grows. A take-back breaks that: a copy sent at 8 moves (tab hidden) would have outlived the 6-move line the visitor kept. It now keeps the copy with the most undos, then the most moves. Both only grow over a game, so that's always the latest. The page sends again whenever the pair changes (`sendKey`).
- **`make game-stats`:** two new tables, by "Show legal moves" (hidden for any of the visitor's discs, or shown) and by take-backs (any, or none). Games from before Dec 3 count as "not recorded".
- **Deploying:** both halves can go in one commit. **Deploy the collector right after pushing**, since GitHub Pages rebuilds the site on the push. Until the new collector is running, the old one refuses every record from the new page, because the two fields are unknown to it. That's a few minutes at a few games an hour. Pages already open keep sending the old format, which both collectors accept.
- **Edge case, accepted:** a game sent mid-game (tab hidden) whose visitor then takes back every disc and leaves keeps its earlier copy. A game with no visitor disc isn't sent, and the collector refuses one.
- **Checked:**
  - **Web:** 52 tests (6 for undo on real games, including both kinds of pass; 2 for the record).
  - **Python:** 448 tests (collector: old records still accepted; 8 bad values refused; game-stats: the three groups kept apart). Typecheck and build pass.
  - **End to end:** the built site recording to the real collector image with Postgres 18 in Docker, driven by headless Chrome. All 11 checks passed:
    - Undo hidden at the start and after the game;
    - shown while the agent thinks, and the reply dropped;
    - a take-back after the reply;
    - a finished game with 2 undos and a hidden-legal move recorded;
    - undo clearing a preview;
    - no horizontal scroll at 360 px.
  - **Database:** each stored game was the last copy sent, including one sent at 8 moves, then at 6 after a take-back. Replaying those two copies under the old rule kept the stale 8-move copy; the new rule kept the 6.
- **Not changed (the user's wording):** the About note says "Only the moves, which agent and stage you played, your color and the result are kept". It already left out the hints, and now also leaves out take-backs and hidden legal moves. Flagged for the user.

**Built Dec 3: UI fixes** *(the user's list of seven; their choices on items 1 and 5 marked)*.
- **1. The ☰ button covered the score on phones** *(the user chose "hide over the game")*. It also covered the board's h1 square when scrolled a little further. Now it fades out while it's over any part of the game (`.play-board`: scores, board, status, Undo/Pass), with an 8 px margin, and comes back once the game is scrolled clear of it. It never steps aside while the menu is open, since it's the close button then. That only happens where the two can meet: phones and small tablets. On desktop the game never reaches the button. The test is `overlaps` in `ui/nav.ts`, run on scroll, resize and a `ResizeObserver` on the body (the game appears once the agents load).
  - **Rejected:** hide-on-scroll-down, since scrolling back up from the controls to the board (a common way back) would bring it back over the score; and squeezing the score bar, which doesn't protect h1 and only just fits at 360 px.
- **2. A tap outside the open menu closes it, on phones and desktop** *(the user asked my view on desktop; recommended and built)*. It's the usual behaviour for a slide-in panel, and closing on desktop too keeps the two consistent. A clear layer (`.menu-backdrop`) under the menu, over everything else, takes the click. So a tap meant to close the menu can't also play a square or press a button. Scrolling over it still scrolls the page. A listener on the layer itself, not the document, since iPhones don't send document-level clicks for taps on non-clickable things. The portfolio's menu doesn't do this; porting it there is the user's call.
- **3. The illegal-move notice now clears on a tap elsewhere.** Any click or tap that isn't on a square taking one (`.board .open`) clears both a move preview and the "You can't play a1" notice, and so does Escape. The status line goes back to "{name} played {move}. Your move." Another illegal square replaces the notice, and a legal one plays as before. It uses `pointerup` on the document, for the iPhone reason above; the board's click handlers no longer call `preventDefault`.
- **4. New game from the bottom of the controls scrolls back to the game** when its top is off-screen: above on a phone, or scrolled past on a short laptop. It lands 1 rem below the window's top (`scroll-margin-top`), and on a phone the ☰ button steps aside there. With the game on screen it doesn't move. Only the New game button does this. Changing agent, version, stage or colour also starts a new game, but those are set together, so jumping away after each would get in the way.
- **5. Desktop: the status line and Undo/Pass/Play again moved beside the board** *(the user chose "status + buttons left" over buttons only)*. Measured after jumping to Play, before the change: the buttons ended at 946 px. They were below the fold on 1366×768 (657 px window) and 1440×900 (789), and so was the status line, including the illegal-move notice and "you must pass". On a 14-inch MacBook Pro (860) it was cut in half. Now, at 1200 px and wider:
  - **Layout:** a 12 rem column at the board's left, level with its top, right-aligned to hug the board. The three columns (status, board, controls) take 1,124 px, using the container's side padding (`.play` margin −3 rem).
  - **The buttons stay put:** the status reserves three lines, so the agent's move, the notice and "you must pass" all fit, and Undo doesn't move when tapped several times in a row. Only the four-line preview message pushes them down a line.
  - **Result:** status and buttons end at 401 px after the jump on every size measured, from 1200×657 to 1920×960, with no sideways scroll. The board's bottom row is still below the fold at 657 and 789 px.
  - **Narrower screens and phones are unchanged** (the user: "I think its position on mobile works").
- **7. No double-tap zoom on iPhone** when tapping Undo quickly, or anywhere in the game. `touch-action: manipulation` on `.play`, buttons, the menu and the ⌃ button stops double-tap zoom and keeps pinch zoom. The About and Nerd text still double-tap zooms. This can't be emulated in Chrome. Worth a check on the user's iPhone.
- **6. Phones in landscape:** not built. The user is holding off; see the open item below.
- **Checked:** web 53 tests (1 new, for `overlaps`); typecheck and build pass. In headless Chrome (puppeteer, touch emulated for the phone), all 66 checks passed:
  - **Menu, desktop and 390 px phone:** an outside tap closes it without playing a square or moving the page; scrolling under the open menu works and doesn't close it.
  - **☰ button:** steps aside over the scores and board rows, and a tap there reaches the game; it's shown over the heading and the controls, and all the way down the page at 1366, 1024 and 900 px.
  - **The notice:** clears on a tap on a disc, the status line, the scores, or Escape, both at the start ("Your move.") and mid-game ("Nash played c5. Your move."). A swipe that scrolls leaves it. A preview cancels on a tap elsewhere and plays on a second tap.
  - **New game:** scrolls back from 878 px below on a phone, and on 1366×657 and 1440×789; no scroll with the game on screen.
  - **Desktop layout:** at seven sizes; below 1200 px, unchanged.
  - **No zoom:** `touch-action` on the game and menu but not the About text.
- **Not changed (the user's wording):** the preview message still says "Click d3 again", on phones too.

**Still open:**
- **Phones in landscape, and the foldable iPhone open** *(Dec 3, the user's item 6; they asked whether a fix would also help a family member's foldable iPhone)*.
  - **On hold (Dec 3, the user):** they'll first ask that family member, a regular visitor with a foldable, how the site looks on it, open and closed, and what they'd expect it to look like if it changed. Their answer shapes the layout below; nothing is built until then.
  - **Why they're the same problem:** both are short, wide windows, under the 900 px two-column breakpoint, so they get the phone layout with a 560 px board:
    - **Landscape phone, ~844×340:** the board is cut off, and the status and buttons are below the fold.
    - **Foldable open, ~890×530 in Safari:** the same. Its CSS size is from unofficial sources, about 890×626 open and 466×678 closed. Safari's bars take ~100 px.
    - **Foldable closed, ~466 wide:** an ordinary portrait phone. The board fits, but the buttons are below the fold, as on other phones.
  - **The fix, if it goes ahead:** for short screens (height under ~650 px and wider than tall), fit the board to the window's height (~300–450 px) with the scores, status and buttons beside it, and the controls below or beside.
  - **Measuring:** `getBoundingClientRect` at 844×340, 890×530, 890×610, 626×800 and 466×590 in headless Chrome, after jumping to Play. A real foldable's window size, from the visitor or `innerWidth`/`innerHeight` on the device, would settle the sizes.
- **The site text (the user's, later):** About text for the fine-tuned version, and a check that the recording notice still fits. The agents' new display names, **August** (A) and **Nash** (N), have been on the site since Dec 1, along with the labelling plan for the fine-tuned versions (§5.1 item 4). Change the labels, not the ids:
  - the labels are `AGENT_LABELS` in `src/othello_rl/export.py` and the About text in `web/index.html`;
  - the ids `a` and `n` are in every stored game record, so renaming them would split the data.
  - *(Dec 3, the user asked whether "August" reads as male.)* It mostly does in the US. SSA 2025: #81 for boys (3,958), about #962 for girls (268), roughly 94% boys. The name also comes from Antoine Augustin Cournot. The site's "she" carries the cue. **Augusta**, the traditional feminine form, would keep the Cournot nod. It would only change the display label and site text, not the id. The user's call; no change made.
- **A possible later change to the held-out test: test first, then train** *(Dec 3, offered; the user kept the 10% hold-out "for now" and asked for this to be noted as an option)*.
  - **Today:** 1 game in 10 is held out, by id hash, for good. The set grows as games arrive, and every night all copies are measured on all of it. That costs training about 10% of the losses: 5 of 40 on Dec 3.
  - **The option:** at the start of each night, before training, score the copies' current weights (last night's) on the games that arrived since the last night. The copies have never seen those games. Then train on everything. Each game is a test game exactly once and then training data, so no loss is withheld.
  - **Its gains:** training gets every game. The repeat rate, pooled over nights, rests on every loss to the trained agents (38 by Dec 3) instead of the ~10% held out. Past nights can be scored after the fact, because every night's checkpoint is kept and the later games are unseen by it.
  - **Its costs:** a one-night lag, since the report scores last night's weights. Each night's test games also differ, so results are read pooled across nights.
  - **One condition:** the repeat rate would count only games the original's weights played. After a publish, the Learning version could be exactly last night's weights, and its repeat rate on its own games would be a trivial 100%.
  - **Switching:** drop `is_holdout` from training, add a pre-training scoring step in `nightly.py` or `run_night`, and record which nights scored which games.

**How wipeout games teach (the user's question, Dec 1).**
- **The reward is only win/draw/loss,** so a 29–0 loss is simply a loss. What makes wipeouts useful is that they end early, with an exact −1, in lines where the agent thought it was fine.
- **N learns from both sides of each visitor game:** the visitor's finishing moves get values near +1, and through bootstrapping, the agent's earlier moves that led there drop toward −1.
- **The same learning makes the agent avoid the line.** So self-play won't walk back into those positions, and the agent won't generate many wipeout transitions of its own. A few may come from ε exploration.
- **So the knowledge lives in the visitor buffer, which is why it never evicts.** If those games left the buffer, nothing would keep reminding the agent why it avoids the line. A rare line it never revisits could be forgotten: this project's own forgetting question (H2, D1), one level up.

---

## 6. Timeline

Hours are estimates: ≈ 65 h through Dec 10 and ≈ 15–20 h for Dec 11–17. The gated 8×8 add-on adds ≈ 4–6 h if both gates pass: measuring, launching, F9, and the demo export. Every day M1 lands early is a day of 8×8 compute; finishing off-critical-path work early does not buy any.

### Week 1 — Foundations and 4×4 (Nov 18–25)

**Wed Nov 18** (~3 h)
- [x] Ask the instructor about presentation length/format and report length/format (§11).
- [x] Create repo and environment (`torch numpy pytest pyyaml matplotlib scipy`), set up the §4.1 layout.
- [x] Engine: bitboards, move generation, flips. *(done Nov 19)*

**Thu Nov 19** (~3 h)
- [x] Engine: passes, terminal, scoring, `to_planes`, D4 transforms.
- [x] Engine tests (§4.2), all passing. 8×8 perft matches Egaroucid's published table through depth 9.
- [x] 8×8 groundwork (D9): `configs/8x8.yaml`, 8×8 positional weights, 8×8 opening-bank defaults, `make pilot-8x8` / `sweep-8x8`, `DEVICE=` for the sweep targets.

**Fri Nov 20** (~3–4 h)
- [x] Random / greedy / positional players + network-player wrapper. *(done Nov 23)*
- [x] Batched game runner (any two players, many games at once). *(done Nov 23)*
- [x] Eval harness: opening banks, both colors, score + Wilson CI. Sanity-check opponent strengths. *(done Nov 23; banks revised, §4.7; results in §4.3)*

**Sat Nov 21** (~3 h)
- [x] 4×4 full solver, π\*, eval set, and chance accuracy; check the start-position value. *(done Nov 23; White wins 3–11, matches published, §4.4)*

**Mon Nov 23** (~4–5 h)
- [x] DQN core: network, replay buffer, Double-DQN loss with a `target: negamax | env` switch, masking, symmetry at sample time. Use `cfg.device` throughout so runs can use `cuda` or `mps`. *(done Nov 23. Head ReLU removed, §4.5. Smoke test: offline negamax on 5,000 random 4×4 games reached 79% optimal-move accuracy (chance 49%) after 8,000 steps, ~1 min on `mps`.)*
- [x] A-mode environment step (opponent replies + auto-passes). *(done Nov 23: `selfplay.cut_transitions`, both modes)*
- [x] Target unit tests for both modes (§4.5). *(done Nov 23; exact-value checks, §4.5)*

**Tue Nov 24** (~4–5 h)
- [x] Debugging ladder rungs 1–3 on 4×4 (§4.6), with JSONL logging. *(done Nov 24; results in §4.6)*
- [x] N must show Q correlating with solver values. Both must show accuracy clearly above chance and ≥ 90% vs random. Run E0 if stuck. *(Nov 24: passed on the positions the nets actually play, 98–99% accuracy and Q corr 0.82–0.87. Whole-set accuracy is 73–75% vs 49.4% chance. "≥ 90% vs random" was revised: π\* itself scores 77.8% on the 4×4 bank and 88.1% from the start, §4.6. E0 not needed: the nets fit what they visit, and the shortfall is coverage.)*
- [x] Measure throughput on laptop (CPU and `mps`) and server, for 6×6 and 8×8; fix the 6×6 budget and whether 12 runs fit (§4.8 fallback). *(Done Nov 24, §4.8. The laptop GPU runs a 6×6 run in 1.5 h, and 4 runs share it at ~2× the throughput of one. The server, 2 ARM cores with no GPU, would take 50 h per 6×6 run, so every experiment runs on the laptop GPU at `transitions_per_grad_step: 16`, with no fallback. 6×6 pilot budget: 400k games; E2's budget is set Nov 30 from the pilot curves.)*
- [x] **8×8 gate 1** (§4.8): set the 8×8 game budget, or drop 8×8. *(Passed Nov 24. `games: 1000000` (~18.4 h alone on the laptop GPU), `replay_capacity: 6000000`, `eval_every: 20000`. The laptop GPU is hardware E2 doesn't need outside E2's own window: P8 shares it with the 6×6 pilots, and E6 starts after E2 finishes.)*

**Wed Nov 25** (~4 h) — **M1**
- [x] Opponent pool, checkpointing, YAML configs, run directories with commit hash. *(Done Nov 24, a day early: checkpointing, configs and run directories with `train.py`, then `pool.PoolSampler`. Ladder rung 4 passed, §4.6. E1 and the pilots are ready to launch.)*
- [x] Launch **E1** (4×4 2×2, 20 runs): `caffeinate -i make sweep-4x4` in `tmux`, four at a time on the laptop GPU, ~30 min. *(Done Nov 24, a day early: 20/20 in 26 min. Results in §4.8: N > A clearly, pool ≈ naive, and accuracy peaks at ~10k games before declining.)*
- [x] Launch **6×6 pilots** (4 runs, 400k games) ~~on the server before leaving for the holiday~~ on the laptop GPU after E1: `caffeinate -i make pilot-6x6` (*Nov 24: the server is too slow, §4.8. The user is home for the holiday, and the laptop can run day and night*). ~6–7 h sharing the GPU with P8. *(Nov 24: the first launch died at start-up, because `configs/6x6.yaml` named `data/endgame6.jsonl`, which isn't built until Nov 30, and `evaluate.endgame_accuracy` is still a stub. `endgame_set` was set to `null`, then restored the same night once the set and the metric existed (§4.4). `tests/test_infra.py::test_shipped_configs_can_start_a_run` checks every shipped config's data files and metrics, and a 1k-game 6×6 run passed. P8 was unaffected.)*
- [x] If gate 1 passed (it did, Nov 24): launch the **8×8 pilot** P8 (1M games) ~~on hardware the 6×6 pilots don't use~~ on the laptop GPU alongside the 6×6 pilots: `caffeinate -i make pilot-8x8` in a second `tmux` window (*Nov 24: there is no second GPU, and the pilots aren't E2, so sharing is fine*). ~1 day.
- [ ] *(optional)* On the server: E7's 4×4 half. Do it after `git pull` of the code E1 ran, so both use the same code. Run `.venv/bin/python scripts/build_data.py solve4x4`, then `nice -n 10 make sweep-4x4-old JOBS=1` in `tmux`. That's one run at a time so the sites keep a core, roughly 1½ days (estimate; check with `scripts/throughput.py --config configs/4x4.yaml` first).

**Thu Nov 26 – Sat Nov 28** — Thanksgiving (optional ~2 h Sat)
- [x] *(optional)* Start the 6×6 endgame solver or the TS engine port. Both are off the training critical path. *(Endgame solver done Nov 24, §4.4.)*
  - *Nov 24: both pilots launched that evening, a day early (P8 at 03:46 UTC, the 6×6 relaunch at 04:48 UTC Nov 25), at commit 243a6cd. Pace: 6×6 ~9 min per 10k games (~6 h per run); P8 ~20 min per 20k games while alone.*
- [x] Glance at pilot logs (6×6 and P8); don't change training code. *(Nov 25: both pilots finished early, so the Nov 30 review happened the same day.)*

### Week 2 — 6×6 experiments and demo (Nov 30 – Dec 5)

**Mon Nov 30** (~4 h)
- [x] ~~**Sign up for a Thu Dec 3 presentation slot.** The instructor asked for it, and it confirms you've seen the change. Check the slot's length: §8 assumes ~15 minutes.~~ *(Superseded Dec 1: the presentation moved to Wed Dec 16. Its slot length is checked on Dec 2.)*
- [x] Review E1 and the pilots. If 6×6 isn't learning, change at most 2 shared knobs (lr, budget, ε schedule), the same for all four conditions. *(Done Nov 25. All four 6×6 pilots learned: 0.88–0.92 vs positional, 0.82–0.85 endgame accuracy, with no decline. No knobs changed.)*
- [x] Set E2's budget from the pilot curves: 200k if they've plateaued by then, up to 400k if still rising. Rescale `replay_capacity` and `eval_every` with it (§4.5 budget rule). *(Nov 25: **400k**, so nothing to rescale. The pilots plateaued by ~100k, so the rule says 200k. But it was written to save compute, and the GPU would otherwise sit idle until Dec 1. 400k is the exact config the pilots validated, with no decline out to 400k. A 200k run would compress the ε schedule and the buffer, so the pilots would only approximate it.)*
- [x] ~~*(Before the Dec 1 code freeze, optional)* Smooth progress bars: have `train.py` overwrite a one-line `progress.json` in the run directory every round (games, wall time). `scripts/watch.py` then reads it when present, so bars move every round instead of only at eval points. The run's results don't change.~~ *(Noted Nov 25, when the watcher was built. Dropped the same night: training code is frozen from E2's launch, because the sweep starts later batches as new processes that load whatever code is on disk. The bars move at eval points: every ~10 min per 6×6 run, less often for 8×8.)*
- [x] **8×8 gate 2** (§4.8): go/no-go on E6. If go, set E6's budget (≤ 1M) from P8's curve and rescale likewise. *(Passed Nov 25. E6 runs **1M games**, P8's config unchanged, because P8's score vs greedy was still falling at 1M, the dynamic the pool run should be compared on. **2 seeds per condition.** A-naive seed 0 is P8 itself: same config, seed and training code (the training modules are unchanged since P8's commit 4d458d1). Since runs are deterministic per seed, rerunning it would reproduce P8. `make sweep-8x8` copies P8 into `runs/e6-8x8/env-naive/seed0` and trains the other three.)*
- [x] 6×6 endgame solver + 500-position test set, cached. Then set `endgame_set: data/endgame6.jsonl` in `configs/6x6.yaml` again (before E2), and backfill the pilots' endgame accuracy from their checkpoints. *(Done Nov 24, §4.4, and `endgame_set` restored. Pilots backfilled Nov 25 with `scripts/backfill.py` into each run's `backfill.jsonl`, §4.1. A test shows the backfill reproduces training's logged values exactly. On the pilots' real checkpoints, CPU and GPU agree on 163 of 164, and the other differs by one position.)*

- [x] **E9:** the engine match (§4.8 E9 plan). Port and parity check, harness, run, write-up. *(Done Dec 4: every part of the plan is run and written up in §4.8.)* *(Planned Nov 30; to run later Nov 30 or after. Port and parity check done Nov 30: `src/othello_rl/lievaart.py`, `make lievaart-check`. Harness, run and write-up to go, after the Dec 3 talk: E9 isn't needed for it. Dec 1: now Dec 2–5, which leaves room before the Dec 12 slide cutoff.)*

**Tue Dec 1** (~4 h) — **M2: experiment code freeze**
- [ ] ~~**Draft the deck** from the rewritten §8 outline *(moved up from Dec 7, Nov 30)*.~~ *(Moved to Thu Dec 10, Dec 1. The notes below go with it.)*
  - Concept slides come first, since they're what's graded (parts 2–6).
  - Results use figures that already exist: F3 (`figures/e1-4x4/`, `figures/e2-6x6/`), F1, F2, F9 (`figures/e6-8x8/f2_scores.pdf`), and E8's Q1 (`tables/e6-8x8/e8_tests.txt`).
  - New diagrams needed: the agent–environment loop for Othello, a DQN update, the two views (A vs N), and naive vs pool.
- [x] **E2+ analysis at 5 seeds** *(added Dec 1)*: `make crossplay`, `make regret`, `make figures` with `EXPS=e2-6x6` (run Dec 1). Then update §4.8's E2, E3 and E5 results with the 5-seed numbers, keeping the 3-seed ones, and §8 part 7's 6×6 line. *(Done Dec 1. H1 is still null, with pool leaning ahead by under a point. N vs A from the start replicated on the new seeds (p = 2/70). The A-pool self-history regret edge didn't replicate. E2's figures and T1 now show 5 seeds.)*
- [x] Launch **E2** (6×6 2×2, 12 runs, endgame accuracy in eval): `caffeinate -i make sweep-6x6` on the laptop GPU, four at a time in three batches, ~8½ h at 200k or ~16½ h at 400k. *(Pulled forward to Nov 25, 400k, chained with E6: `caffeinate -i sh -c 'make sweep-6x6 && make sweep-8x8'`. Commit first, so every `meta.json` records a clean commit. A CPU smoke run of E2's config, negamax-pool with the live endgame eval, passed that night. **Done Nov 26:** launched 01:42, finished 20:37, 12/12 runs clean at 6b040df. Results in §4.8.)*
- [x] If gate 2 passed: launch **E6** (8×8 A pair) ~~on hardware E2 doesn't use~~ on the laptop GPU once E2 has finished (`make sweep-8x8`), on Dec 2 at the latest. *(Nov 25: runs straight after E2 in the same chain. Three new runs: A-naive seed 1, A-pool seeds 0 and 1. A CPU smoke run of 8×8 A-pool, the one 8×8 path P8 didn't exercise, passed. Started Nov 26 20:37, straight after E2.)*
- [x] *(If time)* **E2+**: `make sweep-6x6-extra` once E6 has finished (8 runs, ~13 h on the GPU). Follow §4.8's rules: run both seeds, analyse once at 5 seeds, then regenerate E2's figures and T1. *(Done Dec 1: 8/8 clean in 12 h 18 m, §4.8.)*
- [x] Analysis scripts: seed-band curves, §4.7 summary numbers, Spearman ρ, H4 gap. *(Done Nov 24, §4.9: F1, F2, F3, F5, T1. E1's F1, F3 and T1 are in `figures/e1-4x4/` and `tables/e1-4x4/`.)*
- [x] Cross-play script; run E3 on 4×4. *(Nov 27: both kinds of round robin, within and across runs (§4.7). **Done Nov 27 on 4×4 and 6×6** (§4.8 E3 results); 8×8 within runs done Nov 28 for E6; the across matrix waits for E8.)*

**Wed Dec 2** (~4–5 h)
- [ ] ~~**Finish the deck, with a full timed rehearsal and a cut to time,** then a second rehearsal *(moved up from Dec 8–9, Nov 30)*.~~ *(Moved to Dec 11–15, Dec 1.)*
- [ ] ~~**Decide how the demo appears:** live from the laptop (`make web-dev`), the deployed site if it's up by then, or the backup video.~~ *(Moved to Dec 15, Dec 1.)*
- [ ] ~~**Record the 60–90 s backup video** *(moved up from Dec 5)*.~~ *(Moved to Dec 12, Dec 1.)*
- [x] **Confirm the Dec 16 slot and its length** *(added Dec 1)*. §8 assumes ~15 minutes. *(Dec 14, the user: 12 minutes plus 3 for questions.)*
- [x] **E9:** start the harness (`scripts/engine_match.py`, §4.8 E9 plan). Settle decision #2 first: whether to include the 8-run comparison at level 3. *(Harness built Dec 2 for the main result. Decision #2 settled Dec 4 by the user: include it, and the "if time" levels 4–5 as well, after the first report.)*
- [x] `regret.py`: self-history + held-out references; true regret with π\* on 4×4. Run E5 on 4×4. *(Nov 27: the module is done and tested, and the 6×6 position set is built (§4.7). Nov 28: the E5 runner (`make regret`) is done and tested, and E5 is done on E1 and E2 (§4.8 E5 results). F7/F8 are next.)*
- [x] Finalize the 4×4 versions of F1, F3, F7, F8, and T1. *(Nov 30: before the talk, only the ones the deck uses. The rest moves to report week. Dec 1: all of them by Sat Dec 5, ahead of the report draft.)* *(Done Dec 4.)*
  - **Redrawn with the current code** (`make figures EXPS=e1-4x4`; the PDFs dated from Nov 28). Each was checked against its §4.9 row. Their numbers are unchanged: F8, `f4_finals` and the T1 values came out the same.
  - **Two fixes, which apply to every board:**
    - **F7's heatmap** had two x ticks and colour-bar ticks like 0.375 and 0.875. It now has a tick every 5 discs on 4×4 and every 10 on 6×6, and round colour-bar ticks (0, 0.25, 0.5, 0.75 on 4×4; 0, 0.5, 1, 1.5 on 6×6). The 6×6 F7 was redrawn too.
    - **T1's notes** said "5 seed(s)"; they now say "5 seeds". All three boards' T1 tables were redrawn, with that word the only change.
  - **The site isn't affected:** its F1 SVG already matched the current code. Only the F7 SVGs differ, and the site doesn't show F7. `make web-figures` would refresh them.

**Thu Dec 3** — ~~**Presentation** *(moved up from Dec 10, Nov 30)*~~ *(moved to Wed Dec 16, Dec 1)*
- [ ] ~~Present. Note the questions you get, for the report's discussion section.~~ *(Moved to Dec 16.)*
- [x] **E9:** run the matches and write up the results in §4.8 *(Dec 3–5, Dec 1)*. *(Done Dec 4: the main result (Dec 2), the 8-run comparison, the original program and levels 4–5, all in §4.8.)*
- [x] Web: scaffold Vite + TS, port the engine, engine parity test passing. *(Nov 28, §5.4)*
- [x] `export.py`: ONNX + Q fixtures; model parity passing (use pilot checkpoints for now). *(Nov 28, from E6's A-naive seed 0, which is P8. `web/public/` holds that export until the Dec 4 pick, §5.3.)*
- [x] Play view: board, color choice, snapshot picker, pass handling (the visitor presses Pass themselves; agent passes are announced, §5.1), game over, Q overlay. Take the board size from `manifest.json` so 8×8 needs no UI changes. *(Nov 28, styled after johnnygoodlad.dev, §5.2. Nov 29: the overlay shows ranks, not win chances, §5.1.)*
- [x] **Cut rule:** if play isn't working by tonight, "Watch it learn" moves to Dec 11–16 and the talk uses a static F3. *(Not needed: play has worked since Nov 28.)*

**Fri Dec 4** (~4–5 h)
- [x] E2 done: 6×6 F2, F4, F5, T1; run E5 on 6×6 → F7. *(Nov 27: F2, F5 and T1 drawn from the finished runs. F4 drawn Nov 27 too, with the start-position row; T1 split in two the same day. F7 drawn Nov 28 from E5. Checked Dec 4: all 20 runs reached 400k games and have `regret.npz`; the 8 figures in `figures/e2-6x6/` and the 3 T1 tables in `tables/e2-6x6/` exist and are committed.)*
- [x] If E6 finished: F9 (the F2/F3 code pointed at `e6-8x8`), plus E6's round robins. *(Nov 28: F9 waits for E8, so it doesn't show E8's partial curves. Then it's `make figures EXPS=e6-8x8`, after `make crossplay` and `make e8-tests`; see the E8 plan's mechanics. **Done Nov 30**, with E8's tests: §4.8 E8 results.)*
- [ ] Pick the demo board size (6×6 or 8×8), snapshots, and teaching positions (§5.3); export final ONNX + `manifest/curves/heatmaps.json`. *(Nov 28: 8×8 passes the size rule already, at 0.88–0.90 vs positional. Nov 29: snapshot bars raised, the overlay shows ranks, and the demo gets an A/N picker with each target's strongest run, §5.1, §5.3. After E8's tests (Nov 30: the rule picks env-pool/seed0 and negamax-naive/seed1, §4.8 E8 results): ~~pick the two runs, rerun the tie check (`scripts/rank_ties.py`, then delete it), export both, build the picker, and rewrite the About text from the 8×8 calibration (§5.3)~~ *(all done Nov 30, §5.2)*. Still open: teaching positions.)*

- [x] **E10** *(added Dec 4, built and run Dec 4)*: the agents against perfect play (§4.8 E10 notes). `make perfect-play` (~90 s), then `make figures EXPS=e6-8x8` for F11 and F12. Results written up in §4.8.
- [ ] **E10 on a slide / in the report:** the user's call; the slide cutoff is Dec 12.
- [x] **E10's endgame grading** *(added and run Dec 14, the user's request)*: `make endgame-grading` (needs `make edax`; ~4 min with Edax's values cached), then `make figures EXPS=e6-8x8` for F14. Results in §4.8 E10.
- [ ] **The endgame grading (F14) on a slide / in the report:** the user's call. *(Dec 14: on slide 10 of the deck, §8. The report is still the user's call.)*
- [x] **E9's level 3 across training** *(added and run Dec 14, the user's request)*: `make lievaart-curve` (~1 h 48 min at 6 jobs, sharing the CPU), then `make figures EXPS=e6-8x8` for F13. Results in §4.8 E9.
- [ ] **The level-3 curve (F13) on a slide / in the report:** the user's call.
- [x] **E11 (Edax):** planned Dec 4; built and the ladder run Dec 14, on the user's go-ahead (§4.8 E11). `make edax`, then `make edax-ladder`.
- [ ] **E11 on a slide / in the report:** the user's call.

**Sat Dec 5** (~3–4 h) — **M3**
- [ ] Deploy the play view to GitHub Pages under your domain; link it from the portfolio. *(Nov 30: no longer needed for the talk. It's public, so the timing is the user's call. Pulled forward Nov 30: Pages, DNS and HTTPS were already set up, and auto-deploy is on, so the next push deploys it. The portfolio link is still to do, §5.5.)*
- [ ] "Watch it learn" view if time allows (otherwise Dec 11–16). *(Dec 1: optional. If it isn't done by Dec 5, it's future work, so it doesn't compete with the report.)*
- [ ] Test desktop + phone; ~~record the backup video~~ *(moved to Dec 2; Dec 1: then to Dec 12)*.
- [ ] Teaching positions (§5.3), if time *(Dec 1: same rule as "Watch it learn")*.

**Sun Dec 6** *(added Dec 5)*
- [ ] Build the values sub-toggle under the ranks overlay (§5.1 item 2, "Planned Dec 5"). It's the user's request and a small web change, so it doesn't fall under the Dec 6 drop rule for optional work.

### Week 3 — ~~Presentation~~ Report draft and deck (Dec 7–12)

*Revised Nov 30: the talk moved to Dec 3, and these days were freed for E9, the demo and an early report start. Revised Dec 1: the talk moved to Wed Dec 16, so this week drafts the report, then builds the deck from it (the Dec 1 note under the milestones).*

- [ ] **Mon Dec 7:** Report outline (§9); Formulation, Method and Setup (adapt §3–4 of this spec). Draw the diagrams once, for the report and the deck: the agent–environment loop, a DQN update, A vs N, naive vs pool.
- [ ] **Tue Dec 8:** Results with figures and captions (E2 at 5 seeds, E3, E5, E6/E8, E9 if done).
- [ ] **Wed Dec 9:** Intro, related work (MADRID, TiZero, AlphaGo/AlphaZero opponent handling), discussion, limitations and future work (lookahead goes here, §5.1; the margin bonus too, §9 "The reward"). That makes a full draft.
- [ ] **Thu Dec 10:** Draft the deck from §8 and the report: concept slides first (parts 2–6), then results.
- [ ] **Fri Dec 11:** Finish the deck; first full timed rehearsal and a cut to time.
- [ ] **Sat Dec 12 — M4:** Slide cutoff for results. Record the 60–90 s backup video, and put a QR code to the demo on the last slide. Report appendix (hyperparameters, engine/solver validation, demo link, F9).

~~**Mon Dec 7:** draft the deck. **Tue Dec 8:** finish it, timed rehearsal. **Wed Dec 9:** second rehearsal, QR code, backup video. **Thu Dec 10:** present.~~

### Week 4 — Rehearse, present, submit (Dec 14–17)

*Revised Dec 1. The old report-week plan (Dec 11–17) moved into week 3 above; it's in git history.*

- [ ] **Mon Dec 14:** Report cutoff for results. Revise the report draft. Second timed rehearsal.
- [ ] **Tue Dec 15:** Proofread the report; repo README. Final rehearsal. Decide how the demo appears: the live site, `make web-dev` as a fallback, or the backup video. Test the site on desktop and phone. *(Dec 14, the user: a recording, with the audience invited to play the site on their own. The deck has a placeholder for it, §8.)*
- [ ] **Wed Dec 16 — Presentation.** Note the questions you get, for the report's discussion section.
- [ ] **Thu Dec 17:** Fold in the talk's questions (a few sentences in the discussion), a last proofread, link the report from the demo's About page, and submit.

No new experiments in report week. Extra seeds may run in the background if they finish by Dec 14. The same cutoff applies to E6. *(Dec 1: no training runs are planned. E2+ was the last, so the GPU is free.)*

---

## 7. Risks and cut rules

| Risk | Early signal | Response |
|---|---|---|
| Sign/pass bug in N targets | 4×4 Q doesn't correlate with solver values | Target unit tests; debugging ladder; E0. If N still isn't right by Nov 25, launch the A runs anyway and finish N on Nov 30 (it's the contrast arm). *Ruled out Nov 24: rung 3 plays the minimax move on 98% of its own positions, Q corr 0.82 (§4.6)* |
| DQN instability | Loss spikes, Q saturates at ±1 | Lower lr, more frequent target updates, confirm grad clipping; never per condition |
| 6×6 too slow / 12 runs don't fit | Measured budget > 6 h/run or too few server cores (on CPU, gradient steps alone are ~11.6 h with both sides stored; §4.8) | Train on a GPU (`DEVICE=cuda`, or `mps` on the laptop), shrink the net to 32 channels, cut the game budget, use the §4.8 seed fallback |
| 8×8 too slow or not learning | Gate 1: > 24 h/run on spare hardware. Gate 2: P8 < 50% vs positional | Drop 8×8 to future work. Never delay E2, change code after M2, or borrow from Dec 7–9 for it *(now Dec 1–2, the deck days; Dec 1: now Dec 10–12)* |
| 6×6 not learning by Dec 1 | Pilot score vs positional < 50% | 4×4 becomes the main result; present 6×6 as preliminary |
| Pool ≈ naive everywhere | Overlapping seed bands in both rows | That's a result: lean on F3, F7, and the D1 framing (the replay buffer is already an implicit pool). In the A row, also note the D2 dilution: only ~25% of A-pool transitions face a past snapshot |
| Demo eats presentation time | Not playable by Dec 3 | Play view only for the talk; the rest moves to Dec 11–16. *Resolved: play has worked since Nov 28, and the talk only needs it as a bonus* |
| Server unavailable | — | Run on the laptop GPU (`mps`) overnight with a reduced 6×6 budget and the seed fallback. 8×8 is dropped, because E2 needs the laptop. *This happened (Nov 24): the server is 2 ARM cores with no GPU. The laptop GPU carries everything. A 6×6 run is 1.5 h alone or ~2.7 h with four sharing, so no budget cut was needed. 8×8 takes turns with E2 instead of being dropped (§4.8)* |

**Slip rule:** if any milestone slips by more than one day, apply the matching cut immediately rather than borrowing from the Dec 7–9 presentation days. *(Nov 30: the deck days are now Dec 1–2. Dec 1: the report and deck days are now Dec 7–12, and anything optional left on Dec 6 is dropped rather than carried into them: E9's write-up, "Watch it learn", teaching positions.)*

---

## 8. Presentation outline (12 minutes plus 3 for questions, Wed Dec 16)

*Settled Dec 14 with the user, replacing the Nov 30 outline (in git history).* The judging criterion is unchanged: teach the project, the topic and the RL foundations at its core. The talk keeps a 60/40 split between teaching (slides 1–6) and results plus the demo (slides 7–12). The user may shift time toward teaching after rehearsing. The deck is built as a `.pptx` by a script, in a folder outside this repository (the user's choice: it isn't for the repo's visitors). It was meant for Google Slides; on Dec 16 the user chose to present from PowerPoint, so the script stays the way to edit it and the deck is kept up to date with the nightly results. Each slide's speaker notes give its time and talking points. The main slides total 11:50 (11:45 before the Dec 16 reorder below).

1. **Title and hook (0:45).** An agent that only plays itself wins about half its games, however good it gets. So how do you know it's improving?
2. **Othello as an RL problem (1:00).** State, actions (with masking), the end-only reward (γ = 1), and transitions that depend on the opponent. The three boards.
3. **Q-learning to DQN (1:30).** The TD target, ε-greedy, off-policy. The conv net; the replay buffer, target network and Double DQN; masking and the 8 symmetries.
4. **Two ways to see the opponent (1:30).** A diagram of A vs N: which state s′ is, and the sign.
5. **Whom to play (1:00).** Naive vs pool, the AlphaGo/AlphaZero contrast, the 2×2 design, H1–H4.
6. **Measuring progress (1:10).** F3 (6×6), then what the project measures against instead. That includes 8×8 being weakly solved (Takizawa, 2023: perfect play draws), which gives a perfectly played game to test on, and Edax solving any endgame with ≤ 20 empties. Slides 8 and 9 build on it.
7. **The pool barely matters (0:45).** F2 (6×6); E1 and E2 numbers; the replay buffer as an implicit pool.
8. **The target matters (1:00).** F11; N beats A from the start on 6×6 and 8×8; the positional benchmark can't see it.
9. **Against perfect play (0:40).** F14 and E10's endgame grading.
10. **How strong (1:00).** F13 and the Edax ladder (E9, E11). The results end on "one more move of lookahead beats them", which leads into the demo and the takeaways' search at play time.

*Reordered Dec 16 (the user's request):* slide 8's F11 uses the perfect line, but the weak solution was only introduced on the perfect-play slide, then slide 10. It moved to slide 6, and the perfect-play and engine slides swapped, so the two solved-game slides sit together. The perfect-play slide glosses Lievaart as a "4-move search", since the engines now come after it.
11. **Demo (1:00).** A pre-recorded video, plus the site's URL and a QR code, so the audience can play on their own. One line says the agents keep learning from visitors' games.
    - *Video (Dec 16):* the user recorded three games against the original, final Nash on the site, playing Black. `presentation/make_demo_video.py` (outside the repo, with the deck) cuts two of them into `demos/demo.mp4`, 44.7 s. A corner label in each part says whether hints are on and the speed. The third recording (a heavy loss) isn't used.
      1. *Hints on* (1× for the opening, then 6×): the user played a move Nash ranked 1 on all 30 turns. 23 were his exact top move; 7 tied within the site's 0.02. So it's nearly Nash against himself. It was 29–29 with six moves left, and Nash (White) won 40–24. Nash rated the user's side +0.81 at move 49 and −0.56 at move 51.
      2. *No hints* (2×, then 1× for the last moves): the user won 23–0 in 19 moves, f5 d6 c7 f4 e3 f3 f2 e6 e7 d7 c3 f6 d8 c6 g7 c4 c5 g6 h6. Every one of Nash's moves was his top choice. His values climbed from −0.06 to +0.93, and his last move, g6 (+0.93), let Black take every disc with h6. 4 of his 7 legal moves there allowed a wipeout at once (g6, g4, b6, e2); e8, b3 and c8 didn't, so one move of lookahead would have avoided it. This isn't B2's line, which is against August and opens c4.
    - *How the moves were read:* from the videos, by matching each stable board to the engine's legal moves. All 19 and 60 moves replay to the final counts on screen. One previewed and cancelled move (g4, at 53 s in the hints game) was caught and dropped. Scratch scripts, not in the repo.
12. **Takeaways (0:30).** Future work is one line: search at play time, a margin tie-breaker, a larger 8×8 study. Then "Questions?" with the URL and QR code.

**Backup slides, for questions only:**
- **Visitor fine-tuning (§5.6, "Fine-tuning on visitor games"):** F13 and F14 with the nightly points. It's mentioned only briefly in the talk (the user, Dec 14).
- **The visitors' 9-move wipeout of August's night 8,** right after the visitor slide *(added Dec 15, the user's request; night 14's entry in §5.6)*: the position after c4 c3 c2 c5 c6 d6 e6, with the live agents' values for White's six moves.
- **The full Edax ladder.**
- **F1 (4×4).**
- **F4 and F7 (6×6):** forgetting and regret.
- **The reward:** why win/loss only, and the margin tie-breaker as future work.
- **Hyperparameters,** from the runs' configs.

## 9. Report outline

4–6 pages, single-column conference template (NeurIPS or ICLR style). Figures count toward the limit; references and the appendix don't. The limit is soft, but no padding: every paragraph has a purpose and figures stay modest (full width, ≤ 1.7 in tall). Working budget: ~2,600 words + ~1.3 pages of figures/tables ≈ 5.5 pages.

Abstract · 1 Introduction and question · 2 Background and related work (self-play, DQN, opponent pools, MADRID checkpoint regret) · 3 Formulation (MDP, both views, targets, passes; the reward and why, below) · 4 Method (network, Double DQN, symmetries, pool) · 5 Experimental setup (2×2, boards, seeds, budgets, opponents, solvers, metrics, regret) · 6 Results · 7 Discussion (what self-play metrics hide; when pools matter) · 8 Limitations and future work (a full 8×8 study with the N row and more seeds, prioritized pool sampling, search, MAP-Elites over positions, a margin bonus on the win/loss reward (below)). *Search* can name lookahead for the trained agent in one sentence, without the §5.1 numbers (the user, Nov 30) · 9 Conclusion · Appendix (hyperparameters and the Nov 24 settings change with E7/F10 if run, validation, demo link, 8×8 A pair if E6 ran)

**The reward, for §3 and §8 (Dec 7).** +1 for a win, 0 for a draw, −1 for a loss, at game end only, as set in the proposal (Nov 6).
- **Why (the user, Dec 7):** that's how the game works. A win is a win whether it's by 2 discs or 60, so the reward counts only the result. It isn't shaped: it's the same sparse end-of-game reward AlphaGo Zero and AlphaZero use, and it's exactly what every evaluation here scores.
- **Why not a disc-count reward:** it would make the agent care how much it wins by, which the game doesn't. Paid per move as the change in (mine − theirs), it adds up over a game to the final margin, so it's the same goal as scoring by margin, paid out early. Early in training that teaches grabbing discs now, the greedy opponent's strategy and a weak guide in Othello: a game in the Dec 4 notes was 19-33 down at move 48 and still won 44-20.
- **For §8, future work: a margin bonus, as a tie-breaker only.** The result would still decide the reward; the margin would only order outcomes the result can't separate.
  - **The problem it addresses:** win/loss values flatten at ±1 once a game looks decided. That's E9's exact Q ties at 1.0, and the user's "every move is a 1" late in lost games, where Nash rates every move −0.98 to −1.00 (§5.1, "Planned Dec 5"). With no preference among his moves, he stops trying to win by more or lose by less, which matters against a human who makes mistakes.
  - **The reward:** at game end, r = (z + λ · m / n²) / (1 + λ), with z the result (+1/0/−1), m the final disc margin from the mover's side (negative when the mover lost), n² the board's squares, and a small λ. z and the margin term are added, not multiplied, so they always have the same sign. At λ = 0.1 on 8×8: a win by 20 gets +0.94 and a win by 2 +0.91; a loss by 2 gets −0.91 and a loss by 20 −0.94; a draw gets 0. A loser's reward is always negative, any win outranks any draw or loss, and the two players' rewards are exact opposites, so the game stays zero-sum for the negamax target. (A product z · m would be wrong: a loss by 20 would give (−1)(−20) = +20.) Dividing by 1 + λ keeps r within ±1, which the net's tanh output needs. Every move before the end still gets 0.
  - **Keeping it a tie-breaker:** in expectation, the bonus still trades a little win probability for margin. One percentage point of win probability is worth 0.02 in z, and d discs are worth λd/n², so the agent gives up a point for 0.02 n²/λ discs: about 13 discs at λ = 0.1, and 64 (the whole board) at λ = 0.02. A small λ keeps that trade negligible. To rule it out entirely, the margin could instead be a second output, predicting the final margin, used only to order moves whose win/loss values are tied within a small tolerance. That keeps "a win is a win" exactly. KataGo adds a score term to its win/loss value in the same spirit.
  - **How to test it:** on 6×6, where E2's settings and evaluations already exist, rerun both targets with the bonus at one or two values of λ (or with the second output). Judge by win rate against positional and endgame accuracy, and count how often the final agent still separates its moves in decided positions. It would apply to all four conditions alike, so it doesn't bear on this project's comparison.
  - **Not run here:** whether it makes stronger agents is unknown. For the report it's a future-work paragraph, not a claim.

**Citation to settle before writing the validation appendix:** our 4×4 solve reproduces the published perfect-play result exactly, *White wins 3–11* (§4.4). So far that figure has only been seen in Wikipedia's *Computer Othello* article (via a mirror), which isn't a citable primary source. Check Takizawa (2023) below for a primary citation of the 4×4 (and 6×6) result. If it doesn't give one, follow that article's references. The 6×6 result (White wins 16–20) is credited to Joel Feinstein (1993, *British Othello Federation* newsletter).

## 10. References

- Samvelyan, Paglieri, Jiang, Parker-Holder, Rocktäschel. *Multi-Agent Diagnostics for Robustness via Illuminated Diversity* (MADRID). AAMAS 2024. arXiv:2401.13460. (Local PDF kept out of the repo.)
- Lin, Huang, Pearce, Chen, Tu. *TiZero: Mastering Multi-Agent Football with Curriculum Learning and Self-Play.* AAMAS 2023. (MADRID's ref. [29]; source of the checkpoints MADRID evaluates.)
- Takizawa. *Othello is Solved.* arXiv:2310.19387, 2023. https://arxiv.org/abs/2310.19387. *To check:* does it report the 4×4 (White wins 3–11) and 6×6 (White wins 16–20) results, and whom does it credit? (§9 note.)
- *Computer Othello* (Wikipedia; mirror: https://www.wikiwand.com/en/articles/Computer_Othello). Where the exact 4×4 score was found. A lead to primary sources only; don't cite it in the report.

## 11. Open items

- [x] Presentation: ~15 minutes *(Nov 30: confirm this still holds for the early Dec 3 slot. Dec 1: the talk is now Dec 16; confirm the length for that slot. Dec 14, the user: 12 minutes plus 3 for questions)*. Report: 4–6 pages in a single-column conference template (IEEE, NeurIPS, ICLR, or equivalent). Figures count toward the pages, references and the appendix don't; the limit is soft but no filler or oversized figures (Nov 19).
- [x] Server specs: CPU cores, GPU? These decide whether all 12 E2 runs fit and whether 8×8 can run beside them (Nov 24). *Run on the server: `nproc`, `nvidia-smi`, and `scripts/throughput.py` for 6×6 and 8×8 (CPU with `--torch-threads 1`, plus `--device cuda` if it has a GPU), with `--json`.* *Setup (Nov 24): the server is compute-only for this project. Clone it to `/srv/othello-rl` with a read-only deploy key (step 3 of the server's own project guide). Use a Python venv and `tmux`, with no compose stack, Caddy block, or database. Bring results back with `make sync SERVER=… SERVER_DIR=/srv/othello-rl`. Other sites share the machine, so leave cores free when setting `JOBS`.* *Specs (Nov 24): 2 ARM cores (Neoverse-N1), ~11 GB RAM, no NVIDIA GPU, Ubuntu 24.04, tests pass (205 passed, 2 skipped). A 6×6 run takes 50 h there, so everything heavy goes on the laptop GPU (§4.8).* A GPU matters for 6×6 too: on CPU, gradient steps alone take ~11.6 h per 6×6 run with both sides stored, about twice the 6 h/run limit (§4.8). Without enough GPU, use the `transitions_per_grad_step: 32` fallback.
- [x] Demo URL: `othello.johnnygoodlad.dev` (portfolio is a project site with a custom domain; §5.5).
- [x] Opponent transitions: the instructor asked for the opponent's moves to be included in training. D2 was revised on Nov 23 to store both sides' moves in all four conditions. `pool_p_latest` stays at 0.5, and the resulting A-pool dilution (~25% past-snapshot environment) goes in the report (D2).
- [x] Shared knobs before E1 (decide by Wed Nov 25; the same for all four conditions). The ladder (§4.6) found two things. (a) Naive self-play at ε = 0.05 covers only ~200 of 7,912 positions, so 4×4 accuracy plateaus at ~75%. (b) Value propagation is slow, with only ~11–23 target updates per 4×4 run. Options: keep the §4.5 settings, so coverage is part of the result, or change `eps_end` (e.g. 0.1) and/or `target_update_every` (e.g. 250), checked with one quick ladder rerun first. *Rerun done Nov 24 (§4.6): `target_update_every: 250` clearly speeds early learning. Both knobs together add +2–3 points of late accuracy on the self-play rungs. ε = 0.1 widens coverage only from ~2% to ~3%. Decided Nov 24: both adopted on all three boards (§4.5). The old settings stay available as E7 (§4.8) for a comparison in the report.*
