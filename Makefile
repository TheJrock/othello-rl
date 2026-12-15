# Every step of the project as one command (spec §4.1). `make help` lists them.
# The report's reproducibility appendix is this file.

PY ?= .venv/bin/python
JOBS ?= 4
# training device for the sweep targets: cpu | cuda | mps (8×8 needs a GPU, spec §4.8).
# Defaults to the Apple GPU on macOS (the laptop runs every experiment) and to cpu elsewhere.
DEVICE ?= $(shell [ "$$(uname -s)" = Darwin ] && echo mps || echo cpu)
SERVER ?=
SERVER_DIR ?= othello-rl
RUNS ?=
DEFAULT ?=
# `make nightly` (spec §5.6): hours of training per night, and where the visitor games come from
HOURS ?= 5
NIGHT_SERVER ?= oracle
CAFFEINATE := $(shell command -v caffeinate >/dev/null 2>&1 && echo caffeinate -i)

.PHONY: help setup test test-py test-web data ladder sweep-4x4 sweep-4x4-old replay-4x4 pilot-6x6 pilot-6x6-old sweep-6x6 sweep-6x6-extra pilot-8x8 sweep-8x8 sweep-8x8-negamax sync visitor-games nightly game-stats morning publish three-sets play-key play-keys revoke-key play-openings watch backfill crossplay regret e8-tests calibration engine-match engine-match-targets engine-match-original engine-match-deeper lievaart-curve edax edax-ladder endgame-grading perfect-play lievaart-check figures report demo web-figures web-dev

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

setup:  ## create .venv (Python 3.12) and install Python + web dependencies
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"
	cd web && npm install

test: test-py test-web  ## run all tests (stubs show up as "skipped: TODO ...")

test-py:
	$(PY) -m pytest

test-web:
	cd web && npm run typecheck && npm test

data:  ## build the fixed benchmarks in data/ (refuses to overwrite existing files)
	$(PY) scripts/build_data.py solve4x4
	$(PY) scripts/build_data.py openings --board 4
	$(PY) scripts/build_data.py openings --board 6
	$(PY) scripts/build_data.py openings --board 8
	$(PY) scripts/build_data.py endgame6
	$(PY) scripts/build_data.py regret-positions

# Current settings -> runs/ladder-tuned. runs/ladder holds the pre-Nov-24 baseline: never overwrite it.
LADDER_EXP ?= ladder-tuned

ladder:  ## debugging ladder rungs 1-4 on 4x4 + exact checks (spec §4.6). mps: ~20 min
	$(PY) -m othello_rl.train --config configs/4x4.yaml --exp $(LADDER_EXP) --target env --sampling random --device $(DEVICE)
	$(PY) -m othello_rl.train --config configs/4x4.yaml --exp $(LADDER_EXP) --target env --sampling naive --device $(DEVICE)
	$(PY) -m othello_rl.train --config configs/4x4.yaml --exp $(LADDER_EXP) --target negamax --sampling naive --device $(DEVICE)
	$(PY) -m othello_rl.train --config configs/4x4.yaml --exp $(LADDER_EXP) --target env --sampling pool --device $(DEVICE)
	$(PY) -m othello_rl.train --config configs/4x4.yaml --exp $(LADDER_EXP) --target negamax --sampling pool --device $(DEVICE)
	$(PY) scripts/ladder_check.py $(foreach c,env-random env-naive negamax-naive env-pool negamax-pool,runs/$(LADDER_EXP)/$(c)/seed0)

sweep-4x4:  ## E1: 4x4, 2x2 conditions x 5 seeds   (JOBS=8 to run 8 at once)
	$(PY) scripts/sweep.py --config configs/4x4.yaml --exp e1-4x4 --seeds 0 1 2 3 4 --jobs $(JOBS) -- --device $(DEVICE)

# E7 (Could, spec §4.8): the same code with the pre-Nov-24 settings, to compare learning against E1 / P
OLD_KNOBS = --eps-end 0.05 --target-update-every 1000

sweep-4x4-old:  ## E7: E1 with the pre-Nov-24 settings (eps_end 0.05, target_update_every 1000)
	$(PY) scripts/sweep.py --config configs/4x4.yaml --exp e7-4x4-old --seeds 0 1 2 3 4 --jobs $(JOBS) -- --device $(DEVICE) $(OLD_KNOBS)

# E4 (spec §4.8): replay buffer size. 400k transitions keeps all of a 4x4 run's ~370k (E1 keeps 100k)
replay-4x4:  ## E4: 4x4 naive runs whose buffer keeps every transition (vs E1's 100k)
	$(PY) scripts/sweep.py --config configs/4x4.yaml --exp check-replay400k --samplings naive --seeds 0 1 --jobs $(JOBS) -- --device $(DEVICE) --replay-capacity 400000

pilot-6x6:  ## P: 6x6, 2x2 conditions x 1 seed, 400k games (sets the E2 budget, spec §4.8)
	$(PY) scripts/sweep.py --config configs/6x6.yaml --exp pilot-6x6 --seeds 0 --jobs $(JOBS) -- --device $(DEVICE)

pilot-6x6-old:  ## E7: the 6x6 pilots with the pre-Nov-24 settings (only with spare compute)
	$(PY) scripts/sweep.py --config configs/6x6.yaml --exp e7-6x6-old --seeds 0 --jobs $(JOBS) -- --device $(DEVICE) $(OLD_KNOBS)

sweep-6x6:  ## E2: 6x6, 2x2 conditions x 3 seeds, 400k games (~19 h, 4 at a time)
	$(PY) scripts/sweep.py --config configs/6x6.yaml --exp e2-6x6 --seeds 0 1 2 --jobs $(JOBS) -- --device $(DEVICE)

# E2's extra seeds (decided Nov 27, spec §4.8) run from a checkout of E2's own commit (a git worktree),
# so their code is E2's by construction and their meta.json records that commit, whatever this tree has
# gained since (cross-play, regret, analysis). PYTHONPATH makes the checkout's src/ win over the editable
# install; a symlink sends its runs/ to this tree's runs/. Never run it while another sweep has the GPU.
E2_COMMIT := 6b040df
E2_TREE := $(CURDIR)/.worktrees/e2-$(E2_COMMIT)
sweep-6x6-extra:  ## E2 extension: seeds 3-4 on E2's exact code (commit 6b040df), 8 runs (~13 h, 4 at a time)
	@test -d $(E2_TREE) || git worktree add --detach $(E2_TREE) $(E2_COMMIT)
	@test -e $(E2_TREE)/runs || ln -s $(CURDIR)/runs $(E2_TREE)/runs
	cd $(E2_TREE) && PYTHONPATH=$(E2_TREE)/src $(abspath $(PY)) scripts/sweep.py --config configs/6x6.yaml --exp e2-6x6 --seeds 3 4 --jobs $(JOBS) -- --device $(DEVICE)

pilot-8x8:  ## P8: 8x8 env-naive, 1 seed, 1M games (gate 1 passed Nov 24, spec §4.8). Needs a GPU
	$(PY) scripts/sweep.py --config configs/8x8.yaml --exp pilot-8x8 --targets env --samplings naive --seeds 0 --jobs 1 -- --device $(DEVICE)

# E6's env-naive seed 0 is P8: same config, seed and training code (verified Nov 25), so rerunning it
# would reproduce P8. It's copied in when present, and the sweep skips any run that already has a log;
# without P8 (e.g. a fresh clone) the sweep trains it like the others.
sweep-8x8:  ## E6: 8x8 env-naive + env-pool, seeds 0-1, 1M games (gate 2 passed Nov 25). Needs DEVICE=mps or cuda
	@if [ ! -e runs/e6-8x8/env-naive/seed0 ] && [ -e runs/pilot-8x8/env-naive/seed0/log.jsonl ]; then \
		mkdir -p runs/e6-8x8/env-naive && cp -Rp runs/pilot-8x8/env-naive/seed0 runs/e6-8x8/env-naive/seed0 && \
		echo "copied P8 -> runs/e6-8x8/env-naive/seed0"; fi
	$(PY) scripts/sweep.py --config configs/8x8.yaml --exp e6-8x8 --targets env --seeds 0 1 --jobs $(JOBS) -- --device $(DEVICE)

# The 8x8 N pair (spec §4.8 E8, planned Nov 27): negamax-naive + negamax-pool, seeds 0-1, on the code
# E6's three new runs trained with (commit 6b040df, E2+'s worktree), into runs/e6-8x8 so the round
# robins and figures cover all eight runs. Launch only after E6 has finished: four runs share the GPU.
sweep-8x8-negamax:  ## E8: 8x8 negamax-naive + negamax-pool, seeds 0-1, 1M games, on E6's code (6b040df). After E6
	@test -d $(E2_TREE) || git worktree add --detach $(E2_TREE) $(E2_COMMIT)
	@test -e $(E2_TREE)/runs || ln -s $(CURDIR)/runs $(E2_TREE)/runs
	cd $(E2_TREE) && PYTHONPATH=$(E2_TREE)/src $(abspath $(PY)) scripts/sweep.py --config configs/8x8.yaml --exp e6-8x8 --targets negamax --seeds 0 1 --jobs $(JOBS) -- --device $(DEVICE)

sync:  ## copy runs/ back from the server: make sync SERVER=user@host
	@test -n "$(SERVER)" || (echo "usage: make sync SERVER=user@host [SERVER_DIR=othello-rl]"; exit 1)
	rsync -av $(SERVER):$(SERVER_DIR)/runs/ runs/

visitor-games:  ## copy the visitor games the collector stored (spec §5.6) to data/cache/visitor_games.jsonl: make visitor-games SERVER=oracle
	@test -n "$(SERVER)" || (echo "usage: make visitor-games SERVER=oracle"; exit 1)
	$(PY) scripts/nightly.py pull --server $(SERVER)

nightly:  ## fine-tune the demo's agents overnight (spec §5.6): starts detached in tmux and returns; `make morning` for the report
	@command -v tmux >/dev/null || { echo "tmux isn't installed: brew install tmux"; exit 1; }
	@if tmux has-session -t nightly 2>/dev/null; then echo "A night is already running: tmux attach -t nightly"; exit 1; fi
	@tmux new-session -d -s nightly "$(CAFFEINATE) $(PY) scripts/nightly.py run --hours $(HOURS) --device $(DEVICE) --server $(NIGHT_SERVER)"
	@echo "Night started: $(HOURS) h of training, then ~30 min of evals. You can close this terminal."
	@echo "  watch it:  tmux attach -t nightly   (leave with Ctrl-b then d; Ctrl-C in there would stop the night)"
	@echo "  tomorrow:  make morning"

game-stats:  ## visitors' games by setting (agent, version/stage, colour, hints): abandoned, won, lost, drawn; pulls the latest games first
	@$(PY) scripts/nightly.py pull --server $(NIGHT_SERVER)
	@$(PY) scripts/game_stats.py

morning:  ## print the latest nightly fine-tuning report (spec §5.6)
	@$(PY) scripts/nightly.py report

publish:  ## put the newest nightly version that passed its gate on the demo as "Learning" (spec §5.6); then commit web/public and push
	$(PY) -m othello_rl.publish

three-sets:  ## every nightly copy's every night on the gate's three opening sets: tables/ft-8x8/three_sets.{txt,json} (spec §5.6)
	@$(PY) scripts/three_sets.py

play-key:  ## a play API key for a player (collector/PLAY_API.md), added to the server over ssh: make play-key NAME=boss
	@test -n "$(NAME)" || (echo "usage: make play-key NAME=boss"; exit 1)
	@$(PY) scripts/play_keys.py add $(NAME) --server $(NIGHT_SERVER)

play-keys:  ## every play API key, with its games so far and today
	@$(PY) scripts/play_keys.py list --server $(NIGHT_SERVER)

revoke-key:  ## turn a play API key off at once (its games stay): make revoke-key NAME=boss
	@test -n "$(NAME)" || (echo "usage: make revoke-key NAME=boss"; exit 1)
	@$(PY) scripts/play_keys.py revoke $(NAME) --server $(NIGHT_SERVER)

play-openings:  ## rebuild the play API's opening bank, collector/play_openings_8x8.json (deterministic; only if the rules for it change)
	$(PY) scripts/make_play_openings.py

watch:  ## live progress bars for every experiment with a run still going (read-only)
	$(PY) scripts/watch.py

# Experiments to draw. In-progress ones work too, e.g. `make figures EXPS=pilot-6x6`, but commit
# figures/ and tables/ only for finished experiments (the report includes them by path).
EXPS ?= e1-4x4 e2-6x6

backfill:  ## 6x6 endgame accuracy from checkpoints, for runs that trained without it: make backfill EXPS=pilot-6x6
	$(PY) scripts/backfill.py --exp $(EXPS)

crossplay:  ## E3: cross-play round robins (CPU), within and across runs: make crossplay EXPS="e1-4x4 e2-6x6"
	$(PY) scripts/crossplay.py --exp $(EXPS) --jobs $(JOBS)

regret:  ## E5: checkpoint regret of every final agent (CPU), 4x4 and 6x6: make regret EXPS="e1-4x4 e2-6x6"
	$(PY) scripts/regret.py --exp $(EXPS) --jobs $(JOBS)

e8-tests:  ## E8's pre-registered tests, once, after all 8 runs have finished and `make crossplay EXPS=e6-8x8`
	$(PY) scripts/e8_tests.py

calibration:  ## value-estimate calibration of every final net (CPU, spec §5.3): make calibration EXPS=e6-8x8
	$(PY) scripts/q_calibration.py --exp $(EXPS)

engine-match:  ## E9's main result: the demo's finals vs Lievaart levels 1-3 (CPU, ~2 min) -> tables/e6-8x8/engine_match.{txt,json}
	$(PY) scripts/engine_match.py --jobs $(JOBS)

engine-match-targets:  ## E9, exploratory: all 8 finals vs Lievaart level 3, N vs A permutation test (CPU) -> tables/e6-8x8/engine_match_targets.{txt,json}
	$(PY) scripts/engine_match.py --part targets --jobs $(JOBS)

engine-match-original:  ## E9: the demo's finals as Black vs the compiled 1987 program, levels 1-6 (needs make lievaart-check) -> tables/e6-8x8/engine_match_original.{txt,json}
	$(PY) scripts/engine_match.py --part original --jobs $(JOBS)

engine-match-deeper:  ## E9's 'if time' row: the demo's finals vs Lievaart levels 4-5, first 50 openings (CPU, ~17 min at JOBS=4: level 5 is the slow one) -> tables/e6-8x8/engine_match_deeper.{txt,json}
	$(PY) scripts/engine_match.py --part deeper --jobs $(JOBS)

lievaart-curve:  ## E9, added Dec 14: every checkpoint of the demo's runs vs Lievaart level 3, plus the nightly copies (CPU, ~30 min at JOBS=6) -> tables/e6-8x8/lievaart_curve.{txt,json}
	$(PY) scripts/engine_match.py --part curve --jobs $(JOBS)

edax:  ## E11: download (pinned, SHA-256), build and check Edax 4.7 in data/cache/edax/ (GPL, not committed; ~10 s)
	$(PY) scripts/edax.py

edax-ladder:  ## E11: the demo's finals vs Edax levels 1-10, 200 bank games each (needs make edax; CPU) -> tables/e6-8x8/edax_ladder.{txt,json}
	$(PY) scripts/engine_match.py --part edax --jobs $(JOBS)

endgame-grading:  ## E10 (Dec 14): every move at <=20 empties in E9's games of the site's finals, graded exactly by Edax (needs make edax; CPU) -> tables/e6-8x8/endgame_grading.{txt,json}
	$(PY) scripts/endgame_grading.py --jobs $(JOBS)

perfect-play:  ## E10: the 8x8 agents against perfect play (Takizawa's optimal line, playouts from 12-18 empties; CPU) -> tables/e6-8x8/perfect_play.{txt,json}
	$(PY) scripts/perfect_play.py --jobs $(JOBS)

lievaart-check:  ## E9: download + compile Lievaart's 1987 engine into data/cache/lievaart/ and check the Python port against it (~10 min)
	$(PY) scripts/lievaart_c.py --agents runs/e6-8x8/env-pool/seed0 runs/e6-8x8/negamax-naive/seed1

figures:  ## runs/ -> figures/ and tables/ (EXPS=... to choose experiments)
	$(PY) scripts/analyze.py --exp $(EXPS)

report:  ## build report/main.pdf (needs tectonic: `brew install tectonic`, or latexmk from MacTeX)
	cd report && if command -v tectonic >/dev/null; then tectonic main.tex; else latexmk -pdf main.tex; fi

demo:  ## export runs for the web demo, one agent each: make demo RUNS="runs/e6-8x8/env-pool/seed0 runs/e6-8x8/negamax-naive/seed1" DEFAULT=n
	@test -n "$(RUNS)" || (echo 'usage: make demo RUNS="runs/<exp>/<target>-<sampling>/seed<k> ..." [DEFAULT=a|n]'; exit 1)
	$(PY) scripts/export_demo.py $(foreach r,$(RUNS),--run $(r)) $(if $(DEFAULT),--default $(DEFAULT))

# The report's figures, as SVG for the demo's "I'm a Nerd" section. The PDFs and tables go to a
# scratch folder, so figures/ and tables/ (which the report includes by path) are left alone.
WEB_EXPS ?= e1-4x4 e2-6x6 e6-8x8

web-figures:  ## the report's figures as SVG in web/public/figures, for the demo (figures/ untouched)
	@tmp=$$(mktemp -d); $(PY) scripts/analyze.py --exp $(WEB_EXPS) --figures $$tmp/figures --tables $$tmp/tables --web web/public/figures > $$tmp/log.txt 2>&1 || { cat $$tmp/log.txt; rm -rf $$tmp; exit 1; }; grep -E '^\[(skip|todo|error)' $$tmp/log.txt; rm -rf $$tmp; echo "web/public/figures: $$(find web/public/figures -name '*.svg' | wc -l | tr -d ' ') SVGs"

web-dev:  ## serve the demo locally
	cd web && npm run dev
