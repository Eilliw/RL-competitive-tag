# Cat and Mouse: walkthrough for the reviewer

Plain-language guide to how the repo works, where each pitch-deck claim lives in the code, and what was verified. Every number below was recomputed from `results/eval/*.csv` (see Section 6). Companion file: `findings.md` (discrepancies found).

## 1. The 60-second story

Two small neural networks play 1-vs-1 tag on a 2D board. The **tagger** wants to touch the **evader** quickly; the **evader** wants to survive 200 steps. Each network sees a short vector (positions and velocities), picks one of 5 moves (stay, left, right, down, up) and is trained with PPO, a standard policy-gradient method.

**One generation** = (1) train the tagger for 50 PPO updates against a *frozen* evader, save a checkpoint; (2) train the evader for 50 updates against a *frozen* tagger, save a checkpoint. Repeat for 10 generations (about 2M steps per run). The evader starts slow (speed 0.7) and reaches full speed (1.3) by generation 5 so the tagger gets something to learn from.

**Who the frozen opponent is** is what the three experiments change:
- **A (fixed):** a scripted opponent that never changes (greedy tagger / flee evader).
- **B (self-play, latest only):** always the newest checkpoint of the other role.
- **C (self-play + league):** 80% newest, 20% a random older checkpoint, so the agent keeps seeing past styles.

## 2. Slide to code map

| Deck slide | Claim | Where | How verified |
|---|---|---|---|
| 2 | 1 tagger vs 1 evader, 5 actions, MPE2 Simple Tag | `catmouse/env.py:44`, `:25` | read; obs shapes (8, 6) checked in Python |
| 4 | Play, update vs frozen opponent, switch roles | `catmouse/selfplay.py:78-97` | read |
| 4 | Save checkpoints each stage | `catmouse/selfplay.py:98` | 11–12 `.pt` per role per run in `results/runs/*/checkpoints` (g0–g10 + final; A has no g0) |
| 4 | Repeat, mixing current and older opponents | `catmouse/league.py:30-33` | `test_league_sampling_frequencies` |
| 4 | Match ends on tag or 200 steps | `catmouse/env.py:81-83`, `configs/base.yaml:6` | `test_tag_terminates_with_plus_minus_ten`, `test_step_shaping_and_truncation_at_cap` |
| 4 | Rewards +10/−10 and ∓0.01 per step | `catmouse/env.py:84-87`, `configs/base.yaml:7-8` | same two tests |
| 4 | Curriculum: evader starts slower | `catmouse/selfplay.py:26-34`, `configs/base.yaml:22-26` | `test_curriculum_speed_ramp` (0.7, 0.85, 1.0, 1.15, 1.3) |
| 4/5 | Small MLP per role, PPO, PyTorch | `catmouse/policies.py:42-57`, `catmouse/ppo.py` | read |
| 6 | Q1 fixed vs improving opponent | `configs/A_fixed.yaml` vs `B_latest.yaml` / `C_league.yaml` | held-out table (Section 4) |
| 6 | Q2 latest-only vs sampled older checkpoints | `configs/B_latest.yaml` (`latest_prob: 1.0`) vs `C_league.yaml` (`0.8`) | same |
| 6 | Q3 round-robin of every tagger vs every evader | `scripts/tournament.py:28-29` | `results/eval/tournament_*.csv` (10x10 each) |
| 6 | Metrics: tag rate, time to capture, survival, win vs earlier gens | `catmouse/evaluate.py:80-82`, `scripts/eval.py` (`cmd_forgetting`) | CSV columns present |
| 7 | Two trained role-specific policies | `tagger_final.pt`, `evader_final.pt` (run C seed 0) | `test_root_final_agents_are_run_C_seed0_final` |
| 7 | Learning curves + tournament heatmap | `results/figures/learning_curves.png`, `tournament_C_league_s0.png` | viewed |
| 7 | Report, README, ethics, AI disclosure | `REPORT/report.md` §7, `README.md` | read |

## 3. How the code runs, step by step

1. **`scripts/train.py`** loads a YAML (`catmouse/config.py` merges `configs/base.yaml` under the run's config) and calls `selfplay.train`.
2. **`catmouse/selfplay.py:train`** builds one `ActorCritic` and one `PPOLearner` per role, 8 parallel environments (`VecTag`), and, in self-play modes, one `League` per role seeded with the untrained generation-0 network. For each generation it sets the evader speed from the curriculum, then trains the tagger, saves, trains the evader, saves.
3. **`catmouse/ppo.py:rollout_and_update`** collects 256 steps in each of 8 environments. The opponent for each environment is chosen by `League.sample_per_env` (or the scripted agent in run A). Then it computes GAE advantages and does 4 epochs of clipped PPO over 4 minibatches. Important detail: a tag is a true episode end (no bootstrapping); hitting 200 steps is a *truncation* and bootstraps with the critic's value (`ppo.py:79-86`).
4. **`catmouse/env.py:TagWrapper`** wraps MPE2 so that the first collision ends the match, adds the per-step reward, re-applies the evader's speed at every reset, and keeps MPE's out-of-bounds penalty for the evader only (`boundary_penalty`).
5. **`catmouse/policies.py:ActorCritic`** is two separate 2×64 tanh MLPs (actor, critic) plus a running mean/std observation normaliser stored inside the checkpoint, so a saved `.pt` file is self-contained.
6. **Evaluation:** `scripts/eval.py` plays 200 fixed-seed episodes per pairing through `catmouse/evaluate.py:run_match` (in parallel via `jobs.py`). `heldout` scores each final agent against scripted agents plus the *other seeds'* finals, so no agent ever faces a policy trained with its own seed. `scripts/make_figures.py` builds the PNGs and summary CSVs.

## 4. What the results say (verified numbers)

All numbers are from `results/eval/*.csv` (the regenerated 15-run study: A, B, C × seeds 0–4). `REPORT/report.md` quotes an earlier run, so its numbers differ; see `presentation-notes.md` section 4.

- **Scripted baselines:** greedy tagger catches a random evader 100% and the flee evader 37%. Those are the bars a learned agent has to clear.
- **Q1, does self-play help?** Yes for the tagger, on the mixed held-out pool. Tag rate: A 0.47, B 0.81, C 0.86. Paired differences over 5 seeds: B−A +0.34 ± 0.27, C−A +0.39 ± 0.34 (both intervals exclude 0). Against the flee evader alone there is no gain (B−A −0.03 ± 0.52, C−A −0.06 ± 0.68). For the evader there is no measurable benefit, and no learned evader matched the scripted flee evader (survival 0.28–0.34 vs 0.68).
- **Q2, does the league help?** No, not overall (C−B tagger +0.04 ± 0.11) and not against flee (C−B −0.03 ± 0.54). By generation 10 the mean tag rate vs flee is A 0.37, B 0.33, C 0.31; run C is bimodal (one seed 0.84, four seeds 0.08–0.36).
- **Q3, progress or cycling?** Both, in the one seed tournaments are run for. In run C seed 0 every tagger generation beats the previous evader at least 99% of the time, and T7–T10 score at least 0.88 against every evader. Earlier generations are not transitive (T4 vs E4 0.56, T5 vs E5 0.45, T6 vs E6 0.60; lowest cell T1 vs E4 0.30). Run B seed 0 keeps swinging later (T7–T10 minimum 0.45).
- **Forgetting:** final taggers beat their own earlier evaders (mean win rate 0.93 in B, 0.95 in C); final evaders lose to almost all earlier taggers (0.26 and 0.23).

## 5. Honest limitations a grader may ask about

- **Evader is the weaker role.** Three environment choices tilt toward the tagger: the evader cannot see the tagger's velocity (6-d vs 8-d observation), only the evader is penalised for leaving the arena, and the evader's per-step reward (+0.01) is tiny next to the −10 tag. The report says so and suggests symmetric observations as follow-up.
- **Run A's tagger is weak because of sparse reward**, not a PPO bug: greedy catches the same flee evader 37% of the time, so the task is learnable, but a random-init tagger almost never scores. Self-play helps because early opponents are easy (a natural curriculum).
- **Statistics:** 5 seeds per run give wide intervals; the tournament is one seed per run; evaluation samples actions stochastically; each run is only about 2M steps.
- **Caveat on the learning-curve figure:** A's lines are scored against the opponent it trained on (in-distribution), B/C's are not.
- **Report vs results:** the report quotes an earlier run and its league and tournament claims do not match `results/` (`presentation-notes.md` section 4).
- **`scripts/tournament.py` hangs on macOS/Windows** (missing `__main__` guard, finding 10). Results are unaffected, but anyone re-running Q3 on a Mac will freeze their machine until it is fixed. If asked to demo the tournament live, run it on Linux or add the guard first.
- Other low-severity items (boundary penalty not on slide 4, aggregate-only logging, Q3 reframed, README timing, untracked files): see `findings.md`.

## 6. Verification summary

Environment: `uv venv --python 3.13` and `uv pip install -r requirements.txt` on macOS (Apple silicon); everything installs and runs. Run from the repo root.

| Check | Command | Result |
|---|---|---|
| Unit and script tests (env, curriculum, league, Wilson CI, determinism, checkpoints, script imports) | `.venv/bin/python -m pytest tests -v` | 13 passed |
| Smoke training | `.venv/bin/python scripts/train.py --config configs/smoke.yaml --seed 0 --out <scratch>` | ran end to end in about 5 s |
| Full study | `results/` regenerated: 15 training runs, all evaluations, tournaments, figures | about 3 min per run; a second 15-run retrain on this machine matched `results/` |
| Delivered agents | `scripts/eval.py match --tagger tagger_final.pt --evader evader_final.pt` | tag rate 0.99 (time to capture 28.4); the tagger scores 0.085 vs flee and 0.635 vs random |
| Directional checks | `docs/review/check_rerun.py results` | R1–R5 pass |
| Figures | viewed all PNGs | match their data; the paired-difference, final-vs-flee and loss figures are new |

Not verified: PPO internals were checked by code reading, not by an independent reimplementation; the tournament is one seed per setup; the evader-side headline rests on 5 seeds.

`findings.md` is the audit record of the review. It still discusses the earlier run the report quotes, and where it and this file disagree on numbers, this file and `results/` are current. Teammate files changed: only `scripts/tournament.py` (the `__main__` guard). New files: `tests/`, `docs/review/`, the three new figures and `scripts/make_figures.py` edits.
