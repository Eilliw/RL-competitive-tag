# Validate the Cat and Mouse Repo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove (or disprove) that the repo implements the Oct 19 pitch deck and that `REPORT/report.md` states what the data says, and leave the user a walkthrough they can use to explain the code.

**Architecture:** Read-only audit of the committed code and results, plus an *isolated* one-seed retrain of runs A/B/C in a scratch copy of the repo. Nothing under `results/`, `catmouse/`, `scripts/`, `configs/`, `REPORT/` or `README.md` is ever modified. New files go only in `tests/` and `docs/review/`.

**Tech Stack:** Python 3.13 venv at `.venv` (uv), torch 2.15, mpe2 1.2.0, pandas, pytest.

**Spec:** Pitch deck `~/Downloads/Cat_and_Mouse_Pitch.pptx` (text summarized in `docs/pitch-analysis.md`). Chosen approach "option 2" from the brainstorming conversation: audit + cheap runs + one-seed rerun of A/B/C.

## Global Constraints

- **Deadline:** report/code/docs due **Dec 4, 2026**. Whole plan should take about 45 min wall-clock, most of it the background retrain (about 10 min).
- **Never modify** the teammate's files: `catmouse/`, `scripts/`, `configs/`, `results/`, `REPORT/`, `README.md`, `*.pt`. If you find a bug, **record it in `docs/review/findings.md` and keep going. Do not fix it.**
- **Never overwrite `results/`.** `scripts/eval.py`, `scripts/tournament.py` and `scripts/make_figures.py` write to `results/eval` / `results/figures` relative to the script's own folder. That is why the rerun happens in a copy (Task 3).
- **Do not `git commit`, `git add` or `git push`.** The user has not asked for commits. Leave new files untracked.
- Use this Python for everything: `/Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag/.venv/bin/python` (written `.venv/bin/python` below; always run commands from the repo root `/Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag`).
- Scratch dir (use it for all temp files, never `/tmp`): `/private/tmp/claude-501/-Users-wchuter-Documents-Code-CSCI-csci-4922-RL-competitive-tag/7131c6ec-5d96-4889-b561-b4d43310788a/scratchpad` (written `$S` below; **expand it to the full path in every command**, shell variables do not persist between calls).
- Pitch-deck facts to hold the repo to (exact values): 1 tagger vs 1 evader, no obstacles; 5 actions; match ends on tag or 200 steps; rewards tag +10/−10, step −0.01 tagger / +0.01 evader; evader starts slower (curriculum); small MLP per role, PPO, PyTorch; league mixes current and older opponents; Q1 fixed-scripted vs improving opponent; Q2 latest-only vs sampled older checkpoints; Q3 round-robin of every tagger vs every evader; metrics: tag success rate, time to capture, evader survival time, win rate vs earlier generations; deliverables: two trained policies, pipeline + checkpoints, learning curves + tournament heatmap, PDF report, README.

## Review Focus

Failure modes the tasks below exercise on purpose (each is pinned by a named test or check):

1. Tag must be a termination, the 200-step cap a truncation (`test_tag_terminates_with_plus_minus_ten`, `test_step_shaping_and_truncation_at_cap`).
2. Held-out evaluation must not score an agent against a policy trained with its own seed (`check_report_numbers.py` section 3).
3. League must sample 80% latest / 20% uniform older and freeze its copies (`test_league_sampling_frequencies`).
4. The report's tables and prose must match the CSVs (`check_report_numbers.py`, one *known* mismatch, see Task 2).
5. The training pipeline must reproduce the *direction* of the results from scratch (`check_rerun.py`).

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `tests/test_catmouse.py` | **already created, 11 tests pass** | Unit checks of env, curriculum, league, Wilson CI, determinism, checkpoints |
| `docs/review/check_report_numbers.py` | **already created** | Recomputes report numbers from committed CSVs |
| `docs/review/check_rerun.py` | **already created** | Directional checks on the fresh rerun |
| `docs/review/findings.md` | Task 4, 5, 6 create/extend | Every discrepancy found, with evidence |
| `docs/review/walkthrough.md` | Task 7 creates | Slide to code map for the user |

---

### Task 1: Confirm the environment and unit tests (already built; re-verify)

**Files:** none modified.

**Interfaces:**
- Produces: a working `.venv` that every later task uses.

- [ ] **Step 1: Run the unit tests**

Run: `.venv/bin/python -m pytest tests -v`
Expected: `11 passed` (one `RuntimeWarning: invalid value encountered in divide` from mpe2 is normal: two agents at the same point).

- [ ] **Step 2: Run the 20-second smoke training into the scratch dir**

Run: `.venv/bin/python scripts/train.py --config configs/smoke.yaml --seed 0 --out $S/smoke`
Expected: 4 lines `[gen  1] tagger speed=0.70 ...`, `[gen  1] evader ...`, `[gen  2] tagger speed=0.85 ...`, `[gen  2] evader speed=0.85 ...` and no traceback (~5 s).

- [ ] **Step 3: Exact-reproduction check of the committed final agents**

Run: `.venv/bin/python scripts/eval.py match --tagger tagger_final.pt --evader flee` and then the same with `--evader random`.
Expected: `tag_rate 0.805` (vs flee) and `tag_rate 0.785` (vs random). These equal the C_league seed 0 rows in `results/eval/heldout.csv`, which were produced on a different (Linux) machine, so exact equality is expected. If they differ by more than 0.02, record it as a finding.

---

### Task 2: Check the report's numbers against the committed CSVs

**Files:**
- Run: `docs/review/check_report_numbers.py`
- Create: `docs/review/findings.md`

**Interfaces:**
- Consumes: `results/eval/{baselines,heldout,curves,tournament_C_league_s0,tournament_B_latest_s0}.csv`.
- Produces: `docs/review/findings.md` (later tasks append to it).

- [ ] **Step 1: Run the checker**

Run: `.venv/bin/python docs/review/check_report_numbers.py | grep -E "FAIL|FAILED|ALL"`
Expected output is exactly this (one known failure, everything else PASS):
```
FAIL  C: T6-T10 vs E3 max (report 0.66)  [expected FAIL: T6 = 0.88]: recomputed=0.880 report=0.660 (tol 0.006)
FAILED: ['C: T6-T10 vs E3 max (report 0.66)  [expected FAIL: T6 = 0.88]']
```
If any *other* line fails, copy that full line into `findings.md` as a finding.

- [ ] **Step 2: Create `docs/review/findings.md`** with this header and the first finding (fill in nothing else yet):

```markdown
# Review findings

Severity: **High** = a claim in the report/deck is false or the code is wrong; **Low** = wording, docs, cosmetic.

| # | Sev | Where | Finding | Evidence |
|---|---|---|---|---|
| 1 | Low | `REPORT/report.md` §5.5 (rock-paper-scissors bullet 2) | Says "T6–T10 ... only 0.41–0.66 against E3". In run C seed 0, T6 vs E3 is **0.88**; only T7–T10 (0.66, 0.64, 0.43, 0.41) fall in that range. Fix: write "T7–T10". | `results/eval/tournament_C_league_s0.csv`, row `t_gen=6,e_gen=3` |
```

- [ ] **Step 3: Verify**

Run: `grep -c '^| ' docs/review/findings.md`
Expected: `3` (header row, separator row, finding 1).

---

### Task 3: Start the isolated one-seed rerun of A, B, C (background)

**Files:**
- Create (scratch only): `$S/rerun/` (copy of `catmouse/`, `configs/`, `scripts/`, plus an empty `results/`).

**Interfaces:**
- Produces: `$S/rerun/results/runs/{A_fixed,B_latest,C_league}_s0/` (checkpoints + `train_log.csv`) once training finishes; training logs `$S/rerun/train_{A_fixed,B_latest,C_league}.log`.

- [ ] **Step 1: Make the isolated copy**

Run: `rm -rf $S/rerun && mkdir -p $S/rerun/results && rsync -a catmouse configs scripts $S/rerun/`
Expected: no output. Verify: `ls $S/rerun` prints `catmouse configs results scripts`.

- [ ] **Step 2: Launch the three trainings in parallel, in the background** (use the Bash tool with `run_in_background: true`; do not poll, you will be notified when it exits):

```bash
cd $S/rerun && for c in A_fixed B_latest C_league; do /Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag/.venv/bin/python scripts/train.py --config configs/$c.yaml --seed 0 > train_$c.log 2>&1 & done; wait
```
Same configs, seed 0, 10 generations each, about 10 min (committed runs took 8–10 min each).

- [ ] **Step 3: Immediately continue with Task 4 and Task 5 while this runs.**

---

### Task 4: Code audit against the deck (read-only; runs while training)

**Files:**
- Modify: `docs/review/findings.md` (append rows)

**Interfaces:**
- Consumes: `catmouse/*.py`, `configs/*.yaml`, `docs/pitch-analysis.md`.

For each item: open the cited lines, decide PASS or FINDING, and for any FINDING append a row to the table in `findings.md` (next number, severity, location, what, evidence). Do **not** edit the audited files.

- [ ] **Step 1: Deck vs code, one line each.** Confirm every value in this table by reading the cited place. All are expected to PASS:

| Deck says | Check at |
|---|---|
| 1 tagger vs 1 evader, no obstacles | `catmouse/env.py:44` `num_good=1, num_adversaries=1, num_obstacles=0` |
| 5 actions | `catmouse/env.py:25` `N_ACTIONS = 5`; `catmouse/policies.py:43` |
| Match ends on tag or 200 steps | `catmouse/env.py:81-83`; `configs/base.yaml:6` `max_cycles: 200` |
| Tag +10/−10 | `configs/base.yaml:8`; `catmouse/env.py:84-85` |
| Step −0.01 tagger / +0.01 evader | `configs/base.yaml:7`; `catmouse/env.py:87` |
| Curriculum: evader starts slower | `configs/base.yaml:22-26` (0.7 to 1.3 over gens 1–5); `catmouse/selfplay.py:26-34`; unit-tested |
| Small MLP per role, PPO, PyTorch | `catmouse/policies.py:42-57` (2x64 tanh), `catmouse/ppo.py` |
| Train one policy vs frozen opponent, then switch roles | `catmouse/selfplay.py:78-97` (tagger phase then evader phase each generation) |
| Checkpoints each stage | `catmouse/selfplay.py:98` saves `{role}_g{g}.pt` |
| League: current and older opponents | `catmouse/league.py:30-33`; `configs/C_league.yaml` `latest_prob: 0.8`; `configs/B_latest.yaml` `1.0` |
| Q1 fixed vs improving | `configs/A_fixed.yaml` (`mode: fixed`, scripted opponents, `selfplay.py:64-65`) vs B/C |
| Q3 round-robin | `scripts/tournament.py:28-29` (every T_i vs every E_j) |
| Metrics: tag rate, time to capture, survival, win vs earlier gens | `catmouse/evaluate.py:80-82`; `scripts/eval.py` `cmd_forgetting` |

- [ ] **Step 2: Verify the environment facts the report states.** Run:
```
.venv/bin/python - <<'EOF'
from catmouse.env import TagWrapper
e = TagWrapper(); o = e.reset(seed=0)
print({k: v.shape for k, v in o.items()})
for n, a in (("tagger", e._tagger), ("evader", e._evader)):
    print(n, "size", a.size, "accel", a.accel, "max_speed", a.max_speed)
EOF
```
Expected exactly: `{'tagger': (8,), 'evader': (6,)}`, `tagger size 0.075 accel 3.0 max_speed 1.0`, `evader size 0.05 accel 4.0 max_speed 1.3` (matches report Table 1).

- [ ] **Step 3: Correctness audit of the learning code.** Read each and record PASS/FINDING:
  1. `catmouse/ppo.py:79-86` and `:93-95`: a truncated episode adds `gamma * V(final_obs)` to the last reward, and `done` is also 1, so GAE does not bootstrap twice. Confirm `final_obs` is the observation *before* the auto-reset (`catmouse/env.py:134-139`). Expected PASS.
  2. `catmouse/ppo.py:63-71`: observations are stored *normalized at collection time*, and the same stored values are used for the PPO ratio. Expected PASS (no train/collect mismatch).
  3. `catmouse/selfplay.py:59-63, 99-100`: league copies are added *after* each role's phase, so in generation g the tagger trains against the evader from generation g−1 (generation 0 = untrained network). Expected PASS.
  4. `catmouse/league.py:19-25`: league copies are `deepcopy`, `eval()`, `requires_grad_(False)`, and carry their own `obs_rms`. Expected PASS.
  5. `catmouse/ppo.py:41-43`: LR decays linearly over `G*K` updates *per role* (each role has its own learner). Expected PASS.
  6. `catmouse/env.py:88-89`: the evader's boundary penalty is subtracted **also on the tag step**, so the evader's tag reward is −10 minus the penalty. This is not in the deck. Record as **Low** finding: "boundary penalty is a reward term the deck does not list (disclosed in README/report, but not on slide 4)".
  7. `catmouse/policies.py:72-75`: evaluation samples actions stochastically (`deterministic=False`). The report discloses this. No finding.
  8. `catmouse/evaluate.py:27`: t-critical table for 5 seeds is 2.776. Correct (t, df=4, 97.5%). No finding.

- [ ] **Step 4: Deck gaps.** Append these as **Low** findings (they are known; verify each in one command, then record):
  - Deck slide 4 step 1 says "log observations, actions and rewards". Check `catmouse/selfplay.py:37-39` `LOG_FIELDS`: only aggregate stats (tag_rate, ep_len, ep_return, losses) are logged, not raw observations/actions. Finding: "logging is aggregate only".
  - Deck Q3 is "Who is the best?" (round-robin ranking). Report/README reframe Q3 as "does self-play cycle?". The tournament is run for **one seed each** of C and B (`REPORT/report.md` §6 says so). Finding: "Q3 reframed, one seed".
  - Deck slide 7 deliverable "two trained role-specific policies": confirm `tagger_final.pt` and `evader_final.pt` exist in the repo root: `ls -la tagger_final.pt evader_final.pt`. (`test_root_final_agents_are_run_C_seed0_final` already proves they are run C seed 0.)
  - README says "One 2M-step training run takes about 4–8 minutes". Committed logs show 8.1, 8.8, 9.7 min (A, B, C seed 0): `.venv/bin/python docs/review/check_rerun.py results 0 | grep INFO`. Record the number measured in Task 5 as well.

- [ ] **Step 5: Verify**

Run: `grep -c '^| ' docs/review/findings.md`
Expected: at least `7` (header, separator, and 5+ findings).

---

### Task 5: Evaluate the rerun and check the direction of the results

**Files:**
- Run: `docs/review/check_rerun.py`
- Modify: `docs/review/findings.md`

**Interfaces:**
- Consumes: `$S/rerun/results/runs/*_s0/` from Task 3 (**wait for the background-task completion notification before starting**).

- [ ] **Step 1: Confirm training finished cleanly**

Run: `ls $S/rerun/results/runs && tail -n 2 $S/rerun/train_*.log`
Expected: directories `A_fixed_s0 B_latest_s0 C_league_s0`; each log ends with a `[gen 10] evader speed=1.30 ...` line. A traceback in any log is a **High** finding; stop and report it.

- [ ] **Step 2: Run the evaluations inside the copy** (from `$S/rerun`, using the main venv python; these write to `$S/rerun/results/eval`, not the repo):
```
cd $S/rerun && PY=/Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag/.venv/bin/python
$PY scripts/eval.py curves --episodes 100
$PY scripts/eval.py heldout
$PY scripts/eval.py forgetting
$PY scripts/tournament.py --run $S/rerun/results/runs/C_league_s0
$PY scripts/tournament.py --run $S/rerun/results/runs/B_latest_s0
```
Expected: each prints `wrote .../results/eval/<name>.csv`; the tournaments print a 10x10 table. Total about 2–4 min.

- [ ] **Step 3: Directional checks**

Run: `.venv/bin/python docs/review/check_rerun.py $S/rerun/results 0`
Expected: `R1` to `R5` all `PASS` and `ALL DIRECTIONAL CHECKS PASSED`, plus three `INFO wall time` lines. Exact numbers will differ from the committed run. That is fine; only direction is asserted. If an `R` check fails, re-run **only that role's** evaluation once to rule out an eval glitch; if it still fails, record it as a **High** finding with the printed numbers and do not try to fix it.

- [ ] **Step 4: Record the rerun** by appending to `docs/review/findings.md` a section:
```markdown
## One-seed rerun (seed 0, fresh Mac training, Python 3.13.17 / torch 2.15.0)
<paste the full output of check_rerun.py here in a code block>
```

---

### Task 6: Committed-evidence sanity (read the plots)

**Files:**
- Modify: `docs/review/findings.md`

- [ ] **Step 1: Open each committed figure with the Read tool and confirm it shows what the report caption says:** `results/figures/learning_curves.png`, `q1_q2_heldout.png`, `forgetting.png`, `tournament_C_league_s0.png`, `tournament_B_latest_s0.png`, `training_curves.png`. Expected: 10x10 heatmaps with a dark diagonal-ish band (tagger beats the evader of the previous generation), readable axes labels, three coloured series (A, B, C) in the line charts. Record a finding only for an unreadable or mislabeled figure.

- [ ] **Step 2: Confirm the PDF exists and is non-empty:** `ls -la REPORT/report.pdf Cat_and_Mouse_Pitch.pdf` (both should be > 10 KB). Then `git status --short` and record as a **Low** finding: "`Cat_and_Mouse_Pitch.pdf`, `docs/`, `tests/` are untracked; decide what to commit before submitting".

---

### Task 7: Write the walkthrough for the user

**Files:**
- Create: `docs/review/walkthrough.md`

**Interfaces:**
- Consumes: everything above. This file is also the **source for the Dec 4 presentation guide** (a later task, not in this plan).

- [ ] **Step 1: Write `docs/review/walkthrough.md`** in plain language for a reader who knows basic ML but not this repo. Required sections, in order:
  1. **The 60-second story:** what a tagger/evader is, how one generation works (tagger trains vs frozen evader, then evader vs frozen tagger, checkpoint, repeat), why a league.
  2. **Slide to code map:** one table, columns `Deck slide | Claim | File:line | How I verified it` (reuse Task 4 Step 1's table plus slides 1–3 and 6–7 deliverables).
  3. **How the code runs, step by step:** `scripts/train.py` → `catmouse/selfplay.py:train` → `PPOLearner.rollout_and_update` (`ppo.py`) → `VecTag.step` (`env.py`), one short paragraph per hop with line references.
  4. **What the results say** (use *verified* numbers from `check_report_numbers.py`): tagger +0.29/+0.28 (B/C vs A, CI excludes 0); league vs latest-only no overall difference but better vs flee (0.75 vs 0.34, wide CI); evader never matches scripted flee (0.58); tournament shows cycling (T3/T4/T5 pattern), and each tagger generation beats the previous evader ~100%.
  5. **Honest limitations a grader may ask about:** observation asymmetry, boundary penalty only on evader, A's weak tagger is a reward-sparsity issue, 5 seeds, one-seed tournament, stochastic eval, and the findings table (link `findings.md`).
  6. **Verification summary:** the exact commands run and their outcomes (unit tests 11/11, report numbers 1 known mismatch, exact checkpoint reproduction 0.805/0.785, rerun directional checks result, measured wall times).

- [ ] **Step 2: Verify**

Run: `grep -c '^## ' docs/review/walkthrough.md`
Expected: `6`.

- [ ] **Step 3: Final report to the user (in the chat, under 200 words):** list the findings table (number, severity, one line each), the verification summary, and the three untracked-file items. State plainly that nothing was committed and no teammate file was modified: confirm with `git status --short` (expected: only `?? Cat_and_Mouse_Pitch.pdf`, `?? docs/`, `?? tests/`).
