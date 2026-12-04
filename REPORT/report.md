---
title: "Cat and Mouse: Co-evolving Pursuit and Evasion Agents through Self-Play"
subtitle: "CSCI 4922/5922 Final Project"
author: "Guilherme Avila & Willie Chuter"
date: "December 4, 2026"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
---

# 1. Problem and questions

We train a pursuer (**tagger**) and an evader with PPO in a one-vs-one version of the MPE2 *Simple Tag*
environment and study what happens when the two co-evolve. Three questions drive the experiments:

- **Q1.** Does self-play produce stronger agents than training against a fixed, scripted opponent?
- **Q2.** Does sampling opponents from a league of past checkpoints (80% latest / 20% older) produce more
  robust agents than always playing the latest opponent?
- **Q3.** Does self-play make monotone progress, or does it cycle between strategies?

# 2. Environment

We use `mpe2==1.2.0` (`simple_tag_v4`; v3 has been removed from current releases) with one tagger, one
evader and no obstacles. The environment wrapper (`catmouse/env.py`) changes the stock game in four
deliberate ways, summarised in Table 1.

| Item | MPE2 default | This project |
|---|---|---|
| Tag | episode continues; ±10 for every overlapping step | first collision **terminates** the match (+10 tagger / −10 evader, once) |
| Step reward | none | tagger −0.01, evader +0.01 per step |
| Horizon | 25 steps | 200 steps (a *truncation*, bootstrapped in PPO) |
| Boundary | evader penalised for \|x\|>0.9 or \|y\|>0.9; tagger unbounded; no walls | **kept as is** |
| Speeds | tagger 1.0 max / 3.0 accel / size 0.075; evader 1.3 / 4.0 / 0.05 | evader `max_speed` follows a curriculum 0.7 → 1.3 |
| Observations | tagger 8-d (incl. evader velocity); evader 6-d (no tagger velocity) | **unchanged** |

: Environment changes relative to stock MPE2.

*Boundary.* There are no walls, so without the boundary penalty a faster evader can run away forever. We
keep the MPE penalty and report it as part of the reward design. *Observation asymmetry.* The evader does
not see the tagger's velocity. We keep this asymmetry rather than patching it, and note it as a limitation.

# 3. Method

**Policies.** Each role has its own actor-critic: two separate 2×64 tanh MLPs (actor and critic),
orthogonal initialisation, and a running mean/std observation normaliser stored inside the checkpoint.
The action space is `Discrete(5)` (stay, left, right, down, up).

**PPO.** CleanRL-style single-file PPO: γ = 0.99, λ = 0.95, clip 0.2, entropy 0.01, value coefficient
0.5, Adam with lr 3·10⁻⁴ linearly decayed to 0, gradient clipping 0.5, 8 parallel envs × 256 steps per
update, 4 epochs × 4 minibatches. A tag is a true termination (no bootstrap); hitting the 200-step cap is
a truncation, handled by adding γ·V(s_final) to the last reward before the automatic reset. Mixing the two
would bias the evader's value function toward "every episode ends at t=200".

**Self-play loop.** One generation trains the tagger for K = 50 updates (≈102k env steps) against frozen
evader(s), saves a checkpoint, then trains the evader for K = 50 updates against frozen tagger(s) and saves
a checkpoint. Both roles get exactly the same number of env steps. Every run is 10 generations, about
2.05M env steps in total.

**League sampler.** At the start of each rollout, each of the 8 environments draws its opponent from the
pool of the other role's checkpoints (including the random-init generation 0): with probability
`latest_prob` the newest one, otherwise uniformly from the older ones. Run B uses `latest_prob = 1.0`,
run C `latest_prob = 0.8`.

**Curriculum.** The evader's `max_speed` ramps linearly from 0.7 to 1.3 over generations 1–5 and stays
at 1.3 afterwards. The schedule is fixed, not performance-triggered, so runs are reproducible. It is
applied identically in runs A, B and C. **All evaluation is at full speed (1.3).**

**Scripted baselines** (`catmouse/scripted.py`): a uniform-random agent; a *greedy tagger* that picks the
action best aligned with the vector to the evader; and a *flee evader* that picks the action maximising
distance from the tagger after a one-step look-ahead, minus a soft penalty for moving past |x| = 0.8.

# 4. Experiments

| Run | Training opponent | Seeds | Answers |
|---|---|---|---|
| A. Fixed | tagger vs. flee-evader; evader vs. greedy-tagger | 5 | Q1 control |
| B. Self-play, latest only | newest opponent checkpoint | 5 | Q1 treatment, Q2 control |
| C. Self-play + league | 80% latest / 20% uniform older | 5 | Q2 treatment |
| D. Tournament | every T_i vs. every E_j, i, j ∈ 1..10 | run C seed 0 (+ run B seed 0 for comparison) | Q3 |

: Experimental design. We started with 3 seeds; the confidence intervals overlapped, so, following our
plan, we added seeds 3 and 4 to every run (A, B *and* C, to keep the comparison balanced).

**Evaluation protocol.** Final agents play a *shared held-out pool*. For seed *s* the pool contains the
scripted baselines plus the final agents of every run (A, B and C) trained with a different seed. All three
runs of seed *s* therefore face exactly the same opponents, which allows paired comparisons, and no agent
is ever scored against its own training partner. Each pairing is 200 episodes with fixed evaluation seeds.
A tagger's score is its mean tag rate over the pool; an evader's score is its mean survival rate
(1 − tag rate). We report the mean over seeds with a 95% *t*-interval, and Wilson intervals for single
pairings. Additional metrics: mean time to capture (tagged episodes only), mean evader survival time, and
the final agent's win rate against its own earlier generations (a forgetting check).

**Compute.** Everything ran on CPU (macOS, Apple silicon). A full 10-generation run takes about 3 minutes
on one core, and the 15 runs take about 10 minutes with 8 in parallel. Training is reproducible for a given
seed on one machine (logs match except wall-clock time) but not across machines, because of floating-point
differences, so the exact numbers below belong to the run in `results/`.

# 5. Results

## 5.1 Baselines

| Tagger \\ Evader | random | flee |
|---|---|---|
| random | 0.18 [0.13, 0.24] | 0.03 [0.01, 0.06] |
| greedy | 1.00 [0.98, 1.00] | 0.37 [0.31, 0.44] |

: Tag rate of scripted agents (200 episodes, Wilson 95% CI). Greedy vs. flee (0.37) is the bar a learned
tagger has to clear, and 0.63 survival is the bar for a learned evader.

## 5.2 Learning curves

![Every saved checkpoint evaluated at full evader speed against the scripted opponents (100 episodes per
point, mean ± 95% CI over 5 seeds).](../results/figures/learning_curves.png)

Self-play taggers (B, C) pass the greedy baseline (0.37) within two to three generations (generation 2:
B 0.55, C 0.86). Their mean tag rate against the flee evader peaks at 0.87 (B, generation 4) and 0.97
(C, generation 3), *even though they never trained against it*. The tagger trained directly against the flee
evader (A) improves steadily but more slowly, from 0.03 at generation 1 to 0.37 at generation 10 (equal to
greedy), and its seeds end far apart (0.14, 0.16, 0.32, 0.24 and 1.00). With a sparse ±10 reward and an
opponent that is hard to catch from the start, a random-init tagger almost never scores and gets little
gradient signal; we think this explains A's slow start but did not test it. Self-play gives the tagger a
natural curriculum instead: the generation-0 evader is a random policy and is easy to catch. Training-time
curves are in Appendix A and the training losses in Appendix C.

After generation 5, when the evader reaches full speed and its own policy improves, **both self-play taggers
fall against flee**: B from 0.87 to 0.33 and C from 0.97 to 0.31 by generation 10, no better than greedy or
A. The seeds of C end far apart (0.08, 0.17, 0.36, 0.84 and 0.08; see the figure in §5.3). All learned evaders at
generation 10 beat the greedy tagger more often than the flee evader does (survival 0.79 for A, 0.70 for B,
0.73 for C, vs. 0.63).

## 5.3 Q1 and Q2: held-out evaluation

![Final agents against the shared held-out pool (scripted baselines + final agents of every run trained with
a different seed). Mean over 5 seeds ± 95% t-interval.](../results/figures/q1_q2_heldout.png)

| Run | Tagger score | Time to capture | Evader score | Evader survival time |
|---|---|---|---|---|
| scripted | 0.29 ± 0.01 | 20.8 | **0.68 ± 0.03** | 154.8 |
| A · fixed | 0.47 ± 0.31 | 65.6 | 0.28 ± 0.08 | 83.5 |
| B · self-play (latest) | **0.81 ± 0.06** | 38.7 | 0.31 ± 0.04 | 92.5 |
| C · self-play + league | **0.86 ± 0.09** | 35.6 | 0.34 ± 0.04 | 96.9 |

: Held-out scores (tagger: mean tag rate; evader: mean survival rate) and mean times in steps.

![Paired per-seed difference in tagger tag rate between setups, on all held-out opponents and on the flee
evader only (dot = mean ± 95% CI; circles = individual seeds).](../results/figures/paired_differences.png)

| Comparison | Role | Paired difference (5 seeds) | CI excludes 0? |
|---|---|---|---|
| B − A (Q1) | tagger | **+0.34 ± 0.27** | yes |
| C − A (Q1) | tagger | **+0.39 ± 0.34** | yes |
| C − B (Q2) | tagger | +0.04 ± 0.11 | no |
| B − A (Q1) | evader | +0.03 ± 0.10 | no |
| C − A (Q1) | evader | +0.05 ± 0.05 | yes (just) |
| C − B (Q2) | evader | +0.02 ± 0.06 | no |
| B − A, *flee* only | tagger | −0.03 ± 0.52 | no |
| C − A, *flee* only | tagger | −0.06 ± 0.68 | no |
| C − B, *flee* only | tagger | −0.03 ± 0.54 | no |
| C − B, *random* only | tagger | −0.03 ± 0.12 | no |

: Paired differences on the same per-seed held-out pool.

![Final tagger of each setup against each kind of opponent (dots = seeds, bar = mean over 5 seeds; dashed
line = scripted greedy tagger).](../results/figures/by_opponent.png)

**Q1: yes for the tagger on the mixed pool, but not against the flee evader.** Self-play taggers beat
fixed-opponent taggers by 0.34–0.39 tag rate on the held-out pool, and the paired intervals exclude zero.
They also catch faster (36–39 vs. 66 steps). Splitting the pool by opponent type, the tag rate is, for A, B
and C: against the random evader 0.32, 0.73, 0.70; against learned evaders (final agents of other seeds)
0.49, 0.86, 0.92; against the flee evader 0.37, 0.34, 0.31. The self-play advantage therefore comes from
random and learned opponents, which A never trained against; against the scripted flee evader the three
setups are indistinguishable. For the evader, self-play gave at most a small benefit (C − A +0.05, B − A not
significant), and **no learned evader matched the scripted flee evader** (0.68 survival vs. 0.28–0.34). See
§6 for why we think the evader is the harder role here.

**Q2: no difference.** B and C taggers are tied on the whole pool (+0.04 ± 0.11), against the flee evader
(−0.03 ± 0.54) and against the random evader (−0.03 ± 0.12). For the evader the difference is also not
significant (+0.02 ± 0.06). Against the flee evader the spread across seeds is large: C ends at 0.08, 0.17,
0.36, 0.84 and 0.08 (one of five seeds holds up) and B at 0.44, 0.53, 0.24, 0.20 and 0.32 (figure below). We
therefore found no evidence that the league makes agents more robust to an unfamiliar scripted opponent in
this study.

![Final tagger against the flee evader, one dot per seed (line = mean over 5 seeds; dashed line = scripted
greedy tagger, 0.37).](../results/figures/final_vs_flee.png)

## 5.4 Forgetting

![Final agent of each self-play run against its own earlier checkpoints (200 episodes per point, mean
± 95% CI over 5 seeds).](../results/figures/forgetting.png)

Final taggers still beat almost every earlier evader (mean win rate 0.93 for B, 0.95 for C). Their worst
case over earlier generations is 0.72 for both, with wide intervals: some early evaders remain "blind spots".
Final evaders lose to almost every earlier tagger except the random generation-0 tagger (survival 0.73 for
both B and C): their mean survival over earlier generations is 0.26 (B) and 0.23 (C), and the worst earlier
generation gives 0.14 survival in B and 0.00 in C.

## 5.5 Q3: tournament

![Every tagger generation vs. every evader generation from run C, seed 0 (200 episodes per
cell).](../results/figures/tournament_C_league_s0.png)

**Q3: real progress for the tagger, with cycling among the early and middle generations.** The average
tag rate of each tagger generation against all evader generations is 0.57 (T1), 0.56 (T2), 0.81–0.86
(T3–T6) and 0.97–1.00 (T7–T10). Every tagger catches the evader it was trained against almost every time
(T_i vs. E_{i−1} ≥ 0.99 for all i in run C and 1.00 in run B), so each generation fully exploits the previous
one. But the matrix is **not transitive** among the early and middle generations of run C:

- T4 beats E3 and E5 (1.00) but catches E4 only 0.56 of the time; T5 beats E4 and E6 (1.00) but catches E5
  only 0.45 of the time; T6 catches E6 only 0.60 of the time. The lowest cell in the matrix is T1 vs. E4
  (0.30).
- The late taggers T7–T10 score at least 0.88 against every evader generation in this seed.
- The latest-only run (B, seed 0; Appendix B) keeps swinging later: T3, T5 and T6 go from ~1.0 to
  0.27–0.37 against some evader generations, and even T7–T10 drop to 0.45 (against E4).

The evader side shows little progress after generation 4. Column survival rates (against all taggers) sit at
0.17–0.23 for E4–E10, which matches the held-out finding that the evader is the weaker learner. The matrix is
for one seed per run and should not be read as a general property of the setups.

# 6. Discussion, errors and limitations

**Why is the evader so hard to learn?** We think three design choices in the environment tilt it toward
the tagger, and we chose to report them rather than tune them away after the hyperparameter lock:
(1) *observation asymmetry*: the tagger sees the evader's velocity and the evader does not see the
tagger's; (2) the *boundary penalty* applies only to the evader, so its effective arena is a 1.8 × 1.8 box
while the tagger is unbounded; (3) the *reward*: the evader's dense +0.01 per step is small next to the
−10 tag, and the boundary penalty (up to −10 per axis) gives it a second, competing objective. A useful
follow-up is to rerun B and C with symmetric observations, or with walls in place of the penalty.

**The fixed-opponent tagger learns slowly and unevenly.** A trained for the same budget as B and C and its
mean tag rate against the flee evader rose steadily (Appendix A), reaching 0.37 at generation 10, the same as
the greedy tagger. One seed reached 1.00 and the other four ended at 0.14–0.32, so the task is learnable but
not reliably so within this budget. We think the sparse reward is the reason (hypothesis, not tested). The
plan's fallback, MPE's distance shaping, might help A; we did not use it, so all runs share one reward, and
with shaping the A-vs-B gap might shrink.

**Other limitations.**
*Seeds:* 5 seeds per run give wide intervals, and every comparison against the flee evader has an interval
that includes zero by a wide margin. *Machine dependence:* results are reproducible on one machine but not
bit-identical across machines. *Compute:* each run is only about 2M env steps (≈1M per role); longer training
could change the evader picture. *Tournament:* one seed per run. *Learning curves:* A's curves are scored against the opponent A trained on,
B's and C's are not. *Curriculum:* fixed schedule, applied to
the evader only; we did not ablate it. *Evaluation policy:* agents are evaluated with stochastic action
sampling (fixed RNG seeds), as trained; deterministic arg-max play would give different numbers.
*Environment version:* `simple_tag_v4` from mpe2 1.2.0 instead of v3 from the proposal; our wrapper
detects tags itself, so the v3/v4 termination difference does not affect us.

**What went wrong during the project.** Current mpe2 releases removed `simple_tag_v3` and require Python
≥ 3.11, which broke our first environment setup. The stock reward pays ±10 *every* overlapping step and
never ends the episode, so we had to write terminate-on-tag ourselves. Our first three-seed results had
overlapping intervals for most comparisons, so we followed the plan and added two seeds to every run. During
a final review, `scripts/tournament.py` turned out to hang on macOS and Windows (it lacked a `__main__`
guard for multiprocessing); we fixed it and re-ran the whole study, including the tournaments and figures,
on macOS.

# 7. Responsible AI and disclosure

**Scope.** This is a simulation-only study of two point-mass agents in a toy 2-D world. Nothing here is
meant for real-world tracking, surveillance, or autonomous pursuit. Pursuit–evasion is a dual-use theme,
and transferring such policies to physical systems would need its own safety and ethics review.
**Limitations** of the reward design, the overfitting to training partners shown in §5.3–5.5, and the
compute constraints are documented above. They mean our conclusions apply to this environment and budget,
not to self-play in general.

**AI-use disclosure.** We used Claude (Anthropic) as a coding and writing assistant: to scaffold the
training and evaluation code, debug it, generate plotting code, and draft parts of this report. We
reviewed all generated code, ran every experiment, checked the numbers in this report against the CSV
files in `results/eval/`, and take responsibility for the content. A later review pass, also with Claude
(Claude Code), audited the repository, added tests (`tests/`), fixed the tournament script, regenerated the
results and added the paired-difference, final-versus-flee and loss figures; its notes are in `docs/review/`.

**Credits.** Environment: MPE2 / PettingZoo (Farama Foundation). PPO structure follows CleanRL's
single-file `ppo.py` (Huang et al., MIT licence). Libraries: PyTorch, NumPy, pandas, Matplotlib, imageio.

# Reproducibility

Everything in this report can be regenerated from the repository with the commands in `README.md`; the
tests run with `python -m pytest tests`.
Hyperparameters are in `configs/base.yaml`; raw per-match results are in `results/eval/*.csv`; per-update
training logs are in `results/runs/*/train_log.csv`.

\newpage

# Appendix A: training-time curves

![Tag rate during training against each run's own (changing) opponent. Not comparable across runs, but
it shows the phase-by-phase dynamics.](../results/figures/training_curves.png)

# Appendix B: tournament for latest-only self-play

![Tournament for run B, seed 0.](../results/figures/tournament_B_latest_s0.png){ width=60% }

# Appendix C: training losses

![Value loss (log scale) and policy loss for each role and setup, mean over 5 seeds, with the evader speed
ramp shaded.](../results/figures/loss_curves.png)

Policy loss is close to zero by construction (advantages are normalised) and reaches zero at the end because
the learning rate decays to zero, so it is not evidence of convergence.
