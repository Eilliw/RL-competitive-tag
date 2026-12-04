# Notes for the presentation plan (Dec 4)

> **Important (added after the results were regenerated, commit `HEAD` of this branch):** `results/`, `tagger_final.pt` and `evader_final.pt` now hold data regenerated on macOS (identical to the "replicate" numbers below). **`REPORT/report.md`, `REPORT/report.pdf` and the figures embedded in the PDF still quote the teammate's original run**, so the report and `results/` now disagree (24 of the 33 checks in `check_report_numbers.py` fail by design). The original files are at commit `7e47eca` (for example `git show 7e47eca:results/eval/heldout.csv`). For slides, use ONE dataset consistently: either the original figures/numbers with the caveats below, or the regenerated ones, never a mix.

**Read this before building the slides.** The report (`REPORT/report.md` / `report.pdf`) was deliberately **not** corrected (user decision), so some of its sentences are stronger than the evidence. Slides must not repeat them. Numbers below were recomputed from the committed CSVs ("original 5 seeds") and from an independent retrain of seeds 0–4 on a second machine ("replicate 5 seeds"). Evidence: `findings.md`, `walkthrough.md`.

## 1. Safe to claim (reproduced in both datasets)

| Claim for the slides | Original 5 seeds | Replicate 5 seeds |
|---|---|---|
| **Self-play taggers beat the fixed-opponent tagger (Q1) on the mixed held-out pool** (scripted agents + learned agents from other seeds). Held-out tag rate | A 0.51 · B 0.80 · C 0.79 | A 0.47 · B 0.81 · C 0.86 |
| Paired gain over A (95% CI excludes 0 in all four) | B−A +0.29 ± 0.15, C−A +0.28 ± 0.21 | B−A +0.34 ± 0.27, C−A +0.39 ± 0.34 |
| *Qualifier for the row above:* against the **flee evader alone** the Q1 gain did NOT replicate (B−A +0.07 ± 0.51 → −0.03 ± 0.52; C−A +0.48 ± 0.23 → −0.06 ± 0.68). The gain comes from learned opponents, which A never trained against. Say "mixed pool", not "against every opponent". | | |
| **No overall difference between league (C) and latest-only (B), Q2** | C−B −0.01 ± 0.14 | C−B +0.04 ± 0.11 |
| **No learned evader matches the scripted flee evader** (survival) | A 0.35 · B 0.36 · C 0.30 vs scripted 0.58 | A 0.28 · B 0.31 · C 0.34 vs scripted 0.68 |
| **Each tagger generation beats the previous evader ~100%** (tournament diagonal) | T_i vs E_(i−1) ≥ 0.975 (B and C) | ≥ 0.99 (seed 0, B and C) |
| Self-play taggers reach a high tag rate vs the flee evader around generations 3–4 without ever training on it (peak of the 5-seed mean) | about 0.93 | B 0.87 (gen 4), C 0.97 (gen 3) |
| Tournament is **not transitive** (rock-paper-scissors across generations). **One seed per run in the original; show it as one seed.** | C seed 0, T3/T4/T5 pattern (see heatmap) | replicate seed 0 shows non-transitivity only among early/middle generations (T1–T6; e.g. T4 vs E4 0.56, T5 vs E5 0.45); T7–T10 score ≥ 0.88 against every evader |

## 2. Do NOT claim (report wording to avoid, and what to say instead)

| Report says | Problem | Say on the slide instead |
|---|---|---|
| §5.3 "Q2 ... **the league helps robustness**" and §5.2 "**C taggers mostly hold (0.93 → 0.74)**" | **Not replicated.** Against the flee evader C−B was +0.41 ± 0.51 (interval includes 0) and became −0.03 ± 0.54 in the replicate; C's generation-10 rate vs flee is 0.31 (replicate) vs 0.74 (original). C is bimodal: 1 of 5 replicate seeds holds (0.84), 4 collapse (0.08–0.36). | "League vs latest-only: no overall difference. Against an unfamiliar scripted evader both agents often degrade late in training; a league benefit was *not* confirmed on an independent set of seeds." Honest "negative result" framing fits the deck's own Q2. |
| §5.2 "The fixed-opponent tagger (A) improves only slowly ... ends below greedy" and §6 "failure is a reward-design issue" | **Seed-dependent.** Replicate A mean vs flee at gen 10 = 0.37 (equal to greedy's 0.37); seed 4 reached **1.00**. | "Self-play learns *faster* than a fixed opponent (generation-3 tag rate vs flee, replicate: A 0.07, B 0.85, C 0.97) and generalises better to learned opponents; given enough generations the fixed-opponent tagger can catch up against its own training partner." Do not say "more reliably": the replicate's spread across seeds is A 0.14–1.00, B 0.20–0.53, C 0.08–0.84. Cite sparse reward as the likely reason, flagged as a hypothesis. |
| §5.5 "T6–T10 ... only 0.41–0.66 against E3" | T6 vs E3 = **0.88**; the range holds for T7–T10 only. | "In one seed (C, seed 0), T7–T10 caught the old edge-hugging E3 only 41–66% of the time (T6: 88%)". It did **not** reappear in the replicate (T7–T10 vs E3: 0.99–1.00), so present it as a single-seed observation. |
| Learning-curve figure (§5.2) | A's curves are measured against the opponent A trained on; B/C never saw it. The evader panel's "A is best (0.80)" is therefore unsurprising. | If the figure is used, add: "A trained on this opponent; B and C did not." Do not present the evader panel as "fixed-opponent evaders are better". |

## 3. Process facts a grader may ask about

- **Same code, 2 machines.** Training is reproducible for a given seed on one machine (two seed-0 runs matched in every logged column except wall time), but results differ across machines (floating point). This is why the replicate is "independent", not a repeat. Roughly 3 min per run on a laptop; the full 15-run study takes about 10 min on 8 cores.
- **One real bug found and fixed (commit `8522bcb`):** `scripts/tournament.py` hung on macOS/Windows because it lacked a `__main__` guard. It never affected the published numbers (made on Linux). Do not run the tournament live from an unfixed checkout on a Mac.
- **Deck vs implementation differences to mention honestly:** the evader boundary penalty is a reward term not on slide 4; Q3 became "does self-play cycle?" instead of "who is the best?" and is one seed per run; logging is aggregate only (no raw observations/actions stored).
- **Observation and reward asymmetry** (evader cannot see tagger velocity; only the evader is penalised for leaving the arena) is the report's own explanation for the weak evader. It is a hypothesis; it was not tested.
- **`REPORT/report.pdf` cannot be rebuilt on this Mac** (fonts lack ≤ ≈ → ≥ ∈). Since the report was not edited, the PDF still matches `report.md`. If anyone edits the report, rebuild the PDF on a machine with proper fonts.

## 4. Assets already in the repo

`results/figures/`: `demo.gif`, `demo_vs_flee.gif`, `tournament_C_league_s0.png` (best single slide for Q3), `q1_q2_heldout.png` (best for Q1/Q2; matches both datasets' story), `learning_curves.png` (label overlap on the dashed baselines, cosmetic; needs the caveat in section 2), `forgetting.png`, `training_curves.png`, `generations/C_s0_gen{1,3,5,7,10}.gif` (nice for "strategies evolve" visuals).
The replicate's figures and CSVs are in the scratch directory only (not saved in the repo). If you want a "replicated" figure on a slide, regenerate with the commands in the plan `docs/superpowers/plans/2026-12-03-fix-results-affecting-issues.md` Task 4.

## 5. Suggested story arc (7–8 slides, ~5 min)

1. Title and the question (can two agents co-evolve?). 2. The game and setup (reuse deck slides 2 and 4). 3. Method: the generation loop + league (one diagram). 4. Q1 result: self-play beats fixed (`q1_q2_heldout.png`, both datasets agree). 5. Q2 result: league ≈ latest-only; the honest negative. 6. Q3: the tournament heatmap and the cycling (`tournament_C_league_s0.png`). 7. The evader never wins and why we think so (asymmetries). 8. What we verified (tests, independent replicate), limitations, responsible-AI and AI-use disclosure.
