# Notes for the presentation plan (Dec 4)

**Data source for every slide: `results/`** (15 runs: setups A, B, C × seeds 0–4, trained on macOS; evaluations, figures and GIFs regenerated from them). Every number below comes from `results/eval/*.csv`. **`REPORT/report.md` / `report.pdf` quote an earlier run of the same experiment and were deliberately not edited, so their numbers differ from `results/`. Do not copy numbers from the report onto slides** (section 4 lists the sentences that disagree).

Setups: **A** = trained against a fixed scripted opponent; **B** = self-play against the newest opponent only; **C** = self-play with a league (80% newest, 20% older checkpoints). "Flee" = the scripted evader, "greedy" = the scripted tagger.

## 1. Safe to claim

| Claim | Numbers (5 seeds, mean ± 95% CI) |
|---|---|
| **Self-play taggers beat the fixed-opponent tagger** on the mixed held-out pool (scripted agents + learned agents from other seeds) | tag rate A 0.47 ± 0.31 · B 0.81 ± 0.06 · C 0.86 ± 0.09. Paired gain over A: B−A +0.34 ± 0.27, C−A +0.39 ± 0.34 (both intervals exclude 0) |
| They also catch faster | mean time to capture: A 65.6 · B 38.7 · C 35.6 steps (scripted greedy tagger: 20.8) |
| **League vs latest-only: no overall difference** | C−B +0.04 ± 0.11 (tagger); evader C−B +0.02 ± 0.06 |
| **No learned evader matches the scripted flee evader** | survival rate A 0.28 · B 0.31 · C 0.34 vs scripted 0.68; survival time 84 / 93 / 97 steps vs 155 |
| **Self-play taggers learn fast** (tag rate vs the flee evader, mean of 5 seeds; B and C never train against it) | generation 3: A 0.07, B 0.85, C 0.97. Peak: B 0.87 (gen 4), C 0.97 (gen 3) |
| **Each tagger generation beats the previous evader about every time** (tournament diagonal, run C seed 0) | T_i vs E_(i−1) ≥ 0.99 for every i |
| **Later taggers dominate in run C seed 0** | T7–T10 score ≥ 0.88 against every evader generation |
| **Final taggers keep beating their own earlier evaders; final evaders do not** (forgetting check) | final tagger mean win rate B 0.93, C 0.95 (worst case 0.72); final evader B 0.26, C 0.23 (worst 0.14 / 0.00) |

## 2. Say with care (what to say instead of the stronger claim)

| Tempting claim | What the data supports | Slide wording |
|---|---|---|
| "The league makes agents more robust" | Against the **flee evader alone**, C−B = −0.03 ± 0.54. By generation 10 the mean tag rate vs flee is A 0.37, B 0.33, C 0.31. Per seed, C is bimodal: 0.08, 0.17, 0.36, 0.84, 0.08 (one seed holds, four collapse). | "League vs latest-only: no overall difference, and no robustness benefit against an unfamiliar scripted evader (`final_vs_flee.png`)." An honest negative result fits the project's own question. |
| "Self-play beats fixed-opponent training against every opponent" | True on the **mixed pool**. Against flee alone: B−A −0.03 ± 0.52, C−A −0.06 ± 0.68. The gain comes from learned opponents, which A never trained against. | Say "mixed pool of scripted and learned opponents" (`paired_differences.png` shows both panels). |
| "The fixed-opponent tagger can't learn" | Slower and seed-dependent, not stuck: mean vs flee at generation 10 is 0.37 (equal to greedy's 0.37); seed 4 reached 1.00. Per seed: 0.14, 0.16, 0.32, 0.24, 1.00. | "Self-play learns faster (gen 3: 0.85–0.97 vs 0.07)." Do not say "more reliably": seed spread is A 0.14–1.00, B 0.20–0.53, C 0.08–0.84. Sparse reward is a hypothesis, untested. |
| "Taggers keep getting better" | Against the flee evader, taggers peak early and then fall (B 0.87 → 0.33, C 0.97 → 0.31 by generation 10). That coincides with the evader reaching full speed after generation 5, which is a hypothesis, not tested. | "Against the scripted evader, tagger quality peaks around generations 3–4; against the co-evolved evader it keeps winning." |
| "The tournament shows rock-paper-scissors cycles" | **One seed per run.** Run C seed 0: T1–T6 swing (e.g. T4 vs E4 0.56, T5 vs E5 0.45, T6 vs E6 0.60; lowest cell T1 vs E4 0.30) while T7–T10 do not. Run B seed 0: later taggers still swing (T7–T10 minimum 0.45). | "In the seed we ran the tournament for, mid-generation taggers beat some evaders and lose to others." Do not generalise to all seeds. |
| The delivered `tagger_final.pt` (run C seed 0) as "the best tagger" | It beats its own evader 0.99 but the flee evader only 0.085 and a random evader 0.635. `demo_vs_flee.gif` shows it mostly failing. | Present it as "co-evolved with its partner"; show `demo.gif`, not `demo_vs_flee.gif`, unless the point is the gap. |
| `learning_curves.png` evader panel ("A is best") | A's curves are measured against the opponent A trained on; B and C never saw it. | If used, add: "A trained on this opponent; B and C did not." |

## 3. Process facts a grader may ask about

- **Reproducibility:** training is reproducible for a given seed on one machine (logs match except wall time); it differs across machines (floating point). About 3 min per run on a laptop; the full 15-run study takes about 10 min on 8 cores; the tournament takes about 15 s.
- **Bug found and fixed (commit `8522bcb`):** `scripts/tournament.py` hung on macOS/Windows because it lacked a `__main__` guard. Do not run it live from an unfixed checkout on a Mac. Tests now cover it (`tests/test_script_imports.py`).
- **Deck vs implementation, to mention honestly:** the evader boundary penalty is a reward term not on slide 4; the tournament is run for one seed per setup; logging is aggregate only (no raw observations/actions stored).
- **Environment asymmetry:** the evader cannot see the tagger's velocity (6-d vs 8-d observation) and only the evader is penalised for leaving the arena. It is the likely reason the evader is the weaker role; not tested.
- **`REPORT/report.pdf` cannot be rebuilt cleanly on this Mac** (fonts lack ≤ ≈ → ≥ ∈). If anyone edits the report, rebuild the PDF on a machine with proper fonts.
- **Tests:** 13 pass (`.venv/bin/python -m pytest tests -v`).

## 4. Report sentences that disagree with `results/` (do not reuse)

| Report says | `results/` says |
|---|---|
| §5.3 held-out table: tagger 0.51 / 0.80 / 0.79, evader 0.35 / 0.36 / 0.30, scripted evader 0.58 | tagger 0.47 / 0.81 / 0.86, evader 0.28 / 0.31 / 0.34, scripted evader 0.68 |
| "the league helps robustness"; "C taggers mostly hold (0.93 → 0.74)" | C vs flee: peak 0.97, generation 10: 0.31; C−B vs flee −0.03 ± 0.54 |
| "A improves only slowly ... ends below greedy (0.28)" | A ends at 0.37 (equal to greedy); one seed reached 1.00 |
| §5.5 tournament numbers (T3 beats E5–E10 at 0.89–0.98; T6–T10 only 0.41–0.66 vs E3; T1 mean 0.50) | run C seed 0: T7–T10 ≥ 0.88 vs every evader; T1 row mean 0.57 |
| §5.4 forgetting: final taggers 0.94 (B), 0.93 (C) | 0.93 (B), 0.95 (C) |
| §4 "a full run takes 4–8 minutes" | about 3 min on this Mac (8 in parallel) |

## 5. Assets in `results/figures/`

| File | Use |
|---|---|
| `paired_differences.png` | The one-slide summary of "does self-play help / does the league help": two panels (all opponents, flee only), per-seed circles show the spread |
| `final_vs_flee.png` | The honest picture for the league: one dot per seed against the flee evader |
| `loss_curves.png` | Training health. Value loss (log scale) falls then plateaus; policy loss is near 0 by construction (advantages are normalised) and goes to 0 because the learning rate decays to 0, so it is **not** evidence of convergence |
| `q1_q2_heldout.png` | Held-out tag rate and survival by setup, with per-seed dots (the filename is the teammate's; the title text carries "Q1/Q2" jargon, so say "self-play vs fixed" and "league vs latest-only" aloud) |
| `tournament_C_league_s0.png` | The best single slide for the generation-vs-generation story (one seed; its title says "Q3") |
| `learning_curves.png`, `forgetting.png`, `training_curves.png` | Supporting slides; see the care points above |
| `demo.gif`, `demo_vs_flee.gif`, `generations/C_s0_gen{1,3,5,7,10}.gif` | Behaviour clips; the generation GIFs assume "generation N" = that generation's tagger vs that generation's evader |

## 6. Suggested story arc (7–8 slides, about 5 min)

1. Title and question: can two agents co-evolve? 2. The game and setup (deck slides 2 and 4). 3. Method: the generation loop and the league (one diagram). 4. Does self-play help? `paired_differences.png`: yes on a mixed pool, with the flee-only caveat. 5. Does the league help? `final_vs_flee.png`: no overall difference, an honest negative. 6. Generation vs generation: the tournament heatmap, shown as one seed. 7. The evader never wins and why we think so (asymmetries); `loss_curves.png` as the training-health slide if time. 8. What we verified (tests, an independent rerun), limitations, responsible AI and AI-use disclosure.
