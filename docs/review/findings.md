# Review findings

> **Important (added after the results were regenerated, commit `HEAD` of this branch):** `results/`, `tagger_final.pt` and `evader_final.pt` now hold data regenerated on macOS (identical to the "replicate" numbers below). **`REPORT/report.md`, `REPORT/report.pdf` and the figures embedded in the PDF still quote the teammate's original run**, so the report and `results/` now disagree (24 of the 33 checks in `check_report_numbers.py` fail by design). The original files are at commit `7e47eca` (for example `git show 7e47eca:results/eval/heldout.csv`). For slides, use ONE dataset consistently: either the original figures/numbers with the caveats below, or the regenerated ones, never a mix.

Severity: **High** = the code is wrong or a headline claim is false; **Medium** = a claim is stronger than the evidence, or a result did not reproduce; **Low** = wording, docs, cosmetic.
One High (finding 10, tournament script on macOS/Windows; **fixed** in commit `8522bcb`, no result was wrong). Three Medium (11, 12 and the replicate verdict below): claims in the report that an independent replicate does not support. Per the user's instruction the report itself is **not** being changed; see `presentation-notes.md` for how to word the slides.

| # | Sev | Where | Finding | Evidence |
|---|---|---|---|---|
| 1 | Low | `REPORT/report.md` §5.5 (rock-paper-scissors bullet 2) | Says "T6–T10 ... only 0.41–0.66 against E3". In run C seed 0, T6 vs E3 is **0.88**; only T7–T10 (0.66, 0.64, 0.43, 0.41) fall in that range. Fix: write "T7–T10". | `results/eval/tournament_C_league_s0.csv`, row `t_gen=6,e_gen=3`; `check_report_numbers.py` (the one expected FAIL) |
| 2 | Low | `catmouse/env.py:88-89`; deck slide 4 | The evader's boundary penalty is a reward term the deck does not list, and it is also subtracted on the tag step (evader tag reward = −10 − penalty). Disclosed in README/report, but not on slide 4. | code read |
| 3 | Low | `catmouse/selfplay.py:37-39`; deck slide 4 step 1 | Deck says "log observations, actions and rewards". `LOG_FIELDS` has only aggregate stats (tag_rate, ep_len, ep_return, losses, lr, wall_time), no raw observations or actions. | code read |
| 4 | Low | deck slide 6 (Q3) vs report §1/§5.5 | Deck Q3 is "Who is the best?" (round-robin ranking). Report/README reframe it as "does self-play cycle?". The tournament is run for **one seed each** of C and B (report §6 admits this). | `scripts/tournament.py`, report §5.5/§6 |
| 5 | Low | `README.md` line 23 | README says one 2M-step run takes about 4–8 min on one core. The committed logs show 8.1 (A), 8.8 (B), 9.7 (C) min for seed 0; our fresh runs on an Apple-silicon Mac (3 in parallel) took 2.6, 2.8, 3.0 min. The number is machine-dependent; say "3–10 min depending on the machine". | `train_log.csv` `wall_time`, via `check_rerun.py results 0` and `check_rerun.py <rerun>/results 0` |
| 6 | Low | `results/eval/*.csv` | Spec columns hold absolute paths from the authors' Linux machine (`/home/claude/cat-and-mouse/...`; 540 occurrences in `heldout.csv`). Harmless, but the paths do not exist on any other machine. | `grep -c "/home/claude" results/eval/heldout.csv` |
| 7 | Low | `results/figures/learning_curves.png` | The dashed-baseline labels ("greedy vs flee = 0.37" / "= 0.63") are drawn on top of the data: in the right panel the text sits on the line and is partly unreadable. Cosmetic, but this figure is a likely slide. | viewed the PNG |
| 8 | Low | `results/figures/learning_curves.png`, report §5.2 | Interpretation caveat: curves score each agent against a **scripted** opponent. Run A trained against exactly that opponent, so A's lines are in-distribution while B/C's are out-of-distribution. This makes the tagger result stronger (B/C beat flee without ever training on it) but makes the right panel's "A evader is best (0.80)" unsurprising. The report's wording is accurate; just do not present the evader panel as "A evaders are better". | viewed the PNG; `catmouse/selfplay.py:64-65` |
| 9 | Low | repo state | `Cat_and_Mouse_Pitch.pdf`, `docs/` and `tests/` are untracked (`git status --short`). Decide what to commit before submitting. `REPORT/report.pdf` (693 KB) and the root `tagger_final.pt` / `evader_final.pt` exist and are tracked. | `git status --short` |
| 10 | **High** | `scripts/tournament.py` (whole file, top level); README "Reproduce everything" step 2 | The script has no `if __name__ == "__main__":` guard and calls `run_jobs` (a `multiprocessing.Pool`) at import time. On macOS and Windows, Python starts workers with *spawn*, which re-imports the script, so every worker re-runs the tournament and tries to start its own pool: a runaway process storm (load average hit 22 on 10 cores; it never finishes). Works on Linux (fork), which is why the authors never saw it. `scripts/eval.py` has the guard and is fine. **Fix:** indent everything from `ap = argparse.ArgumentParser()` down under `if __name__ == "__main__":`. Results in the repo are unaffected (generated on Linux). Anyone re-running the Q3 tournament on a Mac will hang their machine. | Reproduced on this Mac; killed the processes. Verified the fix in a scratch copy only: 100 pairings finish in about 30 s with the guard. The repo file was not modified. |
| 11 | Medium | `REPORT/report.md` §5.3 "Q2 ... the league helps robustness"; §5.2 "C taggers mostly hold" | Not reproduced on a fresh seed-0 retrain. Fresh run (this Mac): both B and C taggers beat the flee evader at 0.94–1.00 around generations 2–4 (so the Q1 result reproduces strongly), then both collapse; at generation 10 vs flee B = 0.34, **C = 0.10** (committed seed 0: B 0.94, C 0.80 on the held-out set). The report already calls the C-vs-B-against-flee effect "suggestive" (+0.41 ± 0.51, interval includes 0, bimodal B seeds), so this is consistent with the report's own numbers, but one seed per run cannot support "the league helps". **Presenting advice:** say "no overall difference; the league's robustness benefit is suggestive, not significant". | `docs/review/check_rerun.py` output below; per-generation table in the rerun section |
| 12 | Medium | `REPORT/report.md` §5.2 ("A ... ends below greedy"), §6 ("fixed-opponent tagger failure is a reward-design issue") | The fixed-opponent tagger (run A) is slow and **seed-dependent**, not reliably weak. In the independent replicate its mean tag rate vs flee at generation 10 is 0.37 (= greedy's 0.37; committed seeds: 0.28), and on seed 4 it reached **1.00**. The "A is weak" part of Q1 is therefore about speed and consistency, while the Q1 *tagger* conclusion (self-play beats fixed) still replicates on the mixed held-out pool (B−A +0.34 ± 0.27, C−A +0.39 ± 0.34) but **not against the flee evader alone** (replicate B−A −0.03 ± 0.52, C−A −0.06 ± 0.68; original C−A +0.48 ± 0.23). | `docs/review/check_rerun.py` seed 4: R1 and R3 FAIL, per-seed table below |
| 13 | Low | `REPORT/report.pdf` | Cannot be rebuilt cleanly on this Mac: the default LaTeX font has no glyphs for ≤ ≈ → ≥ ∈ (8 broken characters; the committed PDF has 0). Any future edit to `report.md` must be rebuilt on a machine with suitable fonts (the authors' Linux setup), or the PDF goes stale. | `pandoc report.md -o x.pdf --pdf-engine=xelatex` then `pdftotext x.pdf - | grep -c "�"` |

## One-seed rerun (seed 0, fresh training on this Mac: Python 3.13.17, torch 2.15.0, 3 runs in parallel)

Isolated copy of the code; nothing in the repo's `results/` was touched. Each run took 2.6–3.0 min.

```
PASS  R1 fixed-opponent tagger stays weak vs flee at gen 10: A=0.17 (report 0.28 mean)
PASS  R2 self-play taggers beat flee at some generation: B peak=0.96, C peak=1.00 (report ~0.93)
PASS  R3 self-play tagger beats fixed tagger vs scripted evaders: A=0.14 B=0.59 C=0.36 (report: B-A=+0.29, C-A=+0.28)
PASS  R4 B_latest: every T_i catches E_(i-1) >= 0.9: min=1.00 (report 0.98-1.00)
PASS  R4 C_league: every T_i catches E_(i-1) >= 0.9: min=0.99 (report 0.98-1.00)
PASS  R5 final evaders lose to most earlier taggers (tag rate > 0.5): mean tag rate vs earlier taggers: B=0.79 C=0.73
INFO  wall time A_fixed_s0: 2.6 min / B_latest_s0: 2.8 min / C_league_s0: 3.0 min
ALL DIRECTIONAL CHECKS PASSED
```

Tagger tag rate vs the flee evader, by generation (fresh seed 0, 100 episodes per point):

| run | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 | g10 |
|---|---|---|---|---|---|---|---|---|---|---|
| A fixed | 0.04 | 0.04 | 0.03 | 0.04 | 0.05 | 0.04 | 0.04 | 0.12 | 0.14 | 0.17 |
| B latest | 0.55 | 0.86 | 0.94 | 0.96 | 0.59 | 0.82 | 0.16 | 0.13 | 0.25 | 0.34 |
| C league | 0.55 | 1.00 | 1.00 | 0.91 | 0.71 | 0.56 | 0.23 | 0.28 | 0.11 | 0.10 |

What reproduced: self-play creates strong taggers far beyond the fixed-opponent tagger (Q1); each tagger generation beats the previous evader about 100% of the time; final evaders lose to most earlier taggers; learned evaders survive 0.75–0.81 against the greedy tagger (above the 0.63 of the scripted flee evader). What did not: the league advantage (finding 11). The direction of the evader result (no learned evader beats the scripted one) was not directly retested; it rests on the committed 5-seed held-out data.

## Independent 5-seed replication (seeds 0–4 retrained from scratch on this Mac, fixed code, Python 3.13.17 / torch 2.15.0)

All 15 runs finished with no errors (about 3 min each, 8 in parallel). Training is reproducible for a given seed on one machine (two seed-0 runs gave `train_log.csv` files identical in every column except `wall_time`), but not across machines (this Mac vs the committed Linux runs differ). The fixed `tournament.py` finished in 14 s per run on this Mac (before the fix it never finished). Output of `docs/review/compare_replicate.py`:

```
Paired differences over seeds (mean_diff, 95% CI half-width):
  role          comparison  committed       replicate
tagger  B_latest - A_fixed  0.29 ± 0.15     0.34 ± 0.27
tagger  C_league - A_fixed  0.28 ± 0.21     0.39 ± 0.34
tagger C_league - B_latest -0.01 ± 0.14     0.04 ± 0.11
evader  B_latest - A_fixed  0.01 ± 0.13     0.03 ± 0.10
evader  C_league - A_fixed -0.05 ± 0.10     0.05 ± 0.05
evader C_league - B_latest -0.07 ± 0.14     0.02 ± 0.06

Tagger tag rate vs the FLEE evader only (paired over seeds):
  C-B: committed +0.41 ± 0.51   replicate -0.03 ± 0.54
  per-run mean vs flee: committed A 0.27 / B 0.34 / C 0.75   replicate A 0.37 / B 0.34 / C 0.31
```

Final tagger vs flee, per replicate seed: A = 0.14, 0.16, 0.32, 0.24, **1.00**; B = 0.44, 0.53, 0.24, 0.20, 0.32; C = 0.08, 0.17, 0.36, **0.84**, 0.08 (C is bimodal: one seed holds, four collapse).
Mean tagger tag rate vs flee by generation (5 replicate seeds), gens 1 to 10: A 0.03 0.05 0.07 0.11 0.20 0.27 0.30 0.34 0.38 0.37; B 0.26 0.53 0.85 0.87 0.67 0.59 0.35 0.33 0.31 0.34; C 0.26 0.87 0.97 0.84 0.68 0.64 0.41 0.42 0.33 0.31.
Held-out score (tagger tag rate / evader survival), replicate: tagger A 0.47, B 0.81, C 0.86; evader A 0.28, B 0.31, C 0.34, scripted flee evader 0.68 (committed: tagger 0.51 / 0.80 / 0.79; evader 0.35 / 0.36 / 0.30; scripted 0.58).

**Verdict per claim.** Reproduced: self-play taggers beat the fixed-opponent tagger on the mixed held-out pool (Q1, CIs exclude 0 in both datasets; not against flee alone); no overall B-vs-C difference (Q2 overall); no learned evader matches the scripted flee evader; every tagger generation beats the previous evader (R4 passes on both tournaments). The specific T7–T10 vs E3 dip in the report is a single-seed observation: in the replicate (C seed 0) T7–T10 beat E3 at 0.99–1.00. Note the one-seed rerun section above used 100 episodes for `curves` while the replicate used 200, so seed-0 numbers differ slightly between the two (e.g. gen-10 vs flee, B 0.34 / C 0.10 vs 0.44 / 0.08) even though the trained agents are the same. **Not reproduced:** the league advantage against the flee evader (finding 11: +0.41 ± 0.51 became −0.03 ± 0.54) and "C taggers mostly hold" (C's generation-10 rate vs flee is 0.31, not 0.74). Directional checks `R1` to `R5` pass on seeds 0–3; seed 4 fails R1/R3 because run A learned the flee evader (finding 12).

## Verified OK (no finding)

- Deck vs code: 1v1, no obstacles, 5 actions, 200-step cap, ±10 tag reward, ∓0.01 step reward, 0.7→1.3 curriculum, per-role 2×64 MLPs, PPO, alternating frozen-opponent training, per-generation checkpoints, 80/20 league, round-robin tournament, all four metrics.
- Environment table in the report (observation sizes 8/6, tagger size 0.075 / accel 3.0 / max_speed 1.0, evader 0.05 / 4.0 / 1.3).
- PPO truncation handling (bootstrap on cap, none on tag), normalised observations stored at collection time, league copies frozen with their own normaliser, LR decay per role, t-critical value for 5 seeds.
- Final agents in the repo root are run C seed 0 final, and reproduce exactly on this Mac (tag rate 0.805 vs flee, 0.785 vs random).
- Held-out evaluation never scores an agent against a policy trained with its own seed (0 leaking rows); A/B/C face identical pools.
- 11 unit tests pass (`tests/test_catmouse.py`).
