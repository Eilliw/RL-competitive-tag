# Review findings

Audit of the repository against the pitch deck, with the status of each finding. All numbers refer to `results/` (15 runs, A/B/C × seeds 0–4, trained on macOS); `REPORT/report.md`, the README and the figures were updated to match, and `docs/review/check_report_numbers.py` recomputes the report's numbers from `results/eval/*.csv` (all checks pass).

Severity: **High** = the code is wrong or a headline claim is false; **Medium** = a claim is stronger than the evidence; **Low** = wording, docs, cosmetic.

| # | Sev | Where | Finding | Status |
|---|---|---|---|---|
| 1 | **High** | `scripts/tournament.py` | No `if __name__ == "__main__":` guard, and it starts a `multiprocessing.Pool` at import time. On macOS and Windows (spawn start method) every worker re-runs the script, which starts a runaway process storm; on Linux (fork) it works, which is why it was not noticed. `scripts/eval.py` already had the guard. | **Fixed** (commit `8522bcb`); `tests/test_script_imports.py` fails without the guard. The tournament now takes about 15 s per run on a Mac. |
| 2 | Medium | report §5.2/§5.3/§5.5/§6 (earlier text) | Claims that the study did not support: "the league helps robustness", "C taggers mostly hold (0.93 → 0.74)", "the fixed-opponent tagger ends below greedy", and the tournament numbers. With the regenerated results the league shows no difference (C−B +0.04 ± 0.11 overall, −0.03 ± 0.54 against flee), C ends at 0.31 against flee, A ends at 0.37 (equal to greedy) with one seed at 1.00, and the tournament numbers differ. | **Fixed**: report §5.2–§5.5 and §6 rewritten from `results/eval`. |
| 3 | Medium | Q1 conclusion | The self-play tagger advantage holds on the mixed held-out pool (B−A +0.34 ± 0.27, C−A +0.39 ± 0.34) but not against the flee evader alone (B−A −0.03 ± 0.52, C−A −0.06 ± 0.68). It comes from random and learned opponents. | **Documented** in report §5.3 and in the new figures `by_opponent.png` and `paired_differences.png`. |
| 4 | Low | `catmouse/env.py:88-89`; deck slide 4 | The evader's boundary penalty is a reward term the deck does not list, and it is also subtracted on the tag step. | Disclosed in README and report; not on the deck. |
| 5 | Low | `catmouse/selfplay.py:37-39`; deck slide 4 step 1 | Deck says "log observations, actions and rewards"; `LOG_FIELDS` holds only aggregate statistics. | Noted; not changed. |
| 6 | Low | deck slide 6 (Q3) vs report | Deck Q3 is "Who is the best?" (round-robin ranking); the report and README reframe it as "does self-play cycle?". The tournament is one seed per setup. | Stated in report §5.5 and §6. |
| 7 | Low | README | Run time was given as 4–8 minutes. | **Fixed**: about 3 minutes per run (Apple silicon), 15 runs in about 10 minutes on 8 cores. |
| 8 | Low | `results/eval/*.csv`, `results/logs/*.out` | The spec columns held absolute paths of the machine that produced them (`/Users/<name>/...`). | **Fixed**: `scripts/eval.py` and `scripts/tournament.py` now write repo-relative paths (`_path.relativize`); existing CSVs and logs were rewritten the same way; `tests/test_script_imports.py` checks that no CSV holds an absolute path. |
| 9 | Low | `results/figures/learning_curves.png` | The dashed-baseline labels overlapped the data. | **Fixed** in `scripts/make_figures.py` (white label background). |
| 10 | Low | `results/figures/learning_curves.png`, report §5.2 | Curves score agents against a scripted opponent; run A trained against exactly that opponent, so A's lines are in-distribution and B's and C's are not. | **Documented** in the report limitations and in the presentation notes. |
| 11 | Low | `REPORT/report.pdf` | Could not be rebuilt on a Mac with the default LaTeX font (no glyphs for ≤ ≈ → ≥ ∈). | **Fixed**: rebuilt with `pandoc report.md -o report.pdf --pdf-engine=xelatex -V mainfont="Arial Unicode MS" -V mainfontoptions="BoldFont=Arial Bold,ItalicFont=Arial Italic,BoldItalicFont=Arial Bold Italic"` (no missing characters). |
| 12 | Low | `.gitignore` | Has two uncommitted lines (`# results/logs`, `# results/runs`, both commented out), and `results/.DS_Store` is untracked. | Open; do not commit `.DS_Store`. |

## How the results were checked

- **Code against the deck:** read every module and mapped each deck claim to code (`walkthrough.md`, section 2).
- **Tests:** 15 pass (`.venv/bin/python -m pytest tests -v`): curriculum ramp, boundary penalty, Wilson interval, terminate-on-tag with ±10, step shaping and truncation, evader speed after reset, league sampling frequencies, scripted greedy vs flee tag rate, `run_match` determinism, checkpoint round trip, root final agents equal run C seed 0, and script imports without side effects.
- **Reproduction:** all 15 runs were trained again from scratch on the same machine and matched the regenerated `results/` (identical logs except `wall_time`). Training does not reproduce bit for bit across machines.
- **Numbers:** `docs/review/check_report_numbers.py` recomputes the report's baselines, held-out table, learning-curve values, paired differences, split by opponent type, tournament claims and forgetting numbers from the CSVs, and checks that no agent is scored against a policy trained with its own seed.

## Verified OK (no finding)

- Deck vs code: 1v1, no obstacles, 5 actions, 200-step cap, ±10 tag reward, ∓0.01 step reward, 0.7→1.3 curriculum, per-role 2×64 MLPs, PPO, alternating frozen-opponent training, per-generation checkpoints, 80/20 league, round-robin tournament, all four metrics.
- Environment table in the report (observation sizes 8 and 6, tagger size 0.075 / accel 3.0 / max_speed 1.0, evader 0.05 / 4.0 / 1.3).
- PPO truncation handling (bootstrap on cap, none on tag), normalised observations stored at collection time, league copies frozen with their own normaliser, learning-rate decay per role, t-critical value for 5 seeds.
- The final agents in the repo root are run C seed 0, final generation (`test_root_final_agents_are_run_C_seed0_final`).
- Held-out evaluation never scores an agent against a policy trained with its own seed (0 leaking rows); A, B and C face identical pools.
- Not verified: PPO internals were checked by code reading, not by an independent reimplementation.
