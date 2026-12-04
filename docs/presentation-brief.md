# Brief for the presentation-building agent: "Cat and Mouse"

Give this file to the agent together with the files in section 7. It contains facts and structure only. Use only the numbers and wording below; do not recompute, round differently, or invent results. If something is missing, leave a visible `[TODO: ...]` placeholder on the slide instead of guessing.

## 1. The job

Build a **PowerPoint deck (.pptx, 16:9)** for the CSCI 4922/5922 final project presentation on **December 4, 2026**. Presenters: **Guilherme Avila and Willie Chuter**. It follows our earlier pitch deck (`Cat_and_Mouse_Pitch.pptx`, 7 slides, Oct 19), so match its look (section 6) and reuse its slides 2 and 4 content where noted. Add speaker notes to every slide (2–4 sentences each, plain language, numbers copied from section 4).

## 2. The project in plain language

- Two small neural networks play 1-vs-1 tag on a 2D board (MPE2 "Simple Tag", Farama Foundation, no obstacles). The **tagger** tries to touch the **evader** as fast as possible; the **evader** tries to survive. A match ends on a tag or after **200 steps**.
- Each agent sees a short vector of positions and velocities (tagger 8 numbers, evader 6 numbers), chooses one of **5 actions** (stay, left, right, down, up), and is a small MLP (two hidden layers of 64, tanh) trained with **PPO** in PyTorch.
- **Rewards:** tag = +10 tagger / −10 evader; each step = −0.01 tagger / +0.01 evader. Only the evader is also penalised for leaving the arena (|x| or |y| > 0.9).
- **Curriculum:** the evader's max speed ramps from 0.7 to 1.3 over generations 1–5, then stays at 1.3. All evaluation is at full speed (1.3).
- **One generation:** train the tagger for 50 PPO updates against a frozen evader, save a checkpoint; then train the evader for 50 updates against a frozen tagger, save a checkpoint. A run is 10 generations, about 2.05M environment steps, about 3 minutes on a laptop CPU.

**Three training setups (each run with 5 seeds, 0–4, 15 runs total):**

| Setup | Name in figures | Opponent used for training |
|---|---|---|
| A | A · fixed | a scripted opponent that never changes (flee evader for the tagger, greedy tagger for the evader) |
| B | B · self-play (latest) | always the newest checkpoint of the other role |
| C | C · self-play + league | 80% newest checkpoint, 20% a random older checkpoint |

**Scripted agents:** *random* (uniform actions); *greedy* tagger (moves toward the evader); *flee* evader (moves away from the tagger, avoids the walls).

**Research questions (use this wording on slides, not "Q1/Q2/Q3"):**
1. Does self-play beat training against a fixed opponent?
2. Does a league of older opponents beat always facing the newest one?
3. Does self-play keep making progress, or does it cycle? (every tagger generation vs every evader generation)

**Evaluation:** final agents play a shared held-out pool (scripted agents plus the final agents of other seeds), 200 episodes per pairing, fixed evaluation seeds. Tagger score = tag rate; evader score = survival rate (1 − tag rate). Reported as mean over 5 seeds with a 95% t-interval; "paired difference" = per-seed difference between two setups on the same pool. Also measured: time to capture (steps, tagged episodes only), evader survival time (steps), win rate of the final agent against its own earlier generations.

**Responsible AI and disclosure (needs its own closing slide content):** simulation only, no real-world tracking or autonomous deployment; limitations are documented (reward design, overfitting to training partners, compute); Claude (Anthropic) was used as a coding and writing assistant (scaffold and debug code, plotting code, draft the report); all code was reviewed, all experiments run by the authors, and numbers in the report were checked against `results/eval/*.csv`. Credits: MPE2 / PettingZoo (Farama Foundation); PPO structure follows CleanRL `ppo.py` (Huang et al., MIT); PyTorch, NumPy, pandas, Matplotlib, imageio.

## 3. Slide structure (8 slides, about 5 minutes; presenters may trim)

| # | Slide title (suggested) | Content | Asset |
|---|---|---|---|
| 1 | Cat and Mouse | Title, subtitle "Co-evolving pursuit and evasion agents through self-play", names, course, date, "Simple Tag arena (MPE2)", tagger and evader icons | `demo.gif` first frame or small still |
| 2 | The game | Rules, 5 actions, observation sizes, rewards, 200-step cap, curriculum. Reuse pitch slides 2 and 4 wording | none, or diagram |
| 3 | How the agents train | The generation loop (tagger vs frozen evader, then evader vs frozen tagger, save, repeat) and the three setups A / B / C. One diagram | build as shapes |
| 4 | Does self-play beat a fixed opponent? | The tag-rate numbers by opponent type from section 4 and the figure | `by_opponent.png` (main); backups `paired_differences.png`, `q1_q2_heldout.png` |
| 5 | Does a league help? | Research-question-2 numbers and the figure | `final_vs_flee.png` |
| 6 | Generation vs generation | The tournament heatmap, labelled "one seed (run C, seed 0)"; one-line explanation of how to read it (rows = tagger generation, columns = evader generation, darker = higher tag rate) | `tournament_C_league_s0.png` |
| 7 | Behaviour and training | Short clip(s) of agents plus the training-loss chart | `demo.gif`, `generations/C_s0_gen{1,3,5,7,10}.gif`, `loss_curves.png` |
| 8 | Limitations, ethics and AI disclosure | Content from the "Responsible AI" paragraph above plus the limitations in section 5 | none |

Optional backup slides after slide 8 (title them "Backup"): `learning_curves.png`, `forgetting.png`, `training_curves.png`, `tournament_B_latest_s0.png`, baselines table (section 4).

## 4. Numbers you may quote (all from `results/eval/*.csv`; mean over 5 seeds, ± is the 95% interval)

**Scripted baselines, tag rate (200 episodes):** random tagger vs random evader 0.18; random vs flee 0.025; greedy vs random 1.00; greedy vs flee 0.37.

**Held-out pool, final agents:**

| Setup | Tagger tag rate | Tagger time to capture (steps) | Evader survival rate | Evader survival time (steps) |
|---|---|---|---|---|
| scripted | 0.29 ± 0.01 | 20.8 | 0.68 ± 0.03 | 154.8 |
| A · fixed | 0.47 ± 0.31 | 65.6 | 0.28 ± 0.08 | 83.5 |
| B · self-play (latest) | 0.81 ± 0.06 | 38.7 | 0.31 ± 0.04 | 92.5 |
| C · self-play + league | 0.86 ± 0.09 | 35.6 | 0.34 ± 0.04 | 96.9 |

**Paired differences in tagger tag rate** (these are what `paired_differences.png` plots):

| Comparison | All held-out opponents | Against the flee evader only |
|---|---|---|
| B − A | +0.34 ± 0.27 | −0.03 ± 0.52 |
| C − A | +0.39 ± 0.34 | −0.06 ± 0.68 |
| C − B | +0.04 ± 0.11 | −0.03 ± 0.54 |

**Final tagger tag rate by opponent type** (what `by_opponent.png` plots; mean over 5 seeds, per-seed dots in the figure): against the flee evader A 0.37, B 0.34, C 0.31; against the random evader A 0.32, B 0.73, C 0.70; against learned evaders (final agents of other seeds) A 0.49, B 0.86, C 0.92. Scripted greedy tagger for reference: 0.37 vs flee, 1.00 vs random, 0.23 vs the same learned evaders.

**Final tagger vs the flee evader, per seed (0–4)** (what `final_vs_flee.png` plots): A 0.14, 0.16, 0.32, 0.24, 1.00 (mean 0.37); B 0.44, 0.53, 0.24, 0.20, 0.32 (mean 0.34); C 0.08, 0.17, 0.36, 0.84, 0.08 (mean 0.31). Greedy tagger vs flee for reference: 0.37.

**Learning curves, tag rate against the flee evader (mean of 5 seeds):** generation 3: A 0.07, B 0.85, C 0.97. Generation 10: A 0.37, B 0.33, C 0.31. B's highest value is 0.87 (generation 4); C's is 0.97 (generation 3).

**Forgetting check, final agent vs its own earlier generations:** final tagger mean win rate B 0.93, C 0.95 (worst case 0.72); final evader mean win rate B 0.26, C 0.23 (worst case 0.14 for B, 0.00 for C).

**Tournament, run C seed 0 (10 × 10 matrix):** each tagger generation T_i against the previous evader E_(i−1): at least 0.99 for every i. Row averages T1 to T10: 0.57, 0.56, 0.81, 0.86, 0.85, 0.85, 0.99, 0.97, 1.00, 1.00. T7 to T10 score at least 0.88 against every evader generation. Lowest cell: T1 vs E4 = 0.30. Run B seed 0 (backup): T7 to T10 minimum 0.45.

**Delivered agents** (`tagger_final.pt`, `evader_final.pt` = run C, seed 0, final generation): tagger vs its own evader: tag rate 0.99, time to capture 28.4, survival time 30.1. The same tagger vs flee: 0.085; vs random: 0.635.

**Run cost:** about 3 minutes per run on a laptop CPU; 15 runs about 10 minutes on 8 cores. 13 automated tests pass.

## 5. Statements for the limitations slide (copy as written)

- 5 seeds per setup: intervals are wide.
- Each run is about 2M environment steps (about 1M per role).
- The tournament is one seed per setup.
- The evader cannot see the tagger's velocity, and only the evader is penalised for leaving the arena. We kept both as designed and did not test their effect.
- The speed curriculum is a fixed schedule applied to the evader only; it was not ablated.
- Agents act by sampling from their policy (fixed random seeds), as trained.
- The learning-curve figure (backup) scores setup A against the opponent it trained on; B and C never trained against it.
- Training reproduces exactly for a given seed on one machine, and differs across machines.

## 6. Visual style (match the pitch deck)

16:9, Calibri. Palette: deep purple `#523A9E` (titles, accents), brighter purple `#6A4BC6`, teal `#279E91` (secondary accent), ink `#201B30` (body text), muted grey-purple `#59536B` (captions), pale lavender `#F1EDF8` (panels) and `#DCD7E8` (lines). White or lavender background. One idea per slide, large figures (figures should fill at least half the slide), short titles, no more than 3 bullets per slide. Put the source in a small caption under each figure: "5 seeds, mean ± 95% CI" where the figure shows intervals. Do not restyle, crop or re-plot the supplied figures. In the three setup colours the figures use blue = A, orange = B, violet = C; reuse those if you draw anything that refers to setups.

## 7. Files to attach

From `results/figures/`: `by_opponent.png`, `paired_differences.png`, `final_vs_flee.png`, `tournament_C_league_s0.png`, `loss_curves.png`, `demo.gif`, `generations/C_s0_gen1.gif`, `C_s0_gen3.gif`, `C_s0_gen5.gif`, `C_s0_gen7.gif`, `C_s0_gen10.gif`; backups: `q1_q2_heldout.png`, `learning_curves.png`, `forgetting.png`, `training_curves.png`, `tournament_B_latest_s0.png`, `demo_vs_flee.gif`.
Also: `Cat_and_Mouse_Pitch.pptx` (style and slides 2 and 4 wording), and optionally `REPORT/report.pdf` for background.

Note on the GIFs: PowerPoint plays an inserted GIF only in slideshow mode. If the clip cannot be embedded, show its still and add `[TODO: play results/figures/demo.gif]` in the speaker notes.

## 8. Open items for the presenters (do not decide these yourself)

- Talk length and slide limit (this plan assumes about 5 minutes and 8 slides).
- Who presents which slide.
- Whether slide 7 shows `demo.gif` only or also `demo_vs_flee.gif`.
