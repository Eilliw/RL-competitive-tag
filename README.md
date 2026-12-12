# Cat and Mouse — Competitive Self-Play in MPE2 Simple Tag

CSCI 4922/5922 Final Project · Guilherme Loges & Willie Chuter

We co-evolve a pursuer (**tagger**) and an evader with PPO in a 1-vs-1 version of
[MPE2](https://mpe2.farama.org/) Simple Tag and ask:

- **Q1.** Does self-play produce stronger agents than training against a fixed scripted opponent?
- **Q2.** Does a league (80% latest opponent / 20% older checkpoints) beat latest-only self-play?
- **Q3.** Does self-play make real progress, or does it cycle? (generation-vs-generation tournament)

**Final report:** [`REPORT/report.pdf`](REPORT/report.pdf) has the results, plots and discussion. A plain-language tour of the code is in [`docs/review/walkthrough.md`](docs/review/walkthrough.md).

![demo](results/figures/demo.gif)

**Generation 1 vs generation 10:** [`results/figures/gen1_vs_gen10.gif`](results/figures/gen1_vs_gen10.gif) shows the run C seed 0 generation-1 tagger (left) and generation-10 tagger (right), each chasing the generation-10 evader from the same start.

![gen1 vs gen10](results/figures/gen1_vs_gen10.gif)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.11 (required by mpe2 1.2.0)
pip install -r requirements.txt
```

Everything runs on CPU. One 2M-step training run takes about 3 minutes on one core (Apple silicon); the 15 runs take about 10 minutes with 8 in parallel. Training is reproducible for a given seed on one machine but differs slightly across machines.
Tested with Python 3.13, torch 2.15, mpe2 1.2.0 and pytest 9.2.

## Reproduce everything

```bash
# 0. smoke test (a few seconds) and unit tests
python -m pytest tests
python scripts/train.py --config configs/smoke.yaml --seed 0 --out /tmp/smoke

# 1. train the 15 runs (A/B/C x seeds 0-4)
for s in 0 1 2 3 4; do for c in A_fixed B_latest C_league; do
  python scripts/train.py --config configs/$c.yaml --seed $s
done; done

# 2. evaluate (writes results/eval/*.csv)
python scripts/eval.py baselines     # scripted lower bounds
python scripts/eval.py curves        # every checkpoint vs scripted opponents
python scripts/eval.py heldout       # Q1/Q2: finals vs shared held-out pool
python scripts/eval.py forgetting    # finals vs own earlier generations
python scripts/tournament.py --run results/runs/C_league_s0   # Q3 heatmap
python scripts/tournament.py --run results/runs/B_latest_s0   # (comparison)

# 3. figures + demo
python scripts/make_figures.py       # also writes the summary_*.csv files used in the report
python scripts/render_demo.py --tagger tagger_final.pt --evader evader_final.pt --out results/figures/demo.gif
```

Single match between any two agents (`random`, `greedy`, `flee`, or a `.pt` checkpoint):

```bash
python scripts/eval.py match --tagger tagger_final.pt --evader flee
```

## Final agents

`tagger_final.pt` and `evader_final.pt` in the repo root are the final generation of
run **C (self-play + league), seed 0**. Load them with:

```python
from catmouse.policies import ActorCritic
tagger = ActorCritic.load("tagger_final.pt")
action = tagger.act(obs_batch)   # obs_batch: (N, 8) float array -> (N,) int actions
```

## Repo layout

```
configs/      one YAML per experiment (base.yaml holds the frozen hyperparameters)
catmouse/
  env.py        TagWrapper: terminate-on-tag, step shaping, speed curriculum, VecTag
  policies.py   2x64 tanh actor-critic per role + running obs normalisation, checkpoint I/O
  scripted.py   random, greedy-chase tagger, flee evader (with wall avoidance)
  ppo.py        rollout buffer, GAE, clipped update (termination vs truncation handled)
  league.py     checkpoint pool + opponent sampler
  selfplay.py   alternating training loop (fixed / self-play modes)
  evaluate.py   match runner, metrics, round-robin, Wilson CIs
  jobs.py       parallel match execution
scripts/      train.py, eval.py, tournament.py, make_figures.py, render_demo.py
tests/        unit tests (environment, curriculum, league, metrics, checkpoints, script imports)
docs/         presentation-brief.md (deck handoff), review/ (audit notes, walkthrough, number checks)
results/      runs/<run>_s<seed>/{checkpoints,train_log.csv,config.json}, eval/*.csv, figures/
REPORT/       report.pdf (final report)
```

## Environment notes (deviations from stock MPE2, all deliberate)

| Item | MPE2 default | Here |
|---|---|---|
| Version | `simple_tag_v4` (mpe2 1.2.0; v3 was removed) | same, 1 tagger, 1 evader, 0 obstacles |
| Tag | episode continues, ±10 every overlapping step | first collision **terminates** (+10 / −10 once) |
| Step reward | none | tagger −0.01, evader +0.01 per step |
| Horizon | 25 | 200 steps (truncation, bootstrapped) |
| Boundary | evader penalised past \|x\|>0.9 | **kept**; tagger unbounded |
| Speeds | tagger 1.0, evader 1.3 | evader `max_speed` ramps 0.7 → 1.3 over gens 1–5 |
| Observations | tagger 8-d, evader 6-d (no tagger velocity) | **unchanged** (asymmetry reported) |

## Credits

- [MPE2 / PettingZoo](https://github.com/Farama-Foundation/MPE2) (Farama Foundation) — environment.
- PPO structure follows [CleanRL](https://github.com/vwxyzjn/cleanrl)'s single-file `ppo.py` (MIT).
- AI assistance: Claude (Anthropic) was used to help write and debug code and draft the report; all code was
  reviewed and the experiments run and checked by the authors. See the AI-use section of the report.

## License

MIT (see `LICENSE`).
