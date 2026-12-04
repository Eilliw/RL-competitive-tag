"""Q3 tournament: every saved T_i vs every saved E_j from one run.

  python scripts/tournament.py --run results/runs/C_league_s0
Writes results/eval/tournament_<run>.csv. Capped at --max-ckpts per role (evenly spaced, always incl. final gen).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import _path  # noqa: F401
from catmouse.jobs import run_jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(_path.ROOT, "results", "runs", "C_league_s0"))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--max-ckpts", type=int, default=10)
    ap.add_argument("--include-g0", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    G = json.load(open(os.path.join(a.run, "config.json")))["generations"]
    gens = list(range(0 if a.include_g0 else 1, G + 1))
    if len(gens) > a.max_ckpts:
        gens = sorted(set(np.linspace(gens[0], G, a.max_ckpts).round().astype(int)))
    ck = lambda r, g: os.path.join(a.run, "checkpoints", f"{r}_g{g}.pt")
    jobs = [{"t_gen": i, "e_gen": j, "tagger_spec": ck("tagger", i), "evader_spec": ck("evader", j),
             "episodes": a.episodes} for i in gens for j in gens]
    print(f"{len(jobs)} pairings x {a.episodes} episodes")
    df = _path.relativize(pd.DataFrame(run_jobs(jobs, a.workers)))
    out = os.path.join(_path.ROOT, "results", "eval", f"tournament_{os.path.basename(a.run.rstrip('/'))}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("wrote", out)
    print(df.pivot(index="t_gen", columns="e_gen", values="tag_rate").round(2))


if __name__ == "__main__":
    main()
