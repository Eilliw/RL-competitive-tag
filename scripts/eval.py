"""Evaluation.

  python scripts/eval.py baselines      # scripted vs scripted lower bounds
  python scripts/eval.py curves         # every checkpoint vs scripted opponents (learning curves)
  python scripts/eval.py heldout        # final agents vs shared held-out pool (Q1/Q2)
  python scripts/eval.py forgetting     # final agents vs own earlier generations (B vs C)
  python scripts/eval.py match --tagger T --evader E   # single pairing
Results go to results/eval/*.csv. Fixed eval seeds; 200 episodes per pairing unless noted.
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

import _path  # noqa: F401
from catmouse.jobs import run_jobs

R = os.path.join(_path.ROOT, "results")
RUNS = os.path.join(R, "runs")
OUT = os.path.join(R, "eval")
SCRIPTED_T = ["random", "greedy"]
SCRIPTED_E = ["random", "flee"]


def runs():
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "checkpoints", "tagger_final.pt")):
            out.append({"dir": d, "run": m.group(1), "seed": int(m.group(2))})
    return out


def ck(d, role, tag):
    return os.path.join(d, "checkpoints", f"{role}_{tag}.pt")


def n_gens(d):
    return json.load(open(os.path.join(d, "config.json")))["generations"]


def save(rows, name):
    os.makedirs(OUT, exist_ok=True)
    df = _path.relativize(pd.DataFrame(rows))
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False)
    print(f"wrote {p} ({len(df)} rows)")
    return df


def cmd_baselines(a):
    jobs = [{"tagger_spec": t, "evader_spec": e, "episodes": a.episodes} for t in SCRIPTED_T for e in SCRIPTED_E]
    print(save(run_jobs(jobs, a.workers), "baselines.csv")[["tagger_spec", "evader_spec", "tag_rate", "tag_ci_lo", "tag_ci_hi"]])


def cmd_curves(a):
    jobs = []
    for r in runs():
        for g in range(0 if r["run"] != "A_fixed" else 1, n_gens(r["dir"]) + 1):
            if not os.path.exists(ck(r["dir"], "tagger", f"g{g}")):
                continue
            meta = {"run": r["run"], "seed": r["seed"], "gen": g, "episodes": a.episodes}
            jobs.append({**meta, "role": "tagger", "tagger_spec": ck(r["dir"], "tagger", f"g{g}"), "evader_spec": "flee"})
            jobs.append({**meta, "role": "evader", "tagger_spec": "greedy", "evader_spec": ck(r["dir"], "evader", f"g{g}")})
    save(run_jobs(jobs, a.workers), "curves.csv")


def cmd_heldout(a):
    """For seed s, the held-out pool = scripted baselines + final agents from every run with seed != s.
    All three runs (A/B/C) of the same seed therefore face the identical pool."""
    rs = runs()
    jobs = []
    for r in rs:
        others = [o for o in rs if o["seed"] != r["seed"]]
        meta = {"run": r["run"], "seed": r["seed"], "episodes": a.episodes}
        for e in SCRIPTED_E + [ck(o["dir"], "evader", "final") for o in others]:
            jobs.append({**meta, "role": "tagger", "opponent": os.path.basename(os.path.dirname(os.path.dirname(e))) if e.endswith(".pt") else e,
                         "tagger_spec": ck(r["dir"], "tagger", "final"), "evader_spec": e})
        for t in SCRIPTED_T + [ck(o["dir"], "tagger", "final") for o in others]:
            jobs.append({**meta, "role": "evader", "opponent": os.path.basename(os.path.dirname(os.path.dirname(t))) if t.endswith(".pt") else t,
                         "tagger_spec": t, "evader_spec": ck(r["dir"], "evader", "final")})
    # scripted reference agents face the same per-seed pools (lower bound in the Q1/Q2 chart)
    for s in sorted({r["seed"] for r in rs}):
        others = [o for o in rs if o["seed"] != s]
        meta = {"run": "scripted", "seed": s, "episodes": a.episodes}
        for e in SCRIPTED_E + [ck(o["dir"], "evader", "final") for o in others]:
            jobs.append({**meta, "role": "tagger", "opponent": os.path.basename(os.path.dirname(os.path.dirname(e))) if e.endswith(".pt") else e,
                         "tagger_spec": "greedy", "evader_spec": e})
        for t in SCRIPTED_T + [ck(o["dir"], "tagger", "final") for o in others]:
            jobs.append({**meta, "role": "evader", "opponent": os.path.basename(os.path.dirname(os.path.dirname(t))) if t.endswith(".pt") else t,
                         "tagger_spec": t, "evader_spec": "flee"})
    save(run_jobs(jobs, a.workers), "heldout.csv")


def cmd_forgetting(a):
    jobs = []
    for r in runs():
        G = n_gens(r["dir"])
        meta = {"run": r["run"], "seed": r["seed"], "episodes": a.episodes}
        for g in range(1 if r["run"] == "A_fixed" else 0, G):
            jobs.append({**meta, "role": "tagger", "opp_gen": g, "tagger_spec": ck(r["dir"], "tagger", "final"),
                         "evader_spec": ck(r["dir"], "evader", f"g{g}")})
            jobs.append({**meta, "role": "evader", "opp_gen": g, "tagger_spec": ck(r["dir"], "tagger", f"g{g}"),
                         "evader_spec": ck(r["dir"], "evader", "final")})
    save(run_jobs(jobs, a.workers), "forgetting.csv")


def cmd_match(a):
    r = run_jobs([{"tagger_spec": a.tagger, "evader_spec": a.evader, "episodes": a.episodes}], 1)[0]
    for k in ("n", "tag_rate", "tag_ci_lo", "tag_ci_hi", "mean_time_to_capture", "mean_survival_time"):
        print(f"{k:22s} {r[k]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baselines", "curves", "heldout", "forgetting", "match"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--tagger")
    ap.add_argument("--evader")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
