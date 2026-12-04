"""Compare an independent replicate's Q1/Q2 numbers with the committed ones.

Run:  .venv/bin/python docs/review/compare_replicate.py <replicate_results_dir>
      (<replicate_results_dir>/eval must hold heldout.csv and summary_paired.csv; make_figures.py writes the latter)
Sanity test (committed vs itself, must print identical columns):  ... compare_replicate.py results
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from catmouse.evaluate import mean_ci


def vs_flee(path):
    h = pd.read_csv(f"{path}/eval/heldout.csv")
    h = h[(h.role == "tagger") & (h.opponent == "flee") & (h.run != "scripted")]
    p = h.pivot(index="seed", columns="run", values="tag_rate")
    out = {"C-B": p.C_league - p.B_latest, "B-A": p.B_latest - p.A_fixed, "C-A": p.C_league - p.A_fixed}
    return {k: mean_ci(v.values) for k, v in out.items()}, p.mean()


new_dir = sys.argv[1]
old = pd.read_csv("results/eval/summary_paired.csv")
new = pd.read_csv(f"{new_dir}/eval/summary_paired.csv")
m = old.merge(new, on=["question", "role", "comparison"], suffixes=("_committed", "_replicate"))
print("Paired differences over seeds (mean_diff, 95% CI half-width):")
print(m[["role", "comparison", "mean_diff_committed", "ci95_committed", "mean_diff_replicate", "ci95_replicate"]]
      .round(2).to_string(index=False))
print("\nTagger tag rate vs the FLEE evader only (paired over seeds), mean ± CI:")
(o, om), (n, nm) = vs_flee("results"), vs_flee(new_dir)
for k in o:
    print(f"  {k}: committed {o[k][0]:+.2f} ± {o[k][1]:.2f}   replicate {n[k][0]:+.2f} ± {n[k][1]:.2f}")
print("  per-run mean vs flee: committed", om.round(2).to_dict(), " replicate", nm.round(2).to_dict())
