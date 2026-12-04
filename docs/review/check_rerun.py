"""Directional checks on a fresh one-seed rerun (the numbers will not match exactly: different machine,
different RNG stream; the report itself says B seeds are bimodal). Only the DIRECTION of each claim is asserted.

Run:  .venv/bin/python docs/review/check_rerun.py <results_dir> [seed]
  <results_dir> is a folder containing eval/*.csv and runs/*/train_log.csv  (default seed 0)
Test it on the committed data first:  .venv/bin/python docs/review/check_rerun.py results 0
"""
import os
import sys

import pandas as pd

R = sys.argv[1]
S = int(sys.argv[2]) if len(sys.argv) > 2 else 0
fails = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        fails.append(name)


c = pd.read_csv(f"{R}/eval/curves.csv")
c = c[(c.seed == S) & (c.role == "tagger")].set_index(["run", "gen"]).tag_rate
a10, bpk, cpk = c[("A_fixed", 10)], c["B_latest"].max(), c["C_league"].max()
check("R1 fixed-opponent tagger stays weak vs flee at gen 10", a10 < 0.5, f"A={a10:.2f} (report 0.28 mean)")
check("R2 self-play taggers beat flee at some generation", bpk >= 0.7 and cpk >= 0.7,
      f"B peak={bpk:.2f}, C peak={cpk:.2f} (report ~0.93)")

h = pd.read_csv(f"{R}/eval/heldout.csv")
h = h[(h.seed == S) & (h.role == "tagger") & h.opponent.isin(["random", "flee"])]
sc = h.groupby("run").tag_rate.mean()
check("R3 self-play tagger beats fixed tagger vs scripted evaders",
      sc["B_latest"] > sc["A_fixed"] and sc["C_league"] > sc["A_fixed"],
      f"A={sc['A_fixed']:.2f} B={sc['B_latest']:.2f} C={sc['C_league']:.2f} (report: B-A=+0.29, C-A=+0.28)")

for run in ("B_latest", "C_league"):
    tf = f"{R}/eval/tournament_{run}_s{S}.csv"
    if not os.path.exists(tf):
        print(f"INFO  R4 {run}: skipped (no tournament file for seed {S})")
        continue
    t = pd.read_csv(tf).pivot(index="t_gen", columns="e_gen", values="tag_rate")
    d = min(t.loc[i, i - 1] for i in range(2, 11))
    check(f"R4 {run}: every T_i catches E_(i-1) >= 0.9", d >= 0.9, f"min={d:.2f} (report 0.98-1.00)")

f = pd.read_csv(f"{R}/eval/forgetting.csv")
f = f[(f.seed == S) & (f.role == "evader") & (f.run != "A_fixed")]
ev = f.groupby("run").tag_rate.mean()
check("R5 final evaders lose to most earlier taggers (tag rate > 0.5)", bool((ev > 0.5).all()),
      f"mean tag rate vs earlier taggers: B={ev['B_latest']:.2f} C={ev['C_league']:.2f}")

import glob
for p in sorted(glob.glob(f"{R}/runs/*_s{S}/train_log.csv")):
    wt = pd.read_csv(p).wall_time.max() / 60
    print(f"INFO  wall time {p.split('/')[-2]}: {wt:.1f} min (README says 4-8 min on one core)")

print("\nFAILED:" if fails else "\nALL DIRECTIONAL CHECKS PASSED", fails if fails else "")
sys.exit(1 if fails else 0)
