"""Recompute the report's headline numbers from results/eval/*.csv and compare to REPORT/report.md.

Run from repo root:  .venv/bin/python docs/review/check_report_numbers.py
Exit code 1 if any check fails.
"""
import re
import sys

import pandas as pd

EV = "results/eval"
fails = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: recomputed={got:.3f} report={want:.3f} (tol {tol})")
    if not ok:
        fails.append(name)


# 1. Baselines table (report 5.1)
b = pd.read_csv(f"{EV}/baselines.csv").set_index(["tagger_spec", "evader_spec"]).tag_rate
for (t, e), want in {("random", "random"): 0.18, ("random", "flee"): 0.03,
                     ("greedy", "random"): 1.00, ("greedy", "flee"): 0.37}.items():
    check(f"baseline {t} vs {e}", b[(t, e)], want, 0.006)

# 2. Held-out table (report 5.3): tagger score = mean tag rate; evader score = mean survival = 1 - tag rate
h = pd.read_csv(f"{EV}/heldout.csv")
h["score"] = h.tag_rate.where(h.role == "tagger", 1 - h.tag_rate)
per_seed = h.groupby(["run", "role", "seed"]).score.mean().reset_index()
mean = per_seed.groupby(["run", "role"]).score.mean()
report = {("scripted", "tagger"): 0.28, ("A_fixed", "tagger"): 0.51, ("B_latest", "tagger"): 0.80,
          ("C_league", "tagger"): 0.79, ("scripted", "evader"): 0.58, ("A_fixed", "evader"): 0.35,
          ("B_latest", "evader"): 0.36, ("C_league", "evader"): 0.30}
for (run, role), want in report.items():
    check(f"heldout {run} {role}", mean[(run, role)], want, 0.006)

# 3. No leakage: an agent is never scored against a final agent trained with its own seed
opp = h[h.opponent.str.contains(r"_s\d+$")].copy()
opp["opp_seed"] = opp.opponent.str.extract(r"_s(\d+)$").astype(int)
leak = int((opp.opp_seed == opp.seed).sum())
print(f"{'PASS' if leak == 0 else 'FAIL'}  leakage rows (opponent seed == agent seed): {leak}")
if leak:
    fails.append("leakage")

# 4. Every run has 5 seeds and each seed's pool is the same size for A, B, C (paired comparison is fair)
n = h[h.run != "scripted"].groupby(["seed", "run", "role"]).size().unstack("run")
same = bool((n.nunique(axis=1) == 1).all())
print(f"{'PASS' if same else 'FAIL'}  A/B/C face same number of opponents per seed")
if not same:
    fails.append("pool size")

# 5. Report's text claims on learning curves (5.2)
c = pd.read_csv(f"{EV}/curves.csv")
t = c[c.role == "tagger"].groupby(["run", "gen"]).tag_rate.mean().reset_index()
a_end = t[(t.run == "A_fixed") & (t.gen == 10)].tag_rate.item()
check("A tagger vs flee at gen 10", a_end, 0.28, 0.03)
for r in ("B_latest", "C_league"):
    peak = t[t.run == r].tag_rate.max()
    check(f"{r} tagger vs flee peak (gens 3-4 ~0.93)", peak, 0.93, 0.03)
b10 = t[(t.run == "B_latest") & (t.gen == 10)].tag_rate.item()
c10 = t[(t.run == "C_league") & (t.gen == 10)].tag_rate.item()
check("B tagger vs flee at gen 10 (collapse ~0.34)", b10, 0.34, 0.03)
check("C tagger vs flee at gen 10 (holds ~0.74)", c10, 0.74, 0.03)

# 6. Paired summary file agrees with the raw per-seed numbers (B - A tagger)
pa = per_seed[per_seed.role == "tagger"].pivot(index="seed", columns="run", values="score")
d = (pa.B_latest - pa.A_fixed).mean()
check("paired B-A tagger", d, 0.29, 0.006)

# 7. Tournament claims (report 5.5), run C seed 0
m = pd.read_csv(f"{EV}/tournament_C_league_s0.csv").pivot(index="t_gen", columns="e_gen", values="tag_rate")
for run in ("C_league_s0", "B_latest_s0"):
    mm = pd.read_csv(f"{EV}/tournament_{run}.csv").pivot(index="t_gen", columns="e_gen", values="tag_rate")
    lo = min(mm.loc[i, i - 1] for i in range(2, 11))
    print(f"{'PASS' if lo >= 0.975 else 'FAIL'}  {run}: min T_i vs E_(i-1) = {lo:.3f} (report: 0.98-1.00)")
    if lo < 0.975:
        fails.append(f"{run} T_i vs E_(i-1)")
check("C: T1 mean tag rate (report 0.50)", m.loc[1].mean(), 0.50, 0.006)
check("C: min of T6-T10 mean tag rate (report 0.91)", m.loc[6:10].mean(axis=1).min(), 0.91, 0.006)
check("C: max of T6-T10 mean tag rate (report 0.98)", m.loc[6:10].mean(axis=1).max(), 0.98, 0.006)
check("C: T3 vs E5-E10 min (report 0.89)", m.loc[3, 5:10].min(), 0.89, 0.006)
check("C: T3 vs E5-E10 max (report 0.98)", m.loc[3, 5:10].max(), 0.98, 0.006)
check("C: T4,T5 vs E5-E10 min (report 0.34)", m.loc[4:5, 5:10].min().min(), 0.34, 0.006)
check("C: T4,T5 vs E5-E10 max (report 0.60)", m.loc[4:5, 5:10].max().max(), 0.60, 0.006)
check("C: T6-T10 vs E3 min (report 0.41)", m.loc[6:10, 3].min(), 0.41, 0.006)
# KNOWN DISCREPANCY: T6 vs E3 is 0.88, so "T6-T10 ... 0.41-0.66" is only true for T7-T10.
check("C: T6-T10 vs E3 max (report 0.66)  [expected FAIL: T6 = 0.88]", m.loc[6:10, 3].max(), 0.66, 0.006)
surv = 1 - m.mean(axis=0)
check("C: min E4-E10 survival (report 0.16)", surv.loc[4:10].min(), 0.16, 0.006)
check("C: max E4-E10 survival (report 0.27)", surv.loc[4:10].max(), 0.27, 0.006)

print("\nFAILED:" if fails else "\nALL CHECKS PASSED", fails if fails else "")
sys.exit(1 if fails else 0)
