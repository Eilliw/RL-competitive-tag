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
report = {("scripted", "tagger"): 0.29, ("A_fixed", "tagger"): 0.47, ("B_latest", "tagger"): 0.81,
          ("C_league", "tagger"): 0.86, ("scripted", "evader"): 0.68, ("A_fixed", "evader"): 0.28,
          ("B_latest", "evader"): 0.31, ("C_league", "evader"): 0.34}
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

# 5. Learning-curve claims (report 5.2)
c = pd.read_csv(f"{EV}/curves.csv")
t = c[c.role == "tagger"].groupby(["run", "gen"]).tag_rate.mean().reset_index()
g = lambda r, n: t[(t.run == r) & (t.gen == n)].tag_rate.item()
check("A tagger vs flee at gen 10", g("A_fixed", 10), 0.37, 0.006)
check("B tagger vs flee peak", t[t.run == "B_latest"].tag_rate.max(), 0.87, 0.006)
check("C tagger vs flee peak", t[t.run == "C_league"].tag_rate.max(), 0.97, 0.006)
check("B tagger vs flee at gen 10", g("B_latest", 10), 0.33, 0.006)
check("C tagger vs flee at gen 10", g("C_league", 10), 0.31, 0.006)
check("B tagger vs flee at gen 2", g("B_latest", 2), 0.55, 0.006)
check("C tagger vs flee at gen 2", g("C_league", 2), 0.86, 0.006)

# 6. Paired differences (report 5.3) and the split by opponent type
pa = per_seed[per_seed.role == "tagger"].pivot(index="seed", columns="run", values="score")
check("paired B-A tagger", (pa.B_latest - pa.A_fixed).mean(), 0.34, 0.006)
check("paired C-A tagger", (pa.C_league - pa.A_fixed).mean(), 0.39, 0.006)
check("paired C-B tagger", (pa.C_league - pa.B_latest).mean(), 0.04, 0.006)
tg = h[h.role == "tagger"].copy()
tg["kind"] = tg.opponent.where(tg.opponent.isin(["random", "flee"]), "learned")
by = tg.groupby(["run", "seed", "kind"]).tag_rate.mean().groupby(["run", "kind"]).mean()
for (run, kind), want in {("A_fixed", "flee"): 0.37, ("B_latest", "flee"): 0.34, ("C_league", "flee"): 0.31,
                          ("A_fixed", "random"): 0.32, ("B_latest", "random"): 0.73, ("C_league", "random"): 0.70,
                          ("A_fixed", "learned"): 0.49, ("B_latest", "learned"): 0.86, ("C_league", "learned"): 0.92}.items():
    check(f"final tagger {run} vs {kind}", by[(run, kind)], want, 0.006)

# 7. Tournament claims (report 5.5)
m = pd.read_csv(f"{EV}/tournament_C_league_s0.csv").pivot(index="t_gen", columns="e_gen", values="tag_rate")
mb = pd.read_csv(f"{EV}/tournament_B_latest_s0.csv").pivot(index="t_gen", columns="e_gen", values="tag_rate")
for run, mm in (("C_league_s0", m), ("B_latest_s0", mb)):
    lo = min(mm.loc[i, i - 1] for i in range(2, 11))
    print(f"{'PASS' if lo >= 0.99 else 'FAIL'}  {run}: min T_i vs E_(i-1) = {lo:.3f} (report: >= 0.99)")
    if lo < 0.99:
        fails.append(f"{run} T_i vs E_(i-1)")
rm = m.mean(axis=1)
check("C: T1 mean tag rate", rm.loc[1], 0.57, 0.006)
check("C: T2 mean tag rate", rm.loc[2], 0.56, 0.006)
check("C: min of T3-T6 mean tag rate", rm.loc[3:6].min(), 0.81, 0.006)
check("C: max of T3-T6 mean tag rate", rm.loc[3:6].max(), 0.86, 0.006)
check("C: min of T7-T10 mean tag rate", rm.loc[7:10].min(), 0.97, 0.006)
check("C: max of T7-T10 mean tag rate", rm.loc[7:10].max(), 1.00, 0.006)
check("C: T4 vs E4", m.loc[4, 4], 0.56, 0.006)
check("C: T5 vs E5", m.loc[5, 5], 0.45, 0.006)
check("C: T6 vs E6", m.loc[6, 6], 0.60, 0.006)
check("C: T1 vs E4 (lowest cell)", m.values.min(), 0.30, 0.006)
check("C: min of T7-T10 vs every evader (report >= 0.88)", m.loc[7:10].values.min(), 0.88, 0.006)
check("B: min of T7-T10 vs every evader (report 0.45)", mb.loc[7:10].values.min(), 0.45, 0.006)
surv = 1 - m.mean(axis=0)
check("C: min E4-E10 survival", surv.loc[4:10].min(), 0.17, 0.006)
check("C: max E4-E10 survival", surv.loc[4:10].max(), 0.23, 0.006)

# 8. Forgetting (report 5.4): win rate of the final agent against its own earlier generations
f = pd.read_csv(f"{EV}/forgetting.csv")
f["w"] = f.tag_rate.where(f.role == "tagger", 1 - f.tag_rate)
fm = f.groupby(["run", "role", "opp_gen"]).w.mean().reset_index()
for run, want in (("B_latest", 0.93), ("C_league", 0.95)):
    check(f"forgetting mean win rate, final tagger {run}", f[(f.run == run) & (f.role == "tagger")].groupby("seed").w.mean().mean(), want, 0.006)
for run, want in (("B_latest", 0.72), ("C_league", 0.72)):
    check(f"forgetting worst generation, final tagger {run}", fm[(fm.run == run) & (fm.role == "tagger")].w.min(), want, 0.006)
for run, want in (("B_latest", 0.14), ("C_league", 0.00)):
    check(f"forgetting worst generation, final evader {run}", fm[(fm.run == run) & (fm.role == "evader")].w.min(), want, 0.006)

print("\nFAILED:" if fails else "\nALL CHECKS PASSED", fails if fails else "")
sys.exit(1 if fails else 0)
