"""Build all report figures + summary tables from results/eval/*.csv and results/runs/*/train_log.csv.

  python scripts/make_figures.py
Outputs: results/figures/*.png and results/eval/summary_*.csv
Palette: categorical slots blue/orange/violet (validated colour-blind-safe; orange < 3:1 contrast on
white, so every series is also direct-labelled / legend-labelled and the numbers ship as CSV tables).
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from catmouse.evaluate import mean_ci  # noqa: E402

R = os.path.join(_path.ROOT, "results")
EV, FIG = os.path.join(R, "eval"), os.path.join(R, "figures")
os.makedirs(FIG, exist_ok=True)
RUNS = ["A_fixed", "B_latest", "C_league"]
LABEL = {"A_fixed": "A · fixed opponent", "B_latest": "B · self-play (latest)",
         "C_league": "C · self-play + league", "scripted": "scripted (greedy / flee)"}
COLOR = {"A_fixed": "#257de0", "B_latest": "#f47230", "C_league": "#6a4ce2", "scripted": "#9a9a9a"}
MARK = {"A_fixed": "o", "B_latest": "s", "C_league": "^", "scripted": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


def clip_err(m, h):
    m, h = np.asarray(m, float), np.asarray(h, float)
    return np.vstack([np.minimum(h, m), np.minimum(h, 1 - m)])


def agg_seeds(df, keys, col):
    rows = []
    for k, g in df.groupby(keys):
        m, h = mean_ci(g[col].values)
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "mean": m, "ci": h, "n_seeds": len(g)})
    return pd.DataFrame(rows)


def fig_training_curves():
    logs = []
    for f in glob.glob(os.path.join(R, "runs", "*_s*", "train_log.csv")):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(os.path.dirname(f)))
        if m.group(1) not in RUNS:
            continue
        d = pd.read_csv(f)
        d["run"], d["seed"] = m.group(1), int(m.group(2))
        logs.append(d)
    if not logs:
        return
    df = pd.concat(logs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, role in zip(axes, ["tagger", "evader"]):
        d = df[df.role == role].copy()
        d["bin"] = (d.role_step // 51200) * 51200
        for run in RUNS:
            per_seed = d[d.run == run].groupby(["seed", "bin"]).tag_rate.mean().reset_index()
            a = agg_seeds(per_seed, ["bin"], "tag_rate").sort_values("bin")
            if a.empty:
                continue
            x = a["bin"] / 1e6
            ax.plot(x, a["mean"], color=COLOR[run], lw=2, label=LABEL[run])
            ax.fill_between(x, a["mean"] - a["ci"], a["mean"] + a["ci"], color=COLOR[run], alpha=0.15, lw=0)
        ax.set_title(f"{role} training phases", color=INK, loc="left")
        ax.set_xlabel(f"{role} env steps (M)")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("tag rate vs. training opponent")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle(y=1.02, t="Training-time tag rate (opponent differs per run; mean ± 95% CI over seeds)", x=0.01, ha="left", color=INK)
    save(fig, "training_curves.png")


def fig_learning_curves():
    p = os.path.join(EV, "curves.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    base = pd.read_csv(os.path.join(EV, "baselines.csv")) if os.path.exists(os.path.join(EV, "baselines.csv")) else None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, role in zip(axes, ["tagger", "evader"]):
        d = df[df.role == role].copy()
        d["score"] = d.tag_rate if role == "tagger" else 1 - d.tag_rate
        for run in RUNS:
            a = agg_seeds(d[d.run == run], ["gen"], "score").sort_values("gen")
            if a.empty:
                continue
            ax.plot(a.gen, a["mean"], color=COLOR[run], marker=MARK[run], ms=5, lw=2, label=LABEL[run])
            ax.fill_between(a.gen, np.clip(a["mean"] - a["ci"], 0, 1), np.clip(a["mean"] + a["ci"], 0, 1),
                            color=COLOR[run], alpha=0.12, lw=0)
        if base is not None:
            b = base[(base.tagger_spec == "greedy") & (base.evader_spec == "flee")].tag_rate.iloc[0]
            ref = b if role == "tagger" else 1 - b
            ax.axhline(ref, color=INK2, ls="--", lw=1)
            ax.text(0.2, ref + 0.02, f"greedy vs flee = {ref:.2f}", color=INK2, fontsize=8, zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_xlabel("generation")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("tagger checkpoints vs. flee-evader (tag rate)" if role == "tagger"
                     else "evader checkpoints vs. greedy-tagger (survival rate)", loc="left", color=INK, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle(y=1.02, t="Learning curves vs. fixed scripted opponents at full speed (mean ± 95% CI over seeds)",
                 x=0.01, ha="left", color=INK)
    save(fig, "learning_curves.png")


def fig_heldout():
    p = os.path.join(EV, "heldout.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df["score"] = np.where(df.role == "tagger", df.tag_rate, 1 - df.tag_rate)
    per_seed = df.groupby(["run", "seed", "role"]).agg(score=("score", "mean"),
                                                       ttc=("mean_time_to_capture", "mean"),
                                                       surv=("mean_survival_time", "mean")).reset_index()
    rows = []
    for (run, role), g in per_seed.groupby(["run", "role"]):
        m, h = mean_ci(g.score)
        tm, th = mean_ci(g.ttc.dropna()) if g.ttc.notna().any() else (np.nan, 0)
        sm, sh = mean_ci(g.surv)
        rows.append({"run": run, "role": role, "score_mean": m, "score_ci95": h, "ttc_mean": tm, "ttc_ci95": th,
                     "survival_mean": sm, "survival_ci95": sh, "seeds": len(g)})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(EV, "summary_heldout.csv"), index=False)
    # paired comparisons: same seed => identical held-out pool, so difference per seed then CI
    pr = []
    piv = per_seed.pivot_table(index=["seed", "role"], columns="run", values="score").reset_index()
    for role in ["tagger", "evader"]:
        d = piv[piv.role == role]
        for a_, b_, q in [("B_latest", "A_fixed", "Q1 (self-play vs fixed)"), ("C_league", "A_fixed", "Q1 (league vs fixed)"),
                          ("C_league", "B_latest", "Q2 (league vs latest)")]:
            if a_ in d and b_ in d:
                diff = (d[a_] - d[b_]).dropna()
                m, h = mean_ci(diff)
                pr.append({"question": q, "role": role, "comparison": f"{a_} - {b_}", "mean_diff": m, "ci95": h,
                           "seeds": len(diff), "ci_excludes_0": abs(m) > h})
    pd.DataFrame(pr).to_csv(os.path.join(EV, "summary_paired.csv"), index=False)
    print(pd.DataFrame(pr).round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    order = ["scripted"] + RUNS
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, role, title in zip(axes, ["tagger", "evader"],
                               ["Taggers: mean tag rate vs. held-out evaders", "Evaders: mean survival rate vs. held-out taggers"]):
        s = summ[summ.role == role].set_index("run").reindex(order).dropna(subset=["score_mean"])
        x = np.arange(len(s))
        ax.bar(x, s.score_mean, width=0.6, color=[COLOR[r] for r in s.index], edgecolor="white", linewidth=2, alpha=0.9)
        ax.errorbar(x, s.score_mean, yerr=clip_err(s.score_mean, s.score_ci95), fmt="none", ecolor=INK, capsize=0, lw=1.6,
                    zorder=3)
        for xi, r in enumerate(s.index):  # individual seeds, spread horizontally so none are hidden
            v = per_seed[(per_seed.run == r) & (per_seed.role == role)].sort_values("seed").score.values
            ax.scatter(xi + np.linspace(-0.14, 0.14, len(v)), v, s=22, facecolor="white", edgecolor=INK, linewidth=0.8,
                       zorder=4)
        for xi, (m, h) in enumerate(zip(s.score_mean, s.score_ci95)):
            ax.text(xi + 0.33, m + 0.01, f"{m:.2f}", ha="left", va="bottom", color=INK, fontsize=9)
        ax.set_xticks(x, [LABEL[r].replace(" · ", "\n").replace(" (", "\n(").replace(" + ", "\n+ ") for r in s.index], fontsize=8)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("score (higher = better for that role)")
    fig.suptitle(y=1.02, t="Q1/Q2 · held-out evaluation (pool = scripted + other-seed finals; mean ± 95% CI over seeds; dots = individual seeds)",
                 x=0.01, ha="left", color=INK)
    save(fig, "q1_q2_heldout.png")


def fig_forgetting():
    p = os.path.join(EV, "forgetting.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df["win"] = np.where(df.role == "tagger", df.tag_rate, 1 - df.tag_rate)
    summ = agg_seeds(df, ["run", "role", "opp_gen"], "win")
    summ.to_csv(os.path.join(EV, "summary_forgetting.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, role in zip(axes, ["tagger", "evader"]):
        for run in ["B_latest", "C_league"]:
            a = summ[(summ.run == run) & (summ.role == role)].sort_values("opp_gen")
            ax.plot(a.opp_gen, a["mean"], color=COLOR[run], marker=MARK[run], ms=5, lw=2, label=LABEL[run])
            ax.fill_between(a.opp_gen, np.clip(a["mean"] - a["ci"], 0, 1), np.clip(a["mean"] + a["ci"], 0, 1),
                            color=COLOR[run], alpha=0.12, lw=0)
        ax.set_xlabel("opponent generation")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"final {role} vs. own earlier {'evaders' if role == 'tagger' else 'taggers'}", loc="left",
                     color=INK, fontsize=10)
    axes[0].set_ylabel("win rate of final agent")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle(y=1.02, t="Forgetting check: does the final agent still beat earlier opponents? (mean ± 95% CI)",
                 x=0.01, ha="left", color=INK)
    save(fig, "forgetting.png")


def fig_tournament():
    for p in sorted(glob.glob(os.path.join(EV, "tournament_*.csv"))):
        name = os.path.basename(p)[len("tournament_"):-4]
        df = pd.read_csv(p)
        M = df.pivot(index="t_gen", columns="e_gen", values="tag_rate").sort_index(ascending=False)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else INK)
        ax.set_xticks(range(M.shape[1]), M.columns)
        ax.set_yticks(range(M.shape[0]), M.index)
        ax.set_xlabel("evader generation E_j")
        ax.set_ylabel("tagger generation T_i")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("tag rate (tagger wins)")
        ax.set_title(f"Q3 · tournament, {name} (200 eps/cell)", loc="left", color=INK, fontsize=10)
        save(fig, f"tournament_{name}.png")


COMPARES = [("B_latest", "A_fixed", "Self-play (B) − fixed (A)"), ("C_league", "A_fixed", "League (C) − fixed (A)"),
            ("C_league", "B_latest", "League (C) − latest-only (B)")]


def paired_tagger(path):
    """Per-seed paired differences in tagger tag rate, for two opponent pools.
    Returns {pool: {(a, b): (mean, ci95, per-seed diffs)}}; pool 'all' = every held-out opponent, 'flee' = flee evader only."""
    h = pd.read_csv(path)
    h = h[(h.role == "tagger") & (h.run != "scripted")]
    out = {}
    for pool, d in (("all", h), ("flee", h[h.opponent == "flee"])):
        s = d.groupby(["run", "seed"]).tag_rate.mean().unstack("run")
        out[pool] = {(a, b): (*mean_ci((s[a] - s[b]).values), (s[a] - s[b]).values) for a, b, _ in COMPARES}
    return out


def fig_paired_diff():
    """Forest plot: paired difference in tagger tag rate between training setups, for two opponent pools."""
    p = os.path.join(EV, "heldout.csv")
    if not os.path.exists(p):
        return
    data = paired_tagger(p)
    rows = [{"pool": pool, "comparison": f"{a} - {b}", "mean_diff": m, "ci95": h, "seeds": len(v)}
            for pool, cs in data.items() for (a, b), (m, h, v) in cs.items()]
    pd.DataFrame(rows).to_csv(os.path.join(EV, "summary_paired_pools.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True, sharey=True)
    ys = np.arange(len(COMPARES))[::-1]  # first comparison on top
    for ax, pool, title in zip(axes, ["all", "flee"], ["All held-out opponents", "Flee evader only"]):
        ax.axvline(0, color=INK2, lw=1, zorder=1)
        for y, (a, b, _) in zip(ys, COMPARES):
            m, h, v = data[pool][(a, b)]
            ax.plot(v, [y] * len(v), "o", ms=5, mfc="white", mec="#8a8a8a", mew=1, zorder=2.5)  # individual seeds
            ax.plot([m - h, m + h], [y, y], color=INK, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(m, y, "o", ms=9, color=INK, mec="white", mew=1.5, zorder=3)
            ax.text(m, y + 0.16, f"{m:+.2f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_yticks(ys, [c[2] for c in COMPARES])
        ax.set_ylim(-0.6, len(COMPARES) - 0.4)
        ax.set_xlim(-1.0, 1.0)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "+0.5", "+1"])
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("difference in tag rate (positive = first run better)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(y=1.03, t="Paired difference in tagger tag rate (dot = mean ± 95% CI; circles = individual seeds)", x=0.01, ha="left", color=INK)
    save(fig, "paired_differences.png")


def fig_final_vs_flee():
    """One dot per seed: the final tagger of each run against the scripted flee evader."""
    p = os.path.join(EV, "heldout.csv")
    if not os.path.exists(p):
        return
    h = pd.read_csv(p)
    d = h[(h.role == "tagger") & (h.opponent == "flee") & (h.run != "scripted")].sort_values(["run", "seed"])
    d[["run", "seed", "tag_rate"]].to_csv(os.path.join(EV, "summary_final_vs_flee.csv"), index=False)
    bp = os.path.join(EV, "baselines.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    if os.path.exists(bp):
        b = pd.read_csv(bp)
        g = b[(b.tagger_spec == "greedy") & (b.evader_spec == "flee")].tag_rate.iloc[0]
        ax.axhline(g, color=INK2, ls="--", lw=1, zorder=1)
        ax.text(2.93, g + 0.02, f"scripted greedy\ntagger = {g:.2f}", ha="right", va="bottom", fontsize=8, color=INK2)
    for i, run in enumerate(RUNS):
        v = d[d.run == run]
        ax.scatter(i + np.linspace(-0.18, 0.18, len(v)), v.tag_rate, s=80, color=COLOR[run], marker=MARK[run],
                   edgecolor="white", linewidth=1.5, zorder=3)
        m = v.tag_rate.mean()
        ax.hlines(m, i - 0.3, i + 0.3, color=INK, lw=2, zorder=2)
        ax.text(i + 0.34, m, f"mean {m:.2f}", va="center", fontsize=9, color=INK, zorder=4,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
    ax.set_xticks(range(len(RUNS)), [LABEL[r].replace(" · ", "\n").replace(" (", "\n(").replace(" + ", "\n+ ") for r in RUNS], fontsize=8)
    ax.set_xlim(-0.6, 2.95)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("tag rate vs. flee evader")
    ax.grid(axis="x", visible=False)
    ax.set_title("Final tagger vs. the scripted flee evader: one dot per seed", loc="left", color=INK, fontsize=10)
    save(fig, "final_vs_flee.png")


def fig_by_opponent():
    """Self-play vs fixed-opponent training, split by who the final tagger plays against."""
    p = os.path.join(EV, "heldout.csv")
    if not os.path.exists(p):
        return
    h = pd.read_csv(p)
    d = h[h.role == "tagger"].copy()
    d["kind"] = d.opponent.where(d.opponent.isin(["random", "flee"]), "learned")
    ps = d.groupby(["run", "seed", "kind"]).tag_rate.mean().reset_index()
    ps.to_csv(os.path.join(EV, "summary_by_opponent.csv"), index=False)
    panels = [("flee", "scripted flee evader\n(the training target of A)"), ("random", "random evader"),
              ("learned", "learned evaders\n(final agents of other seeds)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.3), sharey=True)
    for ax, (kind, title) in zip(axes, panels):
        ref = ps[(ps.run == "scripted") & (ps.kind == kind)].tag_rate.mean()
        ax.axhline(ref, color=INK2, ls="--", lw=1, zorder=1)
        top = ref > 0.9  # label under the line when it sits at the top, so it clears the mean numbers
        ax.text(-0.55 if top else 2.45, ref - 0.03 if top else ref + 0.02, f"scripted greedy = {ref:.2f}",
                ha="left" if top else "right", va="top" if top else "bottom", fontsize=7.5, color=INK2,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        for i, run in enumerate(RUNS):
            v = ps[(ps.run == run) & (ps.kind == kind)].sort_values("seed").tag_rate
            ax.scatter(i + np.linspace(-0.16, 0.16, len(v)), v, s=55, color=COLOR[run], marker=MARK[run],
                       edgecolor="white", linewidth=1.2, zorder=3)
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color=INK, lw=2, zorder=2)
            ax.text(i, 1.02, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(RUNS)), ["A\nfixed", "B\nlatest", "C\nleague"], fontsize=9)
        ax.set_xlim(-0.6, 2.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("tag rate of the final tagger")
    fig.suptitle("Does training by self-play give a better tagger than training against the flee evader?\n"
                 "Final tagger of each setup, split by opponent (dots = seeds, bar = mean, number = mean)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "by_opponent.png")


def fig_loss():
    """Training losses per role: value loss (log scale) and PPO policy loss, mean over seeds with 95% CI bands."""
    logs = []
    for f in glob.glob(os.path.join(R, "runs", "*_s*", "train_log.csv")):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(os.path.dirname(f)))
        if m.group(1) in RUNS:
            d = pd.read_csv(f)
            d["run"], d["seed"] = m.group(1), int(m.group(2))
            logs.append(d)
    if not logs:
        return
    df = pd.concat(logs)
    df["bin"] = (df.role_step // 51200) * 51200
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey="row")
    for j, role in enumerate(["tagger", "evader"]):
        d = df[df.role == role]
        for i, (col, log) in enumerate([("v_loss", True), ("pg_loss", False)]):
            ax = axes[i, j]
            for run in RUNS:
                ps = d[d.run == run].groupby(["seed", "bin"])[col].mean().reset_index()
                if log:  # losses span orders of magnitude: average in log space, draw on a log axis
                    ps[col] = np.log10(ps[col])
                a = agg_seeds(ps, ["bin"], col).sort_values("bin")
                x = a["bin"] / 1e6
                lo, mid, hi = a["mean"] - a["ci"], a["mean"], a["mean"] + a["ci"]
                if log:
                    lo, mid, hi = 10 ** lo, 10 ** mid, 10 ** hi
                ax.plot(x, mid, color=COLOR[run], lw=2, label=LABEL[run])
                ax.fill_between(x, lo, hi, color=COLOR[run], alpha=0.13, lw=0)
            if log:
                ax.set_yscale("log")
                ax.set_ylim(1e-3, 3e2)
            else:
                ax.axhline(0, color=INK2, lw=1, zorder=1)
            ax.axvspan(0, 0.512, color="#000000", alpha=0.035, lw=0)  # evader speed ramp, generations 1-5
            if i == 0:
                ax.set_title(f"{role} training", loc="left", color=INK, fontsize=10)
            if i == 1:
                ax.set_xlabel(f"{role} env steps (M)")
    axes[0, 0].text(0.52, 2.2e2, "evader speed ramp (gens 1–5)", fontsize=8, color=INK2, va="top")
    axes[0, 0].set_ylabel("value loss (log scale)")
    axes[1, 0].set_ylabel("policy loss (PPO clipped)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(y=0.96, t="Training losses (mean over 5 seeds, band = 95% CI; value loss averaged on a log scale)",
                 x=0.01, ha="left", color=INK)
    save(fig, "loss_curves.png")


if __name__ == "__main__":
    fig_training_curves()
    fig_learning_curves()
    fig_heldout()
    fig_forgetting()
    fig_tournament()
    fig_paired_diff()
    fig_final_vs_flee()
    fig_by_opponent()
    fig_loss()
