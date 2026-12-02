"""Match runner, metrics, round-robin and Wilson confidence intervals."""
from __future__ import annotations

import math

import numpy as np

from .env import FULL_EVADER_SPEED, TagWrapper


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mean_ci(x, z: float = 1.96):
    """Mean +/- normal-approx 95% CI half-width across seeds (t-dist for small n)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else float("nan"), 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n, z)
    return float(x.mean()), float(tcrit * x.std(ddof=1) / math.sqrt(n))


_ENV_CACHE = {}


def _envs(n, max_cycles):
    key = (n, max_cycles)
    if key not in _ENV_CACHE:
        _ENV_CACHE[key] = [TagWrapper(max_cycles=max_cycles) for _ in range(n)]
    return _ENV_CACHE[key]


def run_match(tagger, evader, n_episodes: int = 200, seed: int = 0, evader_speed: float = FULL_EVADER_SPEED,
              n_envs: int = 50, max_cycles: int = 200) -> dict:
    """Play n_episodes with fixed episode seeds (seed*100003 + i). Returns tag/time metrics."""
    for p, s in ((tagger, seed), (evader, seed + 7919)):
        if hasattr(p, "seed"):
            p.seed(s)
    envs = _envs(min(n_envs, n_episodes), max_cycles)
    for e in envs:
        e.set_evader_speed(evader_speed)
    next_ep = 0
    obs = [None] * len(envs)
    active = []
    for i, e in enumerate(envs):
        if next_ep < n_episodes:
            obs[i] = e.reset(seed=seed * 100003 + next_ep)
            next_ep += 1
            active.append(i)
    tagged, lengths = [], []
    while active:
        ot = np.stack([obs[i]["tagger"] for i in active])
        oe = np.stack([obs[i]["evader"] for i in active])
        at, ae = tagger.act(ot), evader.act(oe)
        still = []
        for j, i in enumerate(active):
            o, _, te, tr, info = envs[i].step(at[j], ae[j])
            if te or tr:
                tagged.append(info["tagged"])
                lengths.append(info["t"])
                if next_ep < n_episodes:
                    obs[i] = envs[i].reset(seed=seed * 100003 + next_ep)
                    next_ep += 1
                    still.append(i)
            else:
                obs[i] = o
                still.append(i)
        active = still
    tagged, lengths = np.array(tagged), np.array(lengths)
    k, n = int(tagged.sum()), len(tagged)
    lo, hi = wilson(k, n)
    return {"n": n, "tags": k, "tag_rate": k / n, "tag_ci_lo": lo, "tag_ci_hi": hi,
            "mean_time_to_capture": float(lengths[tagged].mean()) if k else float("nan"),
            "mean_survival_time": float(lengths.mean())}


def round_robin(taggers: dict, evaders: dict, **kw):
    """taggers/evaders: {name: policy}. Returns list of row dicts."""
    rows = []
    for tn, t in taggers.items():
        for en, e in evaders.items():
            rows.append({"tagger": tn, "evader": en, **run_match(t, e, **kw)})
    return rows
