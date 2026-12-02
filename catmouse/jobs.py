"""Parallel match execution over (tagger_spec, evader_spec) pairs. Specs: 'random'|'greedy'|'flee'|ckpt path."""
from __future__ import annotations

import os
from multiprocessing import Pool

import torch

_CACHE = {}


def _get(spec, role):
    from .policies import load_agent
    key = (spec, role)
    if key not in _CACHE:
        _CACHE[key] = load_agent(spec, role)
    return _CACHE[key]


def _work(job):
    from .evaluate import run_match
    torch.set_num_threads(1)
    t, e = _get(job["tagger_spec"], "tagger"), _get(job["evader_spec"], "evader")
    res = run_match(t, e, n_episodes=job.get("episodes", 200), seed=job.get("eval_seed", 12345))
    return {**{k: v for k, v in job.items()}, **res}


def run_jobs(jobs, workers=None):
    workers = workers or max(1, min(len(jobs), os.cpu_count() or 1))
    if workers == 1:
        return [_work(j) for j in jobs]
    with Pool(workers) as p:
        return p.map(_work, jobs, chunksize=1)
