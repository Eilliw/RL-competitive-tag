"""Checkpoint pool + opponent sampler.

sample(): with prob `latest_prob` return the newest checkpoint, otherwise a uniform draw from the
older ones. latest_prob=1.0 is pure 'latest-only' self-play (run B); 0.8 is the league (run C).
"""
from __future__ import annotations

import copy

import numpy as np


class League:
    def __init__(self, latest_prob: float = 0.8, seed: int = 0):
        self.latest_prob = latest_prob
        self.pool = []  # frozen policy copies, oldest first
        self.rng = np.random.default_rng(seed)

    def add(self, policy, name: str):
        p = copy.deepcopy(policy)
        p.eval()
        p.name = name
        for q in p.parameters():
            q.requires_grad_(False)
        self.pool.append(p)

    def latest(self):
        return self.pool[-1]

    def sample(self):
        if len(self.pool) == 1 or self.rng.random() < self.latest_prob:
            return self.pool[-1]
        return self.pool[int(self.rng.integers(len(self.pool) - 1))]

    def sample_per_env(self, n: int):
        return [self.sample() for _ in range(n)]
