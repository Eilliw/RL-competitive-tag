"""Scripted baselines sharing the act(obs_batch) interface.

Observation layouts (MPE2 simple_tag, 1v1, no obstacles):
  tagger: [self_vx, self_vy, self_px, self_py, evader_rel_x, evader_rel_y, evader_vx, evader_vy]
  evader: [self_vx, self_vy, self_px, self_py, tagger_rel_x, tagger_rel_y]
Actions: 0 stay, 1 left(-x), 2 right(+x), 3 down(-y), 4 up(+y)
"""
from __future__ import annotations

import numpy as np

DIRS = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.float32)


class RandomPolicy:
    def __init__(self, role, seed=0):
        self.role, self.name = role, f"random_{role}"
        self.rng = np.random.default_rng(seed)

    def seed(self, s):
        self.rng = np.random.default_rng(s)

    def act(self, obs):
        return self.rng.integers(0, 5, size=len(obs))


class GreedyTagger:
    """Pick the action whose direction best aligns with the vector to the evader."""
    role, name = "tagger", "greedy_tagger"

    def seed(self, s):
        pass

    def act(self, obs):
        rel = np.asarray(obs)[:, 4:6]
        scores = rel @ DIRS[1:].T  # (N, 4)
        return scores.argmax(1) + 1


class FleeEvader:
    """Maximise distance from the tagger after a one-step look-ahead, minus a soft wall penalty."""
    role, name = "evader", "flee_evader"

    def __init__(self, step=0.15, wall=0.8, wall_weight=4.0):
        self.step, self.wall, self.wall_weight = step, wall, wall_weight

    def seed(self, s):
        pass

    def act(self, obs):
        obs = np.asarray(obs)
        pos, vel = obs[:, 2:4], obs[:, 0:2]
        tagger = pos + obs[:, 4:6]
        nxt = pos[:, None, :] + 0.1 * vel[:, None, :] + self.step * DIRS[None]  # (N,5,2)
        dist = np.linalg.norm(nxt - tagger[:, None, :], axis=-1)
        over = np.clip(np.abs(nxt) - self.wall, 0, None).sum(-1)
        return (dist - self.wall_weight * over).argmax(1)


REGISTRY = {"random": None, "greedy": "tagger", "flee": "evader"}


def make(name, role):
    if name == "random":
        return RandomPolicy(role)
    if name == "greedy":
        assert role == "tagger"
        return GreedyTagger()
    if name == "flee":
        assert role == "evader"
        return FleeEvader()
    raise KeyError(name)
