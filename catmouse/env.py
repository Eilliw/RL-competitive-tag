"""TagWrapper: 1v1 MPE2 Simple Tag with terminate-on-tag, per-step shaping and a speed curriculum.

Design decisions (documented in the report):
  * A tag (first collision) is a TRUE termination. The step cap (max_cycles) is a TRUNCATION.
  * Step shaping: tagger -0.01 / evader +0.01 per non-terminal step.
  * Tag reward: tagger +10, evader -10 (MPE default magnitudes, paid once since the match ends).
  * Boundary: the MPE evader boundary penalty (|x|>0.9) is KEPT (there are no walls, so without it
    the faster evader can simply run away forever). The tagger stays unbounded, as in MPE.
  * Observations are left exactly as MPE emits them (tagger 8-dim, evader 6-dim; the evader does not
    see the tagger's velocity). This asymmetry is reported, not removed. Normalisation is a running
    mean/std inside each policy (see policies.RunningMeanStd).
  * Curriculum: the evader's max_speed is overwritten on the world object (accel is untouched).
"""
from __future__ import annotations

import numpy as np

try:  # mpe2 >= 1.2 ships simple_tag_v4 only
    from mpe2 import simple_tag_v4 as _simple_tag
except ImportError:  # older mpe2
    from mpe2 import simple_tag_v3 as _simple_tag

ROLES = ("tagger", "evader")
OBS_DIM = {"tagger": 8, "evader": 6}
N_ACTIONS = 5  # stay, left, right, down, up
TAGGER_ID, EVADER_ID = "adversary_0", "agent_0"
FULL_EVADER_SPEED = 1.3


def boundary_penalty(pos: np.ndarray) -> float:
    """MPE's evader out-of-bounds penalty, summed over x and y."""
    pen = 0.0
    for x in np.abs(pos):
        if x < 0.9:
            continue
        pen += (x - 0.9) * 10 if x < 1.0 else min(np.exp(2 * x - 2), 10)
    return float(pen)


class TagWrapper:
    def __init__(self, max_cycles: int = 200, step_reward: float = 0.01, tag_reward: float = 10.0,
                 boundary: bool = True, evader_speed: float = FULL_EVADER_SPEED,
                 render_mode: str | None = None):
        self.env = _simple_tag.parallel_env(num_good=1, num_adversaries=1, num_obstacles=0,
                                            max_cycles=max_cycles, render_mode=render_mode,
                                            dynamic_rescaling=False)
        self.raw = self.env.unwrapped
        self.max_cycles = max_cycles
        self.step_reward = step_reward
        self.tag_reward = tag_reward
        self.boundary = boundary
        self.evader_speed = evader_speed
        self.t = 0

    # --- agents on the world object (index 0 = adversary, 1 = good agent) ---
    @property
    def _tagger(self):
        return self.raw.world.agents[0]

    @property
    def _evader(self):
        return self.raw.world.agents[1]

    def set_evader_speed(self, speed: float) -> None:
        self.evader_speed = float(speed)
        self._evader.max_speed = self.evader_speed

    def is_tag(self) -> bool:
        d = np.linalg.norm(self._tagger.state.p_pos - self._evader.state.p_pos)
        return bool(d < self._tagger.size + self._evader.size)

    def reset(self, seed: int | None = None) -> dict:
        obs, _ = self.env.reset(seed=seed)
        self._evader.max_speed = self.evader_speed  # curriculum: re-apply every episode
        self.t = 0
        return {"tagger": obs[TAGGER_ID].astype(np.float32), "evader": obs[EVADER_ID].astype(np.float32)}

    def step(self, a_tagger: int, a_evader: int):
        obs, _, _, _, _ = self.env.step({TAGGER_ID: int(a_tagger), EVADER_ID: int(a_evader)})
        self.t += 1
        tagged = self.is_tag()
        terminated = tagged
        truncated = (not tagged) and self.t >= self.max_cycles
        if tagged:
            r_t, r_e = self.tag_reward, -self.tag_reward
        else:
            r_t, r_e = -self.step_reward, self.step_reward
        if self.boundary:
            r_e -= boundary_penalty(self._evader.state.p_pos)
        o = {"tagger": obs[TAGGER_ID].astype(np.float32), "evader": obs[EVADER_ID].astype(np.float32)}
        info = {"tagged": tagged, "t": self.t}
        return o, {"tagger": r_t, "evader": r_e}, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class VecTag:
    """N TagWrappers stepped in lock-step with auto-reset. Returns per-role stacked arrays."""

    def __init__(self, n: int, seed: int = 0, **kw):
        self.envs = [TagWrapper(**kw) for _ in range(n)]
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.ep_returns = np.zeros((n, 2))

    def set_evader_speed(self, s: float):
        for e in self.envs:
            e.set_evader_speed(s)

    def reset(self):
        obs = [e.reset(seed=int(self.rng.integers(2**31))) for e in self.envs]
        self.ep_returns[:] = 0
        return self._stack(obs)

    @staticmethod
    def _stack(obs):
        return {r: np.stack([o[r] for o in obs]) for r in ROLES}

    def step(self, a_t: np.ndarray, a_e: np.ndarray):
        obs, rew = [], np.zeros((self.n, 2), np.float32)
        term = np.zeros(self.n, bool)
        trunc = np.zeros(self.n, bool)
        final_obs = [None] * self.n
        episodes = []
        for i, e in enumerate(self.envs):
            o, r, te, tr, info = e.step(a_t[i], a_e[i])
            rew[i] = (r["tagger"], r["evader"])
            self.ep_returns[i] += rew[i]
            term[i], trunc[i] = te, tr
            if te or tr:
                final_obs[i] = o
                episodes.append({"tagged": info["tagged"], "len": info["t"],
                                 "ret_tagger": self.ep_returns[i, 0], "ret_evader": self.ep_returns[i, 1]})
                self.ep_returns[i] = 0
                o = e.reset(seed=int(self.rng.integers(2**31)))
            obs.append(o)
        return self._stack(obs), rew, term, trunc, final_obs, episodes
