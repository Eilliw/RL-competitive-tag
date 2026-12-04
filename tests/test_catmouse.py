"""Independent checks of the Cat and Mouse code. Run: .venv/bin/python -m pytest tests -v"""
import os

import numpy as np
import pytest
import torch

from catmouse.env import TagWrapper, boundary_penalty
from catmouse.evaluate import run_match, wilson
from catmouse.league import League
from catmouse.policies import ActorCritic
from catmouse.scripted import FleeEvader, GreedyTagger
from catmouse.selfplay import curriculum_speed

CUR = {"enabled": True, "start": 0.7, "end": 1.3, "ramp_generations": 5}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_curriculum_speed_ramp():
    got = [curriculum_speed(g, CUR) for g in (1, 2, 3, 4, 5, 10)]
    assert got == pytest.approx([0.7, 0.85, 1.0, 1.15, 1.3, 1.3])


def test_boundary_penalty_matches_mpe_formula():
    assert boundary_penalty(np.array([0.0, 0.0])) == 0.0
    assert boundary_penalty(np.array([0.95, 0.0])) == pytest.approx(0.5)
    assert boundary_penalty(np.array([-1.0, 0.0])) == pytest.approx(1.0)
    assert boundary_penalty(np.array([2.0, 0.0])) == pytest.approx(np.exp(2.0))
    assert boundary_penalty(np.array([5.0, 5.0])) == pytest.approx(20.0)  # capped at 10 per axis


def test_wilson_interval():
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.404, 0.596), abs=0.001)


def _place(env, tagger_xy, evader_xy):
    for ag, xy in ((env._tagger, tagger_xy), (env._evader, evader_xy)):
        ag.state.p_pos = np.array(xy, dtype=np.float64)
        ag.state.p_vel = np.zeros(2)


def test_tag_terminates_with_plus_minus_ten():
    env = TagWrapper(max_cycles=200)
    env.reset(seed=0)
    _place(env, [0, 0], [0, 0])
    _, r, terminated, truncated, info = env.step(0, 0)
    assert terminated and not truncated and info["tagged"]
    assert r == {"tagger": 10.0, "evader": -10.0}


def test_step_shaping_and_truncation_at_cap():
    env = TagWrapper(max_cycles=3)
    env.reset(seed=0)
    for k in range(3):
        _place(env, [-0.5, 0], [0.5, 0])
        _, r, terminated, truncated, _ = env.step(0, 0)
        assert r == {"tagger": -0.01, "evader": 0.01}  # evader inside |x|<0.9, so no boundary term
        assert not terminated
        assert truncated == (k == 2)


def test_evader_speed_reapplied_on_reset():
    env = TagWrapper()
    env.set_evader_speed(0.7)
    env.reset(seed=1)
    assert env._evader.max_speed == 0.7


def test_league_sampling_frequencies():
    class P(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, 1)
    lg = League(latest_prob=0.8, seed=0)
    for i in range(5):
        lg.add(P(), f"g{i}")
    names = [lg.sample().name for _ in range(10000)]
    assert names.count("g4") / 10000 == pytest.approx(0.8, abs=0.02)
    for old in ("g0", "g1", "g2", "g3"):  # older checkpoints share the remaining 20% uniformly
        assert names.count(old) / 10000 == pytest.approx(0.05, abs=0.015)
    latest_only = League(latest_prob=1.0, seed=0)
    for i in range(5):
        latest_only.add(P(), f"g{i}")
    assert {latest_only.sample().name for _ in range(200)} == {"g4"}
    assert all(not q.requires_grad for q in lg.latest().parameters())  # frozen


def test_scripted_agents_have_expected_tag_rates():
    r = run_match(GreedyTagger(), FleeEvader(), n_episodes=200, seed=12345)
    assert 0.30 <= r["tag_rate"] <= 0.44  # report: 0.37


def test_run_match_is_deterministic():
    a = run_match(GreedyTagger(), FleeEvader(), n_episodes=30, seed=7)
    b = run_match(GreedyTagger(), FleeEvader(), n_episodes=30, seed=7)
    assert a == b


def test_root_final_agents_are_run_C_seed0_final():
    for role in ("tagger", "evader"):
        a = torch.load(os.path.join(ROOT, f"{role}_final.pt"), weights_only=False)["state_dict"]
        b = torch.load(os.path.join(ROOT, "results/runs/C_league_s0/checkpoints", f"{role}_final.pt"),
                       weights_only=False)["state_dict"]
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_checkpoint_roundtrip_and_action_range():
    p = ActorCritic.load(os.path.join(ROOT, "tagger_final.pt"))
    acts = p.act(np.zeros((16, 8), dtype=np.float32))
    assert acts.shape == (16,) and acts.min() >= 0 and acts.max() <= 4
    assert (p.obs_dim, p.hidden, p.role) == (8, 64, "tagger")
