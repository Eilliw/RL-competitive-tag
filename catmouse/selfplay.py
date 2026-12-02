"""Alternating training loop.

One generation = train tagger K updates vs. frozen evader(s) -> checkpoint -> train evader K updates
vs. frozen tagger(s) -> checkpoint. Both roles get exactly the same number of env steps.

mode: "fixed"    -> tagger vs. flee-evader, evader vs. greedy-tagger (run A, Q1 control)
      "selfplay" -> opponents drawn from a League with `latest_prob` (1.0 = run B, 0.8 = run C)
"""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch

from .env import OBS_DIM, ROLES, VecTag
from .league import League
from .policies import ActorCritic
from .ppo import PPOConfig, PPOLearner
from .scripted import FleeEvader, GreedyTagger


def curriculum_speed(gen: int, cur: dict) -> float:
    """Fixed linear ramp of evader max_speed over the first `ramp_generations` generations."""
    if not cur or not cur.get("enabled", True):
        return cur.get("end", 1.3) if cur else 1.3
    s0, s1, n = cur["start"], cur["end"], cur["ramp_generations"]
    if n <= 1:
        return s1
    frac = min(1.0, (gen - 1) / (n - 1))
    return s0 + frac * (s1 - s0)


LOG_FIELDS = ["gen", "role", "update", "global_step", "role_step", "evader_speed", "opponents",
              "tag_rate", "ep_len", "ep_return", "episodes", "pg_loss", "v_loss", "entropy",
              "approx_kl", "clipfrac", "lr", "wall_time"]


def train(cfg: dict, seed: int, out_dir: str, verbose: bool = True) -> str:
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**cfg, "seed": seed}, f, indent=2)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    pcfg = PPOConfig(**cfg.get("ppo", {}))
    G, K = cfg["generations"], cfg["updates_per_gen"]
    mode = cfg["mode"]
    pols = {r: ActorCritic(OBS_DIM[r], hidden=cfg.get("hidden", 64), role=r) for r in ROLES}
    learners = {r: PPOLearner(pols[r], pcfg, G * K) for r in ROLES}
    env_kw = cfg.get("env", {})
    vec = VecTag(pcfg.num_envs, seed=seed, **env_kw)
    ck = lambda name: os.path.join(out_dir, "checkpoints", name)

    if mode == "selfplay":
        leagues = {r: League(cfg["league"]["latest_prob"], seed=seed * 10 + i) for i, r in enumerate(ROLES)}
        for r in ROLES:
            leagues[r].add(pols[r], f"{r}_g0")
            pols[r].save(ck(f"{r}_g0.pt"), gen=0, seed=seed)
    elif mode == "fixed":
        fixed = {"tagger": GreedyTagger(), "evader": FleeEvader()}
    else:
        raise ValueError(mode)

    log_f = open(os.path.join(out_dir, "train_log.csv"), "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=LOG_FIELDS, extrasaction="ignore")
    log.writeheader()
    t0, gstep = time.time(), 0
    role_step = {r: 0 for r in ROLES}
    step_per_update = pcfg.num_envs * pcfg.num_steps
    for g in range(1, G + 1):
        speed = curriculum_speed(g, cfg.get("curriculum", {}))
        vec.set_evader_speed(speed)
        for role in ROLES:
            opp = "evader" if role == "tagger" else "tagger"
            obs = vec.reset()
            tr = []
            for k in range(K):
                if mode == "selfplay":
                    opps = leagues[opp].sample_per_env(pcfg.num_envs)
                else:
                    opps = [fixed[opp]] * pcfg.num_envs
                obs, st = learners[role].rollout_and_update(vec, obs, opps, opp)
                gstep += step_per_update
                role_step[role] += step_per_update
                names = sorted({o.name for o in opps})
                row = {"gen": g, "role": role, "update": learners[role].n_updates, "global_step": gstep,
                       "role_step": role_step[role], "evader_speed": round(speed, 4),
                       "opponents": "|".join(names), "wall_time": round(time.time() - t0, 1), **st}
                log.writerow(row)
                if "tag_rate" in st:
                    tr.append(st["tag_rate"])
            log_f.flush()
            pols[role].save(ck(f"{role}_g{g}.pt"), gen=g, seed=seed, evader_speed=speed)
            if mode == "selfplay":
                leagues[role].add(pols[role], f"{role}_g{g}")
            if verbose:
                print(f"[gen {g:2d}] {role:6s} speed={speed:.2f} train_tag_rate={np.mean(tr[-10:]):.3f} "
                      f"steps={gstep} t={time.time() - t0:.0f}s", flush=True)
    for r in ROLES:
        pols[r].save(ck(f"{r}_final.pt"), gen=G, seed=seed)
    log_f.close()
    return out_dir
