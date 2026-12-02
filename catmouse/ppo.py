"""CleanRL-style PPO for one role against a (possibly per-env) frozen opponent.

Correctness note: a tag is a TRUE termination (no bootstrap). Hitting the step cap is a TRUNCATION:
we bootstrap by adding gamma * V(final_obs) to the last reward before the auto-reset, so the
evader's value function is not biased toward 'episodes always end at t=200'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .env import ROLES


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    num_envs: int = 8
    num_steps: int = 256
    epochs: int = 4
    minibatches: int = 4


class PPOLearner:
    def __init__(self, policy, cfg: PPOConfig, total_updates: int):
        self.policy, self.cfg = policy, cfg
        self.opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
        self.total_updates = max(1, total_updates)
        self.n_updates = 0
        self.role_idx = ROLES.index(policy.role)

    def _lr_anneal(self):
        frac = 1.0 - self.n_updates / self.total_updates
        self.opt.param_groups[0]["lr"] = max(frac, 0.0) * self.cfg.lr

    def rollout_and_update(self, vec, obs, opponents, opp_role):
        """opponents: list (len num_envs) of policies with .act(). Returns (next_obs, stats)."""
        cfg, pol, me = self.cfg, self.policy, self.policy.role
        N, T = cfg.num_envs, cfg.num_steps
        od = pol.obs_dim
        b_obs = torch.zeros(T, N, od)
        b_act = torch.zeros(T, N, dtype=torch.long)
        b_logp = torch.zeros(T, N)
        b_rew = torch.zeros(T, N)
        b_done = torch.zeros(T, N)
        b_val = torch.zeros(T, N)
        episodes = []
        # group envs by opponent object once per rollout
        groups = {}
        for i, o in enumerate(opponents):
            groups.setdefault(id(o), (o, []))[1].append(i)

        for t in range(T):
            raw = torch.as_tensor(obs[me])
            pol.obs_rms.update(raw)
            x = pol.obs_rms(raw)
            with torch.no_grad():
                d = pol.dist(x)
                a = d.sample()
                b_logp[t] = d.log_prob(a)
                b_val[t] = pol.value(x)
            b_obs[t], b_act[t] = x, a
            a_opp = np.zeros(N, dtype=np.int64)
            for o, idx in groups.values():
                a_opp[idx] = o.act(obs[opp_role][idx])
            a_me = a.numpy()
            a_t, a_e = (a_me, a_opp) if me == "tagger" else (a_opp, a_me)
            obs, rew, term, trunc, final_obs, eps = vec.step(a_t, a_e)
            r = rew[:, self.role_idx].copy()
            for i in np.nonzero(trunc)[0]:  # bootstrap truncated episodes
                with torch.no_grad():
                    fx = pol.obs_rms(torch.as_tensor(final_obs[i][me])[None])
                    r[i] += cfg.gamma * pol.value(fx).item()
            b_rew[t] = torch.as_tensor(r)
            b_done[t] = torch.as_tensor((term | trunc).astype(np.float32))
            episodes += eps

        with torch.no_grad():
            next_v = pol.value(pol.obs_rms(torch.as_tensor(obs[me])))
        adv = torch.zeros(T, N)
        last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else b_val[t + 1]
            nonterm = 1.0 - b_done[t]  # done at t => no bootstrap into the next (reset) state
            delta = b_rew[t] + cfg.gamma * nv * nonterm - b_val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + b_val

        self._lr_anneal()
        B = T * N
        f_obs, f_act, f_logp = b_obs.reshape(B, od), b_act.reshape(B), b_logp.reshape(B)
        f_adv, f_ret, f_val = adv.reshape(B), ret.reshape(B), b_val.reshape(B)
        mb = B // cfg.minibatches
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
        n = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(B)
            for s in range(0, B, mb):
                j = perm[s:s + mb]
                d = pol.dist(f_obs[j])
                logp = d.log_prob(f_act[j])
                ratio = (logp - f_logp[j]).exp()
                a_ = f_adv[j]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                v = pol.value(f_obs[j])
                v_loss = 0.5 * (v - f_ret[j]).pow(2).mean()
                ent = d.entropy().mean()
                loss = pg + cfg.vf_coef * v_loss - cfg.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pg_loss"] += pg.item()
                    stats["v_loss"] += v_loss.item()
                    stats["entropy"] += ent.item()
                    stats["approx_kl"] += ((ratio - 1) - (logp - f_logp[j])).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                n += 1
        stats = {k: v / n for k, v in stats.items()}
        self.n_updates += 1
        if episodes:
            stats["episodes"] = len(episodes)
            stats["tag_rate"] = float(np.mean([e["tagged"] for e in episodes]))
            stats["ep_len"] = float(np.mean([e["len"] for e in episodes]))
            stats["ep_return"] = float(np.mean([e[f"ret_{me}"] for e in episodes]))
        stats["lr"] = self.opt.param_groups[0]["lr"]
        return obs, stats
