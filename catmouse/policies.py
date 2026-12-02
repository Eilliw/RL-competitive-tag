"""MLP actor-critic (2x64 tanh), one network per role, with built-in running obs normalisation.

Shared interface for every agent (learned or scripted):  policy.act(obs_batch) -> np.ndarray[int]
Checkpoint format: torch.save({"role", "obs_dim", "n_actions", "hidden", "state_dict", "meta"}, path)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class RunningMeanStd(nn.Module):
    def __init__(self, dim, eps=1e-4, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean += delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta.pow(2) * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = 5, hidden: int = 64, role: str = ""):
        super().__init__()
        self.role, self.obs_dim, self.n_actions, self.hidden = role, obs_dim, n_actions, hidden
        self.obs_rms = RunningMeanStd(obs_dim)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0))
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, n_actions), std=0.01))
        self.name = role
        self.deterministic = False
        self._gen = None

    def value(self, obs_n):
        return self.critic(obs_n).squeeze(-1)

    def dist(self, obs_n):
        return Categorical(logits=self.actor(obs_n))

    def seed(self, s: int):
        self._gen = torch.Generator().manual_seed(int(s))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        x = self.obs_rms(torch.as_tensor(np.asarray(obs, np.float32)))
        logits = self.actor(x)
        if self.deterministic:
            return logits.argmax(-1).numpy()
        probs = torch.softmax(logits, -1)
        return torch.multinomial(probs, 1, generator=self._gen).squeeze(-1).numpy()

    def save(self, path, **meta):
        torch.save({"role": self.role, "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                    "hidden": self.hidden, "state_dict": self.state_dict(), "meta": meta}, path)

    @classmethod
    def load(cls, path, name: str | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        p = cls(ck["obs_dim"], ck["n_actions"], ck["hidden"], ck["role"])
        p.load_state_dict(ck["state_dict"])
        p.eval()
        p.name = name or str(path)
        p.meta = ck.get("meta", {})
        return p


def load_agent(spec: str, role: str):
    """'random' | 'greedy' | 'flee' | path/to/ckpt.pt"""
    from . import scripted
    if spec in scripted.REGISTRY:
        return scripted.make(spec, role)
    return ActorCritic.load(spec)
