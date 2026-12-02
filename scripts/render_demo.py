"""Render a GIF of one or more episodes.

  python scripts/render_demo.py --tagger results/runs/C_league_s0/checkpoints/tagger_final.pt \
      --evader results/runs/C_league_s0/checkpoints/evader_final.pt --out results/figures/demo.gif
"""
import argparse
import os

import imageio.v2 as imageio
import numpy as np

import _path  # noqa: F401
from catmouse.env import TagWrapper
from catmouse.policies import load_agent

ap = argparse.ArgumentParser()
ap.add_argument("--tagger", default="greedy")
ap.add_argument("--evader", default="flee")
ap.add_argument("--out", default=os.path.join(_path.ROOT, "results", "figures", "demo.gif"))
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--speed", type=float, default=1.3)
a = ap.parse_args()

t, e = load_agent(a.tagger, "tagger"), load_agent(a.evader, "evader")
for p, s in ((t, a.seed), (e, a.seed + 1)):
    p.seed(s)
env = TagWrapper(render_mode="rgb_array", evader_speed=a.speed)
frames = []
step = max(1, 700 // a.size)
for ep in range(a.episodes):
    o = env.reset(seed=a.seed * 1000 + ep)
    done = False
    while not done:
        frames.append(env.render()[::step, ::step])
        o, _, te, tr, info = env.step(t.act(o["tagger"][None])[0], e.act(o["evader"][None])[0])
        done = te or tr
    f = env.render()[::step, ::step].copy()
    if info["tagged"]:  # flash a red border on the tag frame
        f[:6], f[-6:], f[:, :6], f[:, -6:] = (220, 40, 40), (220, 40, 40), (220, 40, 40), (220, 40, 40)
    frames += [f] * 10
    print(f"episode {ep}: {'TAGGED' if info['tagged'] else 'survived'} at t={info['t']}")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
imageio.mimsave(a.out, [np.asarray(x) for x in frames], duration=1 / a.fps, loop=0)
print("wrote", a.out, len(frames), "frames")
