"""Train one run.   python scripts/train.py --config configs/C_league.yaml --seed 0"""
import argparse
import os

import _path  # noqa: F401
from catmouse.config import load_config
from catmouse.selfplay import train

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(_path.ROOT, "results", "runs"))
a = ap.parse_args()
cfg = load_config(a.config)
out = os.path.join(a.out, f"{cfg['name']}_s{a.seed}")
print(f"training {cfg['name']} seed={a.seed} -> {out}")
train(cfg, a.seed, out)
