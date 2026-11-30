"""Create a random FP16 checkpoint for architecture benchmarks."""
from __future__ import annotations

import argparse
import os

import torch

from sakura.config import load_config
from sakura.net import build_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sakura_19x19.yaml")
    ap.add_argument("--out", default="runs/sakura19/models/best.pt")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model = build_net(cfg).eval()
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": state, "config": cfg, "step": 0}, args.out)
    print("wrote", args.out, "params", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
