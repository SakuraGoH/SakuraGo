"""Export policy/value only for TensorRT self-play inference."""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from sakura.config import load_config
from sakura.evaluator import load_model


class W(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, g):
        o = self.m(x, g)
        return o["policy"], o["value"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sakura_19x19.yaml")
    ap.add_argument("--checkpoint", default="runs/sakura19/models/best.pt")
    ap.add_argument("--out", default="/root/autodl-tmp/b6_sp.onnx")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model, _ = load_model(args.checkpoint, device="cpu", cfg=cfg)
    w = W(model).eval()
    x = torch.zeros(1, int(cfg["net"]["planes"]), 19, 19)
    g = torch.zeros(1, int(cfg["net"]["globals"]))
    with torch.no_grad():
        torch.onnx.export(
            w, (x, g), args.out,
            input_names=["x", "g"], output_names=["policy", "value"],
            dynamic_axes={"x": {0: "batch"}, "g": {0: "batch"},
                          "policy": {0: "batch"}, "value": {0: "batch"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
