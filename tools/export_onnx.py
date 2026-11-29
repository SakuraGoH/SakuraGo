"""Export the b6c96 network to ONNX for TensorRT INT8."""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from sakura.config import load_config
from sakura.evaluator import load_model


class ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, g):
        o = self.model(x, g)
        outs = [o["policy"], o["value"], o["ownership"], o["score"]]
        if "score_logits" in o:
            outs.append(o["score_logits"])
        return tuple(outs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sakura_19x19.yaml")
    ap.add_argument("--checkpoint", default="runs/sakura19/models/best.pt")
    ap.add_argument("--out", default="models/sakura_b6c96.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    cfg = load_config(args.config)
    model, _ = load_model(args.checkpoint, device="cpu", cfg=cfg)
    model.eval()
    wrapper = ExportWrapper(model).eval()
    x = torch.zeros(1, int(cfg["net"]["planes"]), 19, 19)
    g = torch.zeros(1, int(cfg["net"]["globals"]))
    out_names = ["policy", "value", "ownership", "score"]
    if int(cfg["net"].get("score_bins", 0)) > 0:
        out_names.append("score_logits")
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (x, g), args.out,
            input_names=["x", "g"], output_names=out_names,
            dynamic_axes={"x": {0: "batch"}, "g": {0: "batch"},
                          **{n: {0: "batch"} for n in out_names}},
            opset_version=args.opset, do_constant_folding=True, dynamo=False,
        )
    print("wrote", args.out, "outputs", out_names)


if __name__ == "__main__":
    main()
