"""Benchmark TensorRT FP16 vs INT8 across residual depth and channel width."""
from __future__ import annotations

import csv
import os
import re
import subprocess
import time

import torch
import torch.nn as nn

from sakura.config import load_config
from sakura.net import build_net, count_params

OUT = "/root/autodl-tmp/trt_shapes"
TRT = "/root/autodl-tmp/TensorRT-10.16.1.11"
CALIB = "/root/autodl-tmp/calib.npz"
CONFIGS = [
    (6, 96), (6, 128), (6, 192), (6, 256), (6, 384),
    (12, 96), (12, 256), (12, 384),
    (18, 96), (18, 256), (18, 384),
]


class Wrap(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, g):
        o = self.model(x, g)
        return o["policy"], o["value"], o["ownership"], o["score"]


def env():
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = TRT + "/lib:" + e.get("LD_LIBRARY_PATH", "")
    e["PYTHONPATH"] = "/root/SakuraGo"
    return e


def run(cmd, timeout=1800):
    p = subprocess.run(cmd, env=env(), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def build_fp16(onnx, engine):
    t0 = time.time()
    rc, out = run([
        TRT + "/bin/trtexec", "--onnx=" + onnx, "--fp16",
        "--shapes=x:128x15x19x19,g:128x14",
        "--saveEngine=" + engine, "--skipInference",
    ])
    if rc != 0:
        raise RuntimeError(out[-2000:])
    return time.time() - t0


def build_int8(onnx, engine, cache):
    t0 = time.time()
    rc, out = run([
        "/root/miniconda3/bin/python", "/root/SakuraGo/tools/build_trt_int8.py",
        "--onnx", onnx, "--engine", engine, "--calib", CALIB, "--cache", cache,
    ])
    if rc != 0:
        raise RuntimeError(out[-2000:])
    return time.time() - t0


def bench(engine):
    rc, out = run([
        TRT + "/bin/trtexec", "--loadEngine=" + engine,
        "--shapes=x:128x15x19x19,g:128x14",
        "--warmUp=100", "--iterations=200",
    ])
    if rc != 0:
        raise RuntimeError(out[-2000:])
    ms = re.search(r"GPU Compute Time:.*?mean = ([0-9.]+) ms", out)
    qps = re.search(r"Throughput: ([0-9.]+) qps", out)
    if not ms:
        raise RuntimeError("no timing\n" + out[-2000:])
    return float(ms.group(1)), float(qps.group(1)) if qps else 0.0


def main():
    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, "results.csv")
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["blocks", "channels", "params", "fp16_ms", "int8_ms",
                        "fp16_over_int8", "fp16_qps", "int8_qps",
                        "fp16_build_s", "int8_build_s"])
        for blocks, channels in CONFIGS:
            tag = f"b{blocks}c{channels}"
            onnx = os.path.join(OUT, tag + ".onnx")
            fp16 = os.path.join(OUT, tag + "_fp16.engine")
            int8 = os.path.join(OUT, tag + "_int8.engine")
            cache = os.path.join(OUT, tag + ".cache")
            cfg = load_config("configs/sakura_19x19.yaml")
            cfg["net"].update(blocks=blocks, channels=channels, score_bins=0)
            model = build_net(cfg).eval()
            params = count_params(model)
            if not os.path.exists(onnx):
                with torch.no_grad():
                    torch.onnx.export(
                        Wrap(model).eval(),
                        (torch.zeros(1, 15, 19, 19), torch.zeros(1, 14)),
                        onnx, input_names=["x", "g"],
                        output_names=["policy", "value", "ownership", "score"],
                        dynamic_axes={"x": {0: "batch"}, "g": {0: "batch"},
                                      "policy": {0: "batch"}, "value": {0: "batch"},
                                      "ownership": {0: "batch"}, "score": {0: "batch"}},
                        opset_version=17, do_constant_folding=True, dynamo=False,
                    )
            tfp = build_fp16(onnx, fp16) if not os.path.exists(fp16) else 0.0
            tint = build_int8(onnx, int8, cache) if not os.path.exists(int8) else 0.0
            fms, fq = bench(fp16)
            ims, iq = bench(int8)
            ratio = fms / ims
            print(f"{tag}: params {params/1e6:.2f}M fp16 {fms:.3f}ms int8 {ims:.3f}ms "
                  f"speedup {ratio:.3f}x", flush=True)
            w.writerow([blocks, channels, params, fms, ims, ratio, fq, iq, tfp, tint])
            f.flush()


if __name__ == "__main__":
    main()
