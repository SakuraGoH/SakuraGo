"""Compare TensorRT FP16 and INT8 engines on real calibration positions."""
from __future__ import annotations

import argparse

import numpy as np
import tensorrt as trt
import torch


def run_engine(path: str, feat: np.ndarray, glob: np.ndarray):
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    with open(path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()
    b = feat.shape[0]
    ctx.set_input_shape("x", (b, 15, 19, 19))
    ctx.set_input_shape("g", (b, 14))
    dev_x = torch.from_numpy(feat).cuda()
    dev_g = torch.from_numpy(glob).cuda()
    ctx.set_tensor_address("x", int(dev_x.data_ptr()))
    ctx.set_tensor_address("g", int(dev_g.data_ptr()))
    names = ["policy", "value", "ownership", "score", "score_logits"]
    outs = {}
    for name in names:
        shape = tuple(ctx.get_tensor_shape(name))
        t = torch.empty(shape, dtype=torch.float32, device="cuda")
        outs[name] = t
        ctx.set_tensor_address(name, int(t.data_ptr()))
    stream = torch.cuda.current_stream().cuda_stream
    ctx.execute_async_v3(stream)
    torch.cuda.current_stream().synchronize()
    return {k: v.cpu().numpy() for k, v in outs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16", default="/root/autodl-tmp/sakura_fp16.engine")
    ap.add_argument("--int8", default="/root/autodl-tmp/sakura_int8.engine")
    ap.add_argument("--calib", default="/root/autodl-tmp/calib.npz")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    d = np.load(args.calib)
    feat = d["feat"][: args.batch].astype(np.float32)
    glob = d["glob"][: args.batch].astype(np.float32)
    a = run_engine(args.fp16, feat, glob)
    b = run_engine(args.int8, feat, glob)
    pa, pb = a["policy"], b["policy"]
    top1 = (pa.argmax(1) == pb.argmax(1)).mean()
    va = a["value"].argmax(1)
    vb = b["value"].argmax(1)
    print("policy top1 agree", float(top1))
    print("policy max abs", float(np.abs(pa - pb).max()))
    print("value agree", float((va == vb).mean()))
    print("value max abs", float(np.abs(a["value"] - b["value"]).max()))
    print("ownership mse", float(((a["ownership"] - b["ownership"]) ** 2).mean()))
    print("score mae", float(np.abs(a["score"] - b["score"]).mean()))
    print("score_logits max abs", float(np.abs(a["score_logits"] - b["score_logits"]).max()))


if __name__ == "__main__":
    main()
