"""Build a TensorRT INT8 engine for SakuraGo with an entropy calibrator."""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import tensorrt as trt
import torch


class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, path: str, cache: str, batch: int = 64):
        trt.IInt8EntropyCalibrator2.__init__(self)
        d = np.load(path)
        self.feat = d["feat"].astype(np.float32)
        self.glob = d["glob"].astype(np.float32)
        self.batch = batch
        self.cache = cache
        self.i = 0
        self.dev_x = torch.empty((batch, 15, 19, 19), device="cuda", dtype=torch.float32)
        self.dev_g = torch.empty((batch, 14), device="cuda", dtype=torch.float32)

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.i >= len(self.feat):
            return None
        j = min(self.i + self.batch, len(self.feat))
        x = self.feat[self.i:j]
        g = self.glob[self.i:j]
        if len(x) < self.batch:
            x = np.concatenate([x, np.repeat(x[-1:], self.batch - len(x), axis=0)])
            g = np.concatenate([g, np.repeat(g[-1:], self.batch - len(g), axis=0)])
        self.dev_x.copy_(torch.from_numpy(x))
        self.dev_g.copy_(torch.from_numpy(g))
        self.i = j
        return [int(self.dev_x.data_ptr()), int(self.dev_g.data_ptr())]

    def read_calibration_cache(self):
        if os.path.exists(self.cache):
            with open(self.cache, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache, "wb") as f:
            f.write(cache)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/root/autodl-tmp/sakura_b6c96.onnx")
    ap.add_argument("--calib", default="/root/autodl-tmp/calib.npz")
    ap.add_argument("--cache", default="/root/autodl-tmp/calib.cache")
    ap.add_argument("--engine", default="/root/autodl-tmp/sakura_int8.engine")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("ONNX error", parser.get_error(i))
            raise SystemExit(1)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.INT8)
    if not args.no_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    config.int8_calibrator = Calibrator(args.calib, args.cache, 64)
    profile = builder.create_optimization_profile()
    x = network.get_input(0)
    g = network.get_input(1)
    profile.set_shape(x.name, (1, 15, 19, 19), (args.batch, 15, 19, 19), (args.batch, 15, 19, 19))
    profile.set_shape(g.name, (1, 14), (args.batch, 14), (args.batch, 14))
    config.add_optimization_profile(profile)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("engine build failed")
    with open(args.engine, "wb") as f:
        f.write(serialized)
    print("built", args.engine, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
