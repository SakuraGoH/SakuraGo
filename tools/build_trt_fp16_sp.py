"""Build a TensorRT FP16 policy/value engine for self-play."""
from __future__ import annotations

import argparse
import time

import tensorrt as trt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/root/autodl-tmp/b6_sp.onnx")
    ap.add_argument("--engine", default="/root/autodl-tmp/b6_sp_fp16.engine")
    ap.add_argument("--batch", type=int, default=128)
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
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape(network.get_input(0).name, (args.batch, 15, 19, 19),
                      (args.batch, 15, 19, 19), (args.batch, 15, 19, 19))
    profile.set_shape(network.get_input(1).name, (args.batch, 14), (args.batch, 14), (args.batch, 14))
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
