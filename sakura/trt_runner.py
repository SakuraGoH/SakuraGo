"""TensorRT policy/value runner for self-play inference servers."""
from __future__ import annotations

import os

import numpy as np
import torch


class TRTRunner:
    def __init__(self, engine_path: str, max_batch: int = 128):
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.max_batch = int(max_batch)
        self.stream = torch.cuda.current_stream().cuda_stream
        self.outs = {}

    def run(self, feats: np.ndarray, globs: np.ndarray):
        b = int(feats.shape[0])
        ctx = self.ctx
        ctx.set_input_shape("x", (b, 15, 19, 19))
        ctx.set_input_shape("g", (b, 14))
        x = torch.from_numpy(feats).cuda().float()
        g = torch.from_numpy(globs).cuda().float()
        ctx.set_tensor_address("x", int(x.data_ptr()))
        ctx.set_tensor_address("g", int(g.data_ptr()))
        pol = torch.empty((b, 362), dtype=torch.float32, device="cuda")
        val = torch.empty((b, 3), dtype=torch.float32, device="cuda")
        ctx.set_tensor_address("policy", int(pol.data_ptr()))
        ctx.set_tensor_address("value", int(val.data_ptr()))
        ctx.execute_async_v3(self.stream)
        torch.cuda.current_stream().synchronize()
        p = pol.cpu().numpy()
        v = torch.softmax(val, dim=1) * torch.tensor([-1.0, 0.0, 1.0], device=val.device)
        return p, v.sum(dim=1).cpu().numpy()
