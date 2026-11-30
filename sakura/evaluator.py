"""Model loading, local evaluation, and the batched GPU inference server.

Workers communicate with the GPU server through preallocated shared-memory
slots (one per worker) rather than pickled queues.  This keeps request latency
at a few microseconds and lets the server fill large FP16 batches.
"""
from __future__ import annotations

from .log import log

import os
import time

import numpy as np
import torch

from .go import POLICY_SIZE
from .net import build_net, load_state_compatible, value_scalar


def resolve(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def load_model(path: str, device: str = "cuda", cfg: dict | None = None):
    ckpt = torch.load(resolve(path), map_location="cpu", weights_only=False)
    model_cfg = cfg if cfg is not None else ckpt.get("config")
    model = build_net(model_cfg)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    load_state_compatible(model, state)
    model.eval()
    model.to(device)
    if device.startswith("cuda"):
        model.half()
    return model, model_cfg


class SharedBatch:
    """Per-worker shared-memory request/response slots."""

    def __init__(self, ctx, workers: int, planes=15, globals_=4, size=19, logits=POLICY_SIZE):
        self.workers = workers
        self.planes, self.globals, self.size, self.n_logits = planes, globals_, size, logits
        self.feat = ctx.RawArray("B", workers * planes * size * size)
        self.glob = ctx.RawArray("f", workers * globals_)
        self.logits = ctx.RawArray("f", workers * logits)
        self.value = ctx.RawArray("f", workers)
        self.ready = ctx.RawArray("i", workers)
        self.rid = ctx.RawArray("i", workers)
        self.model_id = ctx.RawArray("i", workers)
        self.pending = ctx.Value("i", 0, lock=True)
        self.stop = ctx.RawValue("i", 0)
        self.engine_ready = ctx.RawValue("i", 0)
        self._make_views()

    def _make_views(self) -> None:
        w = self.workers
        self.feat_np = np.frombuffer(self.feat, dtype=np.uint8).reshape(w, self.planes, self.size, self.size)
        self.glob_np = np.frombuffer(self.glob, dtype=np.float32).reshape(w, self.globals)
        self.logits_np = np.frombuffer(self.logits, dtype=np.float32).reshape(w, self.n_logits)
        self.value_np = np.frombuffer(self.value, dtype=np.float32)
        self.ready_np = np.frombuffer(self.ready, dtype=np.intc)

    def addresses(self):
        ready = np.frombuffer(self.ready, dtype=np.intc)
        model = np.frombuffer(self.model_id, dtype=np.intc)
        return (
            int(self.feat_np.ctypes.data),
            int(self.glob_np.ctypes.data),
            int(self.logits_np.ctypes.data),
            int(self.value_np.ctypes.data),
            int(ready.ctypes.data),
            int(model.ctypes.data),
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        for k in ("feat_np", "glob_np", "logits_np", "value_np"):
            state.pop(k, None)
        return state
    def __setstate__(self, state):
        self.__dict__.update(state)
        self._make_views()


class RemoteEvaluator:
    """Worker-side handle to the shared-memory inference server."""

    __slots__ = ("batch", "wid", "model_id", "counter", "evals")

    def __init__(self, batch: SharedBatch, wid: int, model_id: int = 0):
        self.batch = batch
        self.wid = wid
        self.model_id = model_id
        self.counter = 0
        self.evals = 0

    def eval(self, feat: np.ndarray, glob: np.ndarray) -> tuple[np.ndarray, float]:
        b = self.batch
        w = self.wid
        b.feat_np[w] = feat
        b.glob_np[w] = glob
        b.rid[w] = self.counter
        b.model_id[w] = self.model_id
        b.ready[w] = 1
        while b.ready[w] == 1:
            time.sleep(0.00005)
        if b.ready[w] < 0:
            raise RuntimeError("inference server stopped")
        logits = b.logits_np[w].copy()
        value = float(b.value_np[w])
        b.ready[w] = 0
        self.counter += 1
        self.evals += 1
        return logits, value


class ModelEvaluator:
    """Single-process evaluator (GTP, tests, benchmarks)."""

    def __init__(self, model, device: str = "cuda"):
        self.model = model
        self.device = device
        self.dtype = next(model.parameters()).dtype

    @torch.inference_mode()
    def eval(self, feat: np.ndarray, glob: np.ndarray) -> tuple[np.ndarray, float]:
        x = torch.from_numpy(np.ascontiguousarray(feat)).unsqueeze(0).to(self.device).to(self.dtype)
        g = torch.from_numpy(np.ascontiguousarray(glob)).unsqueeze(0).to(self.device).to(self.dtype)
        out = self.model(x, g)
        logits = out["policy"][0].float().cpu().numpy()
        value = float(value_scalar(out)[0])
        return logits, value


class GraphRunner:
    """CUDA-graph captured forward pass for fixed batch buckets."""

    def __init__(self, model, device, buckets, planes=15, globals_=4, size=19):
        self.model = model
        self.device = device
        self.dtype = next(model.parameters()).dtype
        self.buckets = sorted(set(int(b) for b in buckets if int(b) >= 1))
        self.max_bucket = max(self.buckets)
        self.entries: dict[int, tuple] = {}
        self.failed = False
        if not device.startswith("cuda"):
            self.failed = True
            return
        try:
            for b in self.buckets:
                x = torch.zeros(b, planes, size, size, device=device, dtype=self.dtype)
                g = torch.zeros(b, globals_, device=device, dtype=self.dtype)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream), torch.inference_mode():
                    for _ in range(2):
                        model(x, g)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream), torch.inference_mode():
                    with torch.cuda.graph(graph):
                        out = model(x, g)
                torch.cuda.current_stream().wait_stream(stream)
                self.entries[b] = (x, g, graph, out)
        except Exception as exc:  # pragma: no cover - hardware dependent
            log(f"[infer] CUDA graph capture failed: {exc}", flush=True)
            self.entries = {}
            self.failed = True

    def run(self, feats: np.ndarray, globs: np.ndarray):
        b = feats.shape[0]
        bucket = next((x for x in self.buckets if x >= b), None)
        if bucket is None or bucket not in self.entries:
            return None
        x, g, graph, out = self.entries[bucket]
        x[:b].copy_(torch.from_numpy(feats).to(device=self.device, dtype=self.dtype, non_blocking=True))
        g[:b].copy_(torch.from_numpy(globs).to(device=self.device, dtype=self.dtype, non_blocking=True))
        graph.replay()
        logits = out["policy"][:b].float().cpu().numpy()
        vals = value_scalar(out)[:b].float().cpu().numpy()
        return logits, vals


def inference_server_main(
    batch: SharedBatch,
    model_paths: list[str],
    max_batch: int,
    timeout: float,
    device: str,
    stop_evt,
    cfg: dict | None = None,
    engine_paths: list[str] | None = None,
):
    try:
        with open("/root/autodl-tmp/srv_debug.txt", "a") as f:
            f.write(f"start pid={os.getpid()} engine={engine_paths}\n")
    except Exception:
        pass
    if engine_paths:
        print(f"[srv] engine branch {engine_paths} pid={os.getpid()}", flush=True)
        from .trt_cpp import run_server
        print("[srv] extension imported", flush=True)
        batch.stop.value = 0
        run_server(engine_paths[0], batch, min(max_batch, batch.workers), timeout)
        return
    torch.set_num_threads(2)
    try:
        os.nice(-10)
    except Exception:
        pass
    models = []
    runners = []
    for mid, path in enumerate(model_paths):
        eng = engine_paths[mid] if engine_paths else None
        if eng:
            from .trt_runner import TRTRunner
            models.append(None)
            runners.append(TRTRunner(eng, max_batch))
            continue
        model, mcfg = load_model(path, device=device, cfg=cfg)
        models.append(model)
        buckets = [b for b in (8, 16, 32, 64, 96, 128, 256) if b <= max_batch]
        if max_batch not in buckets:
            buckets.append(max_batch)
        nc = mcfg["net"]
        runners.append(
            GraphRunner(model, device, buckets, nc["planes"], nc["globals"], nc["input_size"])
        )

    workers = batch.workers
    n_req = n_batch = 0
    acc = {"collect": 0.0, "stack": 0.0, "run": 0.0, "post": 0.0}
    last_report = time.monotonic()
    while not stop_evt.is_set():
        t_loop = time.monotonic()
        idxs: list[int] = []
        first_seen = None
        while not stop_evt.is_set():
            now = time.monotonic()
            ready_idxs = np.flatnonzero(batch.ready_np[:workers] == 1).tolist()
            if ready_idxs:
                if first_seen is None:
                    first_seen = now
                idxs = ready_idxs
                if len(idxs) >= max_batch:
                    idxs = idxs[:max_batch]
                    break
                if now - first_seen >= timeout:
                    break
            elif idxs:
                if now - first_seen >= timeout:
                    break
            time.sleep(0.00005)
        if not idxs:
            continue
        t_collect = time.monotonic()

        groups: dict[int, list[int]] = {}
        for i in idxs:
            groups.setdefault(int(batch.model_id[i]), []).append(i)
        for mid, items in groups.items():
            feats = batch.feat_np[items]
            globs = batch.glob_np[items]
            t_stack = time.monotonic()
            result = runners[mid].run(feats, globs)
            t_run = time.monotonic()
            if result is None:
                dt = next(models[mid].parameters()).dtype
                x = torch.from_numpy(feats).to(device).to(dt)
                g = torch.from_numpy(globs).to(device).to(dt)
                with torch.inference_mode():
                    out = models[mid](x, g)
                    logits = out["policy"].float().cpu().numpy()
                    vals = value_scalar(out).float().cpu().numpy()
            else:
                logits, vals = result
            batch.logits_np[items] = logits
            batch.value_np[items] = vals
            for wid in items:
                batch.ready[wid] = 2
            t_post = time.monotonic()
            acc["collect"] += t_collect - t_loop
            acc["stack"] += t_stack - t_collect
            acc["run"] += t_run - t_stack
            acc["post"] += t_post - t_run

        n_req += len(idxs)
        n_batch += 1
        now = time.monotonic()
        if now - last_report > 10:
            nb = max(n_batch, 1)
            log(
                f"[infer] {n_req} evals in {n_batch} batches "
                f"(avg {n_req/nb:.1f}), {n_req/(now-last_report):.0f} evals/s | "
                f"collect {acc['collect']/nb*1000:.1f}ms stack {acc['stack']/nb*1000:.1f}ms "
                f"run {acc['run']/nb*1000:.1f}ms post {acc['post']/nb*1000:.1f}ms",
                flush=True,
            )
            n_req = n_batch = 0
            for k in acc:
                acc[k] = 0.0
            last_report = now

    for i in range(workers):
        if batch.ready[i] == 1:
            batch.ready[i] = -1
