"""Throughput probe for the batched inference server (dummy clients)."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import time

import numpy as np

from .config import load_config
from .evaluator import RemoteEvaluator, SharedBatch, inference_server_main


def _client(wid, batch, duration, stats_q):
    ev = RemoteEvaluator(batch, wid, 0)
    rng = np.random.default_rng(wid)
    feat = rng.integers(0, 2, (15, 19, 19), dtype=np.uint8)
    glob = rng.random(14).astype(np.float32)
    n = 0
    t0 = time.time()
    while time.time() - t0 < duration:
        ev.eval(feat, glob)
        n += 1
    stats_q.put(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sakura_19x19.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    timeout = args.timeout if args.timeout is not None else float(cfg["selfplay"]["batch_timeout_ms"]) / 1000.0
    ctx = mp.get_context("spawn")
    workers = min(args.workers, args.batch)
    batch = SharedBatch(ctx, workers, int(cfg["net"]["planes"]), int(cfg["net"]["globals"]),
                        int(cfg["net"]["input_size"]))
    stats_q = ctx.Queue()
    stop = ctx.Event()
    server = ctx.Process(
        target=inference_server_main,
        args=(batch, [os.path.abspath(args.model)],
              args.batch, timeout, cfg["run"]["device"], stop, cfg),
        daemon=True,
    )
    server.start()
    clients = [
        ctx.Process(target=_client, args=(w, batch, args.seconds, stats_q), daemon=True)
        for w in range(workers)
    ]
    t0 = time.time()
    for c in clients:
        c.start()
    total = 0
    for c in clients:
        c.join()
        try:
            total += stats_q.get(timeout=5)
        except queue.Empty:
            pass
    elapsed = time.time() - t0
    stop.set()
    server.join(timeout=20)
    print(f"workers={workers} batch={args.batch} evals={total} in {elapsed:.1f}s -> {total/max(elapsed,1e-9):.0f} evals/s")


if __name__ == "__main__":
    main()
