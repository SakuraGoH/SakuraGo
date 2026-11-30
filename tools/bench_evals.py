"""Measure b20c256 19x19 eval throughput vs worker count.

Each trial issues exactly 5000 NN evaluations in aggregate; 10 trials/config.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from sakura.config import load_config
from sakura.evaluator import RemoteEvaluator, SharedBatch, inference_server_main


def client(wid, batch, barrier, counter, lock, trials, out, stop):
    ev = RemoteEvaluator(batch, wid, 0)
    rng = np.random.default_rng(wid)
    feat = rng.integers(0, 2, (15, 19, 19), dtype=np.uint8)
    glob = rng.random(14).astype(np.float32)
    for _ in range(trials):
        barrier.wait()
        while not stop.is_set():
            with lock:
                if counter.value >= 5000:
                    break
                counter.value += 1
            ev.eval(feat, glob)
        barrier.wait()
    out.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sakura_19x19.yaml")
    ap.add_argument("--model", default="runs/sakura19/models/best.pt")
    ap.add_argument("--workers", default="16,32,48,64,80,96,128,160")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--evals", type=int, default=5000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ctx = mp.get_context("spawn")
    for w in [int(x) for x in args.workers.split(",") if x]:
        batch = SharedBatch(ctx, w, 15, 14, 19)
        stop = ctx.Event()
        server = ctx.Process(target=inference_server_main,
                             args=(batch, [os.path.abspath(args.model)], 128, 0.001,
                                   args.device, stop, cfg), daemon=True)
        barrier = ctx.Barrier(w + 1)
        counter = ctx.Value("i", 0, lock=False)
        lock = ctx.Lock()
        out = ctx.Queue()
        clients = [ctx.Process(target=client,
                               args=(i, batch, barrier, counter, lock, args.trials, out, stop),
                               daemon=True) for i in range(w)]
        server.start()
        for p in clients:
            p.start()
        rates = []
        for _ in range(args.trials):
            with lock:
                counter.value = 0
            t0 = time.time()
            barrier.wait()
            while counter.value < args.evals:
                time.sleep(0.0005)
            dt = time.time() - t0
            barrier.wait()
            rates.append(args.evals / max(dt, 1e-9))
        stop.set()
        for p in clients:
            p.join(timeout=10)
        server.terminate()
        server.join(timeout=10)
        print(f"workers={w} mean {np.mean(rates):.0f} evals/s "
              f"steady {np.mean(rates[1:]):.0f} median {np.median(rates):.0f} "
              f"min {np.min(rates):.0f} max {np.max(rates):.0f}", flush=True)
        for i in range(w):
            batch.ready[i] = -1


if __name__ == "__main__":
    main()
