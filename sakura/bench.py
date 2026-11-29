"""Microbenchmarks: FP32/FP16 model throughput, FP16 training, search."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .config import load_config
from .go import GoBoard
from .mcts import Node, Search
from .net import build_net, sakura_loss


class RandomEvaluator:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def eval(self, feat, glob):
        return self.rng.normal(0, 0.5, 362).astype(np.float32), float(self.rng.normal())


def _make_model(cfg, mode, device):
    model = build_net(cfg).to(device).eval()
    if mode == "fp16" and device.startswith("cuda"):
        model.half()
    return model


def bench_forward(cfg, device, batches):
    results = {}
    with torch.no_grad():
        for mode in ("fp32", "fp16"):
            if mode == "fp16" and not device.startswith("cuda"):
                continue
            model = _make_model(cfg, mode, device)
            dtype = next(model.parameters()).dtype
            for b in batches:
                x = torch.randn(b, cfg["net"]["planes"], 19, 19, device=device, dtype=dtype)
                g = torch.rand(b, cfg["net"]["globals"], device=device, dtype=dtype)
                for _ in range(3):
                    model(x, g)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                n = 10
                t0 = time.time()
                for _ in range(n):
                    model(x, g)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / n
                results[(b, mode)] = (dt, b / dt)
    return results


def bench_train(cfg, device, batch, steps):
    model = build_net(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    x = torch.rand(batch, cfg["net"]["planes"], 19, 19, device=device)
    g = torch.rand(batch, cfg["net"]["globals"], device=device)
    pol = torch.softmax(torch.randn(batch, 362, device=device), dim=1)
    batch_d = {
        "policy": pol,
        "opp_policy": pol,
        "opp_mask": torch.ones(batch, device=device),
        "value": torch.randint(0, 3, (batch,), device=device),
        "ownership": torch.zeros(batch, 361, device=device),
        "score": torch.zeros(batch, device=device),
    }
    for step in range(steps + 3):
        if step == 3:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.float16, enabled=device.startswith("cuda")):
            out = model(x, g)
            loss, _ = sakura_loss(out, batch_d, cfg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.time() - t0
    return dt / steps, steps * batch / dt


def bench_search(cfg, visits=200, boards=3):
    ev = RandomEvaluator()
    searcher = Search(ev, cfg, np.random.default_rng(0))
    times = []
    for _ in range(boards):
        root = Node(GoBoard(int(cfg["board"]["size"])))
        t0 = time.time()
        searcher.run(root, visits, add_noise=True, forced=True)
        times.append(time.time() - t0)
    return sum(times) / len(times), visits / (sum(times) / len(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sakura_19x19.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batches", default="1,16,64,128")
    ap.add_argument("--search-visits", type=int, default=200)
    ap.add_argument("--train-batch", type=int, default=0)
    ap.add_argument("--train-steps", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config)
    batches = [int(b) for b in args.batches.split(",") if b]
    print("model params:", sum(p.numel() for p in build_net(cfg).parameters()))
    print("device:", args.device)
    res = bench_forward(cfg, args.device, batches)
    for (b, mode), (dt, rate) in res.items():
        print(f"batch {b:4d} {mode:6s} {dt*1000:8.2f} ms  {rate:9.1f} evals/s")
    if args.train_batch:
        dt, rate = bench_train(cfg, args.device, args.train_batch, args.train_steps)
        print(f"train batch {args.train_batch} fp16 {dt*1000:8.1f} ms/step {rate:8.1f} samples/s")
    t, rate = bench_search(cfg, args.search_visits)
    print(f"search 19x19 {args.search_visits} visits: {t*1000:.1f} ms/move, {rate:.0f} playouts/s/core")


if __name__ == "__main__":
    main()
