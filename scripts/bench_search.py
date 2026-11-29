"""Search microbenchmark: branching width vs playout throughput.

Usage: python scripts/bench_search.py
"""
from __future__ import annotations

import time

import numpy as np

from sakura.config import load_config
from sakura.go import GoBoard
from sakura.mcts import Node, Search


class RandomEvaluator:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def eval(self, feat, glob):
        return self.rng.normal(0, 0.5, 362).astype(np.float32), float(self.rng.normal())


def run_topk(cfg, top_k, visits=200, moves=8):
    cfg["search"]["top_k"] = top_k
    cfg["search"]["root_top_k"] = min(362, max(top_k, 64))
    s = Search(RandomEvaluator(), cfg, np.random.default_rng(0))
    root = Node(GoBoard(19))
    times = []
    for _ in range(moves):
        t0 = time.time()
        s.run(root, visits, add_noise=True, forced=True)
        times.append(time.time() - t0)
        move = s.select_move(root, 0.0)
        child = Search.reuse_child(root, move)
        root = child if child is not None else Node(GoBoard(19))
    return float(np.mean(times)), float(np.std(times))


def main():
    cfg = load_config("configs/sakura_19x19.yaml")
    print(f"{'top_k':>6} {'ms/move':>9} {'pl/s':>8} {'speedup':>8}")
    base = None
    for k in (16, 32, 48, 96, 362):
        t, _ = run_topk(cfg, k)
        if base is None:
            base = t
        print(f"{k:6d} {t*1000:9.1f} {200/t:8.0f} {base/t:7.2f}x")


if __name__ == "__main__":
    main()
