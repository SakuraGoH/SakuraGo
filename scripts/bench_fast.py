"""Compare C++ and Python search throughput with a cheap evaluator."""
from __future__ import annotations

import time

import numpy as np

from sakura.config import load_config
from sakura.fast import FastSearcher, fast_available
from sakura.go import GoBoard
from sakura.mcts import Node, Search


class Uniform:
    def eval(self, feat, glob):
        return np.zeros(362, dtype=np.float32), 0.0


def main():
    cfg = load_config("configs/sakura_19x19.yaml")
    cfg["search"]["top_k"] = 48
    cfg["search"]["root_top_k"] = 64
    ev = Uniform()
    print("fast available:", fast_available())

    for name in ("python", "cpp"):
        times = []
        for _ in range(5):
            board = GoBoard(19)
            if name == "cpp":
                s = FastSearcher(board, ev, cfg, seed=1)
            else:
                s = Search(ev, cfg, np.random.default_rng(0))
                root = Node(board)
            t0 = time.time()
            if name == "cpp":
                s.run(200, True, True)
            else:
                s.run(root, 200, add_noise=True, forced=True)
            times.append(time.time() - t0)
        t = sum(times) / len(times)
        print(f"{name:7s} 200 visits: {t*1000:8.1f} ms/move  {200/t:8.0f} playouts/s")


if __name__ == "__main__":
    main()
