"""C++ search speed with/without the transposition table."""
from __future__ import annotations

import time

import numpy as np

from sakura.config import load_config
from sakura.fast import FastSearcher, fast_available
from sakura.go import GoBoard


class Uniform:
    def eval(self, feat, glob):
        return np.zeros(362, dtype=np.float32), 0.0


def main():
    cfg = load_config("configs/sakura_19x19.yaml")
    cfg["search"].update(top_k=48, root_top_k=64)
    print("fast", fast_available())
    for tt in (False, True):
        cfg["search"]["use_transposition"] = tt
        times = []
        for _ in range(5):
            s = FastSearcher(GoBoard(19), Uniform(), cfg, seed=1)
            t0 = time.time()
            s.run(200, add_noise=True, forced=True)
            times.append(time.time() - t0)
        t = sum(times) / len(times)
        print(f"tt={int(tt)} {t*1000:.1f} ms/move {200/t:.0f} playouts/s")


if __name__ == "__main__":
    main()
