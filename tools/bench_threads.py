"""Benchmark b20c256 self-play pipeline across worker/server/batch counts."""
from __future__ import annotations

import csv
import os
import shutil
import time

from sakura.config import load_config
from sakura.selfplay import run_selfplay

ROOT = "/root/autodl-tmp/bench_threads"
MODEL = "/root/SakuraGo/runs/sakura19/models/best.pt"
CONFIGS = [
    (32, 4, 16),
    (64, 4, 16),
    (128, 4, 16),
    (64, 2, 32),
    (128, 2, 64),
    (96, 1, 96),
    (128, 1, 128),
]


def main():
    os.makedirs(ROOT, exist_ok=True)
    csv_path = os.path.join(ROOT, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["workers", "servers", "batch", "games", "seconds", "games_per_s", "samples"])
        for workers, servers, batch in CONFIGS:
            tag = f"w{workers}_s{servers}_b{batch}"
            data = os.path.join(ROOT, tag)
            shutil.rmtree(data, ignore_errors=True)
            cfg = load_config("/root/SakuraGo/configs/sakura_19x19.yaml")
            cfg["run"]["data_dir"] = data
            cfg["run"]["device"] = "cuda"
            cfg["selfplay"].update(
                workers=workers, nn_servers=servers, max_batch=batch,
                games=workers, board_sizes={"9x9": 1.0}, handicap_prob=0.0,
                sgf_games_per_file=1000,
            )
            cfg["search"].update(
                visit_center=120, visit_radius=40, visit_decay=2.0, noise_prob=0.25,
                min_pass_by_size={"9x9": 40},
            )
            t0 = time.time()
            res = run_selfplay(cfg, MODEL, workers, 0, workers=workers, device="cuda")
            dt = time.time() - t0
            print(tag, res, "wall", round(dt, 1), flush=True)
            w.writerow([workers, servers, batch, res["games"], dt,
                        res["games"] / max(dt, 1e-9), res["samples"]])
            f.flush()
            shutil.rmtree(data, ignore_errors=True)


if __name__ == "__main__":
    main()
