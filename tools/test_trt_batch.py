import multiprocessing as mp
import threading
import time

import numpy as np

from sakura.config import load_config
from sakura.evaluator import RemoteEvaluator, SharedBatch, inference_server_main


def main():
    n = 96
    ctx = mp.get_context("spawn")
    b = SharedBatch(ctx, n, 15, 14, 19)
    cfg = load_config("configs/sakura_19x19.yaml")
    stop = ctx.Event()
    p = ctx.Process(target=inference_server_main, args=(
        b, ["runs/sakura19/models/best.pt"], 128, 0.001, "cuda", stop, cfg,
        ["/root/autodl-tmp/b6_sp_fp16.engine"],
    ), daemon=True)
    p.start()
    time.sleep(3)
    barrier = threading.Barrier(n + 1)
    counts = [0] * n

    def client(wid):
        ev = RemoteEvaluator(b, wid, 0)
        feat = np.random.randint(0, 2, (15, 19, 19), dtype=np.uint8)
        glob = np.random.rand(14).astype(np.float32)
        barrier.wait()
        for _ in range(20):
            ev.eval(feat, glob)
            counts[wid] += 1
        barrier.wait()

    ts = [threading.Thread(target=client, args=(i,)) for i in range(n)]
    t0 = time.time()
    for t in ts:
        t.start()
    barrier.wait()
    barrier.wait()
    dt = time.time() - t0
    print("evals", sum(counts), "time", round(dt, 3), "evals/s", round(sum(counts) / dt), flush=True)
    b.stop.value = 1
    stop.set()
    p.join(timeout=5)
    print("exit", p.exitcode, flush=True)


if __name__ == "__main__":
    main()
