import multiprocessing as mp
import time

import numpy as np

from sakura.config import load_config
from sakura.evaluator import SharedBatch, inference_server_main


def main():
    ctx = mp.get_context("spawn")
    b = SharedBatch(ctx, 1, 15, 14, 19)
    cfg = load_config("configs/sakura_19x19.yaml")
    stop = ctx.Event()
    p = ctx.Process(target=inference_server_main, args=(
        b, ["runs/sakura19/models/best.pt"], 96, 0.001, "cuda", stop, cfg,
        ["/root/autodl-tmp/b6_sp_fp16.engine"],
    ), daemon=True)
    p.start()
    time.sleep(3)
    print("server alive", p.is_alive(), flush=True)
    b.feat_np[0] = np.random.randint(0, 2, (15, 19, 19), dtype=np.uint8)
    b.glob_np[0] = np.random.rand(14).astype(np.float32)
    b.ready[0] = 1
    t0 = time.time()
    while time.time() - t0 < 10 and b.ready[0] == 1:
        time.sleep(0.01)
    print("ready", b.ready[0], "value", b.value_np[0], "logits", b.logits_np[0][:3], flush=True)
    b.stop.value = 1
    stop.set()
    p.join(timeout=5)
    print("server exit", p.exitcode, flush=True)


if __name__ == "__main__":
    main()
