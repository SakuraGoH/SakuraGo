import numpy as np

from sakura.trt_runner import TRTRunner

r = TRTRunner("/root/autodl-tmp/b6_sp_fp16.engine", 128)
p, v = r.run(np.random.randint(0, 2, (128, 15, 19, 19), dtype=np.uint8),
             np.random.rand(128, 14).astype(np.float32))
print(p.shape, v.shape, float(v.mean()))
