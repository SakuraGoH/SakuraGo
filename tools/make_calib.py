"""Build a TensorRT INT8 calibration set from self-play shards."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/sakura19/data")
    ap.add_argument("--out", default="/root/autodl-tmp/calib.npz")
    ap.add_argument("--samples", type=int, default=1024)
    args = ap.parse_args()
    with open(os.path.join(args.data, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    rng = np.random.default_rng(0)
    feats, globs = [], []
    per = max(1, args.samples // max(1, len(manifest["shards"])))
    for shard in manifest["shards"]:
        d = os.path.join(args.data, shard["name"])
        f = np.load(os.path.join(d, "feat.npy"), mmap_mode="r")
        g = np.load(os.path.join(d, "glob.npy"), mmap_mode="r")
        idx = rng.choice(len(f), size=min(per, len(f)), replace=False)
        feats.append(np.asarray(f[idx], dtype=np.float32))
        globs.append(np.asarray(g[idx], dtype=np.float32))
        if sum(len(x) for x in feats) >= args.samples:
            break
    feat = np.concatenate(feats)[: args.samples]
    glob = np.concatenate(globs)[: args.samples]
    np.savez_compressed(args.out, feat=feat, glob=glob)
    print("wrote", args.out, feat.shape, glob.shape)


if __name__ == "__main__":
    main()
