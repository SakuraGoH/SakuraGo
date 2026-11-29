"""Self-play data shards and the training dataset."""
from __future__ import annotations

import bisect
import json
import os
import time
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from .go import POLICY_PASS, POLICY_SIZE

SHARD_KEYS = (
    "feat", "glob", "p_idx", "p_val", "p_n", "o_idx", "o_val", "o_n",
    "value", "own", "score", "meta", "weight",
)
POLICY_SLOTS = 64


def load_manifest(path: str) -> dict:
    if not os.path.exists(path):
        return {"version": 1, "shards": []}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(path: str, manifest: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, path)


def sparse_policy(target: np.ndarray, slots: int = POLICY_SLOTS) -> tuple[np.ndarray, np.ndarray, int]:
    idx = np.nonzero(target > 0)[0]
    if len(idx) > slots:
        idx = idx[np.argsort(-target[idx])[:slots]]
    vals = target[idx].astype(np.float64)
    if vals.sum() <= 0:
        idx = np.array([POLICY_PASS], dtype=np.int32)
        vals = np.array([1.0])
    vals = vals / vals.sum()
    idx16 = np.zeros(slots, dtype=np.uint16)
    val16 = np.zeros(slots, dtype=np.uint16)
    idx16[: len(idx)] = idx.astype(np.uint16)
    val16[: len(idx)] = np.clip(np.round(vals * 65535.0), 1, 65535).astype(np.uint16)
    return idx16, val16, len(idx)


def pack_game(samples: list[dict], komi: float) -> dict | None:
    """Convert recorded positions into a writer-ready dict of arrays."""
    if not samples:
        return None
    n = len(samples)
    feat = np.stack([s["feat"] for s in samples]).astype(np.uint8)
    glob = np.stack([s["glob"] for s in samples]).astype(np.float16)
    p_idx = np.zeros((n, POLICY_SLOTS), dtype=np.uint16)
    p_val = np.zeros((n, POLICY_SLOTS), dtype=np.uint16)
    p_n = np.zeros(n, dtype=np.uint8)
    for i, s in enumerate(samples):
        p_idx[i], p_val[i], p_n[i] = sparse_policy(s["policy"])
    o_idx = np.zeros((n, POLICY_SLOTS), dtype=np.uint16)
    o_val = np.zeros((n, POLICY_SLOTS), dtype=np.uint16)
    o_n = np.zeros(n, dtype=np.uint8)
    for i, s in enumerate(samples):
        if i + 1 < n and samples[i + 1]["move_num"] == s["move_num"] + 1:
            o_idx[i], o_val[i], o_n[i] = sparse_policy(samples[i + 1]["policy"])
    value = np.array([s["value"] for s in samples], dtype=np.int8)
    own = np.stack([s["ownership"] for s in samples]).astype(np.int8)
    score = np.array([s["score"] for s in samples], dtype=np.float16)
    meta = np.zeros((n, 4), dtype=np.uint16)
    for i, s in enumerate(samples):
        meta[i] = (s["player"], min(s["move_num"], 65535), s["w"], s["h"])
    weight = np.array([float(s.get("weight", 1.0)) for s in samples], dtype=np.float16)
    return {
        "feat": feat, "glob": glob, "p_idx": p_idx, "p_val": p_val, "p_n": p_n,
        "o_idx": o_idx, "o_val": o_val, "o_n": o_n, "value": value, "own": own,
        "score": score, "meta": meta, "weight": weight,
    }


def concat_games(games: list[dict]) -> dict:
    return {k: np.concatenate([g[k] for g in games], axis=0) for k in SHARD_KEYS}


def write_shard(out_dir: str, arrays: dict, iteration: int) -> tuple[str, int]:
    os.makedirs(out_dir, exist_ok=True)
    for k in SHARD_KEYS:
        np.save(os.path.join(out_dir, k + ".npy"), arrays[k])
    return out_dir, int(arrays["feat"].shape[0])


class ShardWriter:
    """Accumulates games and writes fixed-size sample shards."""

    def __init__(self, data_dir: str, shard_samples: int, iteration: int):
        self.data_dir = data_dir
        self.shard_samples = shard_samples
        self.iteration = iteration
        self.manifest_path = os.path.join(data_dir, "manifest.json")
        self.manifest = load_manifest(self.manifest_path)
        self.buffer: list[dict] = []
        self.buffered = 0
        self.created: list[dict] = []

    def add(self, game: dict) -> None:
        if game is None:
            return
        self.buffer.append(game)
        self.buffered += int(game["feat"].shape[0])
        if self.buffered >= self.shard_samples:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        arrays = concat_games(self.buffer)
        idx = len(self.manifest["shards"])
        name = f"shard_i{self.iteration:05d}_{idx:05d}"
        path = os.path.join(self.data_dir, name)
        os.makedirs(path, exist_ok=True)
        for k in SHARD_KEYS:
            np.save(os.path.join(path, k + ".npy"), arrays[k])
        entry = {
            "name": name,
            "n": int(arrays["feat"].shape[0]),
            "iteration": self.iteration,
            "created": time.time(),
        }
        self.manifest["shards"].append(entry)
        save_manifest(self.manifest_path, self.manifest)
        self.created.append(entry)
        self.buffer = []
        self.buffered = 0


def writer_main(sample_q, data_dir: str, shard_samples: int, iteration: int, result_q=None):
    writer = ShardWriter(data_dir, shard_samples, iteration)
    try:
        while True:
            game = sample_q.get()
            if game is None:
                break
            writer.add(game)
        writer.flush()
    finally:
        if result_q is not None:
            result_q.put({"shards": writer.created, "samples": sum(s["n"] for s in writer.created)})


class ShardDataset(Dataset):
    """Random-access dataset over the most recent ``window_samples`` samples."""

    def __init__(self, manifest_path: str, window_samples: int):
        manifest = load_manifest(manifest_path)
        self.manifest_path = manifest_path
        shards = manifest["shards"]
        chosen = []
        total = 0
        for s in reversed(shards):
            chosen.append(s)
            total += s["n"]
            if total >= window_samples:
                break
        chosen.reverse()
        self.shards = chosen
        self.prefix = []
        acc = 0
        for s in chosen:
            self.prefix.append(acc)
            acc += s["n"]
        self.total = acc
        self.cache: dict[str, dict] = {}

    def __len__(self) -> int:
        return self.total

    def _load(self, name: str) -> dict:
        d = self.cache.get(name)
        if d is None:
            base = os.path.join(os.path.dirname(self.manifest_path), name)
            d = {}
            for k in SHARD_KEYS:
                p = os.path.join(base, k + ".npy")
                d[k] = np.load(p, mmap_mode="r") if os.path.exists(p) else None
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[name] = d
        return d

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        si = bisect.bisect_right(self.prefix, idx) - 1
        shard = self.shards[si]
        j = idx - self.prefix[si]
        d = self._load(shard["name"])

        feat = torch.from_numpy(d["feat"][j].copy())
        g = d["glob"][j].astype(np.float32)
        if g.shape[0] < 8:
            padded = np.zeros(8, dtype=np.float32)
            padded[: g.shape[0]] = g
            g = padded
        glob = torch.from_numpy(g)

        pol = np.zeros(POLICY_SIZE, dtype=np.float32)
        n = int(d["p_n"][j])
        if n:
            pol[d["p_idx"][j, :n].astype(np.int64)] = d["p_val"][j, :n].astype(np.float32) / 65535.0
            s = pol.sum()
            if s > 0:
                pol /= s
        opp = np.zeros(POLICY_SIZE, dtype=np.float32)
        on = int(d["o_n"][j])
        if on:
            opp[d["o_idx"][j, :on].astype(np.int64)] = d["o_val"][j, :on].astype(np.float32) / 65535.0
            s = opp.sum()
            if s > 0:
                opp /= s

        meta = d["meta"][j]
        if meta.shape[0] >= 4:
            bw, bh = int(meta[2]), int(meta[3])
        else:
            bw = bh = int(meta[2])
        wv = d.get("weight")
        weight = float(wv[j]) if wv is not None else 1.0
        return {
            "feat": feat,
            "glob": glob,
            "policy": torch.from_numpy(pol),
            "opp_policy": torch.from_numpy(opp),
            "opp_mask": torch.tensor(1.0 if on else 0.0),
            "value": torch.tensor(int(d["value"][j]), dtype=torch.long),
            "ownership": torch.from_numpy(d["own"][j].astype(np.float32).copy()),
            "score": torch.tensor(float(d["score"][j]), dtype=torch.float32),
            "weight": torch.tensor(weight, dtype=torch.float32),
            "bw": torch.tensor(bw, dtype=torch.long),
            "bh": torch.tensor(bh, dtype=torch.long),
        }
