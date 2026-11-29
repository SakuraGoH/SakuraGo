"""Iteration orchestrator: self-play -> data -> train -> gate -> promote."""
from __future__ import annotations

from .log import log

import argparse
import json
import os
import shutil
import time

import torch

from .config import ensure_dirs, load_config
from .data import load_manifest, save_manifest
from .gate import run_gate
from .net import build_net
from .selfplay import run_selfplay
from .train import train


def _state_path(cfg: dict) -> str:
    return os.path.join(os.path.abspath(cfg["run"]["model_dir"]), "state.json")


def _best_path(cfg: dict) -> str:
    return os.path.join(os.path.abspath(cfg["run"]["model_dir"]), "best.pt")


def load_state(cfg: dict) -> dict:
    path = _state_path(cfg)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"iteration": 0, "best_step": 0, "history": []}


def save_state(cfg: dict, state: dict) -> None:
    path = _state_path(cfg)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def ensure_best(cfg: dict) -> str:
    path = _best_path(cfg)
    if not os.path.exists(path):
        torch.manual_seed(int(cfg["run"]["seed"]))
        model = build_net(cfg)
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "config": cfg, "step": 0}, tmp)
        os.replace(tmp, path)
    return path


def promote(cfg: dict, candidate: str) -> None:
    ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
    tmp = _best_path(cfg) + ".tmp"
    torch.save({"model": ckpt["model"], "config": ckpt["config"], "step": ckpt.get("step", 0)}, tmp)
    os.replace(tmp, _best_path(cfg))


def prune_data(cfg: dict, keep_factor: float = 1.2) -> int:
    data_dir = os.path.abspath(cfg["run"]["data_dir"])
    manifest_path = os.path.join(data_dir, "manifest.json")
    manifest = load_manifest(manifest_path)
    shards = manifest["shards"]
    target = int(cfg["train"]["window_samples"] * keep_factor)
    total = 0
    keep = []
    for s in reversed(shards):
        if total >= target and keep:
            break
        keep.append(s)
        total += s["n"]
    keep.reverse()
    removed = [s for s in shards if s not in keep]
    for s in removed:
        path = os.path.join(data_dir, s["name"])
        shutil.rmtree(path, ignore_errors=True)
    manifest["shards"] = keep
    save_manifest(manifest_path, manifest)
    return len(removed)


def _append_jsonl(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    if args.device:
        cfg["run"]["device"] = args.device
    if args.hours is not None:
        cfg["orchestrator"]["max_hours"] = args.hours
    max_iters = args.iterations if args.iterations is not None else int(cfg["orchestrator"]["iterations"])

    if args.fresh:
        for name in ("state.json", "train_latest.pt", "candidate.pt"):
            p = os.path.join(os.path.abspath(cfg["run"]["model_dir"]), name)
            if os.path.exists(p):
                os.remove(p)
    best = ensure_best(cfg)
    state = load_state(cfg)
    t_start = time.time()
    max_seconds = float(cfg["orchestrator"]["max_hours"]) * 3600.0
    log(
        f"[orch] start iteration={state['iteration']} best_step={state['best_step']} "
        f"device={cfg['run']['device']} max_iters={max_iters}",
        flush=True,
    )

    it = int(state["iteration"])
    while it < max_iters:
        if time.time() - t_start > max_seconds:
            log("[orch] time budget reached", flush=True)
            break
        log(f"\n===== iteration {it} =====", flush=True)
        sp = run_selfplay(cfg, best, int(cfg["selfplay"]["games"]), it)
        log(f"[orch] selfplay {sp}", flush=True)

        tr = None
        try:
            tr = train(cfg, os.path.join(os.path.abspath(cfg["run"]["data_dir"]), "manifest.json"), best,
                       int(cfg["train"]["steps"]), it, device=cfg["run"]["device"])
        except RuntimeError as e:
            log(f"[orch] training skipped: {e}", flush=True)

        gate_res = None
        every = max(1, int(cfg["gate"]["every"]))
        if it % every == 0 and tr is not None:
            candidate = os.path.join(os.path.abspath(cfg["run"]["model_dir"]), "candidate.pt")
            gate_res = run_gate(cfg, candidate, best, int(cfg["gate"]["games"]), it)
            if gate_res["promoted"]:
                promote(cfg, candidate)
                state["best_step"] = int(torch.load(candidate, map_location="cpu", weights_only=False).get("step", 0))
                log(f"[orch] promoted new best at step {state['best_step']}", flush=True)

        removed = prune_data(cfg)
        it += 1
        state["iteration"] = it
        state["history"].append(
            {
                "iteration": it - 1,
                "selfplay": sp,
                "train": tr,
                "gate": gate_res,
                "pruned_shards": removed,
                "time": time.time() - t_start,
            }
        )
        save_state(cfg, state)
        _append_jsonl(os.path.join(os.path.abspath(cfg["run"]["log_dir"]), "iterations.jsonl"), state["history"][-1])

    log(f"[orch] done after {it} iterations in {(time.time()-t_start)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
