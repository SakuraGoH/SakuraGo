"""Training loop with FP16 mixed precision."""
from __future__ import annotations

from .log import log

import csv
import os
import time

import torch
from torch.utils.data import DataLoader, RandomSampler

from .augment import augment_batch
from .data import ShardDataset
from .net import build_net, load_state_compatible, sakura_loss


class EMA:
    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadows = {
            name: p.detach().clone().float()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if name in self.shadows:
                self.shadows[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadows.items()}

    def load_state_dict(self, state: dict) -> None:
        for k, v in state.items():
            if k in self.shadows and self.shadows[k].shape == v.shape:
                self.shadows[k].copy_(v)


def _atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _half_state(state: dict) -> dict:
    return {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in state.items()}


def save_checkpoint(path: str, cfg: dict, model, step: int, ema: EMA | None = None, optimizer=None) -> None:
    ckpt = {"model": model.state_dict(), "config": cfg, "step": step}
    if ema is not None:
        ckpt["ema"] = ema.state_dict()
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    _atomic_save(ckpt, path)


def train(
    cfg: dict,
    manifest_path: str,
    init_path: str | None,
    steps: int,
    iteration: int,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    device = device or cfg["run"]["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    torch.manual_seed(int(cfg["run"]["seed"]) + iteration)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model_dir = os.path.abspath(cfg["run"]["model_dir"])
    log_dir = os.path.abspath(cfg["run"]["log_dir"])
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    latest_path = os.path.join(model_dir, "train_latest.pt")
    candidate_path = os.path.join(model_dir, "candidate.pt")

    model = build_net(cfg).to(device)
    tw = cfg["train"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(tw["lr"]), weight_decay=float(tw["weight_decay"]), betas=(0.9, 0.999)
    )
    ema = EMA(model, float(tw["ema_decay"]))
    start_step = 0

    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        load_state_compatible(model, ckpt["model"])
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except ValueError:
                log("[train] optimizer state shape changed; starting fresh optimizer", flush=True)
        ema = EMA(model, float(tw["ema_decay"]))
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_step = int(ckpt.get("step", 0))
    elif init_path and os.path.exists(init_path):
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        load_state_compatible(model, ckpt.get("model", ckpt))
        ema = EMA(model, float(tw["ema_decay"]))

    dataset = ShardDataset(manifest_path, int(tw["window_samples"]))
    if len(dataset) == 0:
        raise RuntimeError("no training samples available")
    batch_size = int(tw["batch_size"])
    num_samples = steps * batch_size
    sampler = RandomSampler(dataset, replacement=True, num_samples=num_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=int(tw["num_workers"]),
        pin_memory=device.startswith("cuda"),
        drop_last=True,
        persistent_workers=int(tw["num_workers"]) > 0,
        prefetch_factor=4 if int(tw["num_workers"]) > 0 else None,
    )

    csv_path = os.path.join(log_dir, "train.csv")
    write_header = not os.path.exists(csv_path)
    csv_f = open(csv_path, "a", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    if write_header:
        csv_w.writerow(["iteration", "step", "loss", "policy", "opp", "value", "own", "score", "lr", "samples_per_s"])

    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    max_lr = float(tw["lr"])
    warmup = int(tw["warmup_steps"])
    clip = float(tw["clip_grad"])
    log_every = int(tw["log_every"])
    ckpt_every = int(tw["ckpt_every"])

    model.train()
    t0 = time.time()
    last_log = t0
    running = {"loss": 0.0, "policy": 0.0, "opp": 0.0, "value": 0.0, "own": 0.0, "score": 0.0}
    done = 0
    final_step = start_step
    for i, batch in enumerate(loader):
        step = start_step + i
        final_step = step + 1
        lr = max_lr * min(1.0, (step + 1) / max(1, warmup))
        for group in optimizer.param_groups:
            group["lr"] = lr

        feat = batch["feat"].to(device, non_blocking=True).float()
        glob = batch["glob"].to(device, non_blocking=True)
        batch_gpu = {
            "policy": batch["policy"].to(device, non_blocking=True),
            "opp_policy": batch["opp_policy"].to(device, non_blocking=True),
            "opp_mask": batch["opp_mask"].to(device, non_blocking=True),
            "value": batch["value"].to(device, non_blocking=True),
            "ownership": batch["ownership"].to(device, non_blocking=True),
            "score": batch["score"].to(device, non_blocking=True),
            "weight": batch["weight"].to(device, non_blocking=True),
        }
        if bool(tw.get("augment", False)):
            feat, pol, own, opp = augment_batch(
                feat, batch_gpu["policy"], batch_gpu["ownership"],
                batch["bw"].to(device, non_blocking=True),
                batch["bh"].to(device, non_blocking=True),
                batch_gpu["opp_policy"],
            )
            batch_gpu["policy"] = pol
            batch_gpu["ownership"] = own
            batch_gpu["opp_policy"] = opp
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.float16, enabled=device.startswith("cuda")):
            out = model(feat, glob)
            loss, parts = sakura_loss(out, batch_gpu, cfg)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        done += 1

        for k in running:
            running[k] += parts[k] if k != "loss" else float(loss.detach())
        if verbose and (step + 1) % log_every == 0:
            now = time.time()
            sps = done * batch_size / max(now - last_log, 1e-6)
            avg = {k: v / log_every for k, v in running.items()}
            log(
                f"[train it{iteration}] step {step+1} loss {avg['loss']:.4f} "
                f"pol {avg['policy']:.4f} val {avg['value']:.4f} own {avg['own']:.4f} "
                f"fp16 lr {lr:.2e} {sps:.0f} smp/s",
                flush=True,
            )
            csv_w.writerow(
                [iteration, step + 1, avg["loss"], avg["policy"], avg["opp"], avg["value"],
                 avg["own"], avg["score"], lr, sps]
            )
            csv_f.flush()
            running = {k: 0.0 for k in running}
            last_log = now
            done = 0

        if (step + 1) % ckpt_every == 0:
            save_checkpoint(latest_path, cfg, model, step + 1, ema, optimizer)
            np_candidate = {
                "model": _half_state(ema.state_dict()),
                "config": cfg,
                "step": step + 1,
                "ema": True,
            }
            _atomic_save(np_candidate, candidate_path)

    save_checkpoint(latest_path, cfg, model, final_step, ema, optimizer)
    _atomic_save({"model": _half_state(ema.state_dict()), "config": cfg, "step": final_step, "ema": True}, candidate_path)
    csv_f.close()
    elapsed = time.time() - t0
    return {
        "steps": steps,
        "start_step": start_step,
        "end_step": final_step,
        "seconds": elapsed,
        "samples": steps * batch_size,
        "samples_per_s": steps * batch_size / max(elapsed, 1e-6),
    }
