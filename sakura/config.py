"""Config loading with recursive defaults."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "run": {
        "name": "sakura",
        "seed": 1,
        "data_dir": "data",
        "model_dir": "models",
        "log_dir": "logs",
        "device": "cuda",
    },
    "board": {"size": 19, "width": 19, "height": 19, "komi": 7.5, "max_moves": 722},
    "net": {
        "planes": 15,
        "globals": 14,
        "input_size": 19,
        "blocks": 6,
        "channels": 96,
        "pool_channels": 32,
        "head_channels": 32,
        "value_channels": 48,
        "groups": 8,
        "gp_blocks": [2, 4],
        "score_bins": 0,
    },
    "search": {
        "visit_center": 350,
        "visit_radius": 250,
        "visit_decay": 2.0,
        "noise_prob": 0.25,
        "c_puct": 1.1,
        "c_fpu": 0.2,
        "dirichlet_alpha": 0.03,
        "dirichlet_weight": 0.25,
        "forced_k": 2.0,
        "prune_targets": True,
        "top_k": 48,
        "root_top_k": 64,
        "temperature": 0.8,
        "temp_final": 0.2,
        "temp_halflife": 19.0,
        "opening_random_moves": 0,
        "tree_reuse": True,
        "fpu_root_noise": 0.0,
        "fast_cpp": True,
        "min_pass_move": 0,
        "min_pass_by_size": {},
        "use_transposition": False,
    },
    "selfplay": {
        "games": 200,
        "workers": 16,
        "max_batch": 128,
        "batch_timeout_ms": 2.0,
        "shard_samples": 4000,
        "max_moves": 722,
        "board_sizes": {"9x9": 1.0},
        "komi_mean": 7.0,
        "komi_std": 1.0,
        "komi_extreme_prob": 0.05,
        "komi_extreme_std": 10.0,
        "ko_rules": {"positional": 0.45, "situational": 0.45, "simple": 0.1},
        "scoring_rules": {"area": 0.85, "territory": 0.15},
        "tax_rules": {"none": 0.8, "seki": 0.1, "all": 0.1},
        "multi_stone_suicide_prob": 0.5,
        "button_prob": 0.5,
        "friendly_pass_prob": 0.5,
        "handicap_prob": 0.0,
        "handicap_max": 0,
    },
    "train": {
        "batch_size": 256,
        "grad_accum": 1,
        "lr": 0.001,
        "weight_decay": 0.00003,
        "warmup_steps": 500,
        "steps": 2000,
        "window_samples": 2000000,
        "num_workers": 8,
        "value_weight": 1.5,
        "policy_weight": 1.0,
        "opp_policy_weight": 0.15,
        "ownership_weight": 1.5,
        "score_weight": 0.02,
        "score_dist_weight": 0.02,
        "clip_grad": 5.0,
        "ema_decay": 0.999,
        "augment": False,
        "log_every": 50,
        "ckpt_every": 500,
        "max_lr": 0.001,
        "min_lr": 0.0001,
    },
    "gate": {
        "games": 200,
        "visits": 160,
        "win_threshold": 0.55,
        "workers": 32,
        "temperature": 0.5,
        "opening_moves": 4,
        "every": 1,
    },
    "orchestrator": {
        "iterations": 100,
        "max_hours": 24.0,
        "selfplay_games": 200,
        "train_steps": 2000,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    replace = {"board_sizes", "ko_rules", "min_pass_by_size"}
    for k, v in (override or {}).items():
        if k in replace:
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None = None, overrides: dict | None = None) -> dict:
    data = {}
    if path:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, data)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def ensure_dirs(cfg: dict) -> None:
    for key in ("data_dir", "model_dir", "log_dir"):
        os.makedirs(cfg["run"][key], exist_ok=True)
