"""SakuraNet: b6c96 residual policy/value network with global pooling."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F



LOSS_CLASSES = 3  # 0 = loss, 1 = win, 2 = draw


def _norm_groups(channels: int, groups: int) -> int:
    groups = min(groups, channels)
    while channels % groups:
        groups -= 1
    return max(groups, 1)


class PoolBias(nn.Module):
    """KataGo-style global-pooling bias: pool G, produce per-channel biases for X."""

    def __init__(self, c_x: int, c_g: int, c_pool: int, groups: int = 8):
        super().__init__()
        c_pool = min(c_pool, c_g)
        self.c_pool = c_pool
        self.gn = nn.GroupNorm(_norm_groups(c_pool, groups), c_pool)
        self.fc = nn.Linear(2 * c_pool, c_x)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        g = F.relu(self.gn(g[:, : self.c_pool]))
        pooled = torch.cat([g.mean(dim=(2, 3)), g.amax(dim=(2, 3))], dim=1)
        return x + self.fc(pooled).unsqueeze(-1).unsqueeze(-1)


class ResBlock(nn.Module):
    def __init__(self, c: int, groups: int, use_pool: bool, c_pool: int):
        super().__init__()
        self.gn1 = nn.GroupNorm(_norm_groups(c, groups), c)
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=True)
        self.use_pool = use_pool
        self.pb = PoolBias(c, c, c_pool, groups) if use_pool else None
        self.gn2 = nn.GroupNorm(_norm_groups(c, groups), c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.gn1(x))
        y = self.conv1(y)
        if self.pb is not None:
            y = self.pb(y, y)
        y = F.relu(self.gn2(y))
        y = self.conv2(y)
        return x + y


class SakuraNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        nc = cfg["net"]
        planes = nc["planes"]
        nglob = nc["globals"]
        c = nc["channels"]
        groups = nc["groups"]
        cpool = nc["pool_channels"]
        chead = nc["head_channels"]
        cval = nc["value_channels"]
        gp_blocks = set(nc.get("gp_blocks", [2, 4]))

        self.cfg = cfg
        self.conv_input = nn.Conv2d(planes, c, 5, padding=2, bias=True)
        self.scalar_fc = nn.Linear(nglob, c)
        self.blocks = nn.ModuleList(
            [ResBlock(c, groups, i in gp_blocks, cpool) for i in range(nc["blocks"])]
        )
        self.final_gn = nn.GroupNorm(_norm_groups(c, groups), c)

        self.p_conv = nn.Conv2d(c, chead, 1, bias=True)
        self.g_conv = nn.Conv2d(c, chead, 1, bias=True)
        self.pool_bias = PoolBias(chead, chead, cpool, groups)
        self.head_gn = nn.GroupNorm(_norm_groups(chead, groups), chead)
        self.policy_conv = nn.Conv2d(chead, 2, 1, bias=True)
        self.pass_fc = nn.Linear(2 * chead, 2)

        self.v_conv = nn.Conv2d(c, cval, 1, bias=True)
        self.v_fc = nn.Linear(2 * cval, cval)
        self.v_out = nn.Linear(cval, LOSS_CLASSES)
        self.v_score = nn.Linear(cval, 1)
        self.own_conv = nn.Conv2d(cval, 1, 1, bias=True)
        self.score_bins = int(nc.get("score_bins", 0))
        if self.score_bins > 0:
            self.score_dist_fc = nn.Linear(2 * cval, cval)
            self.score_dist_out = nn.Linear(cval, self.score_bins)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for head in (self.policy_conv, self.pass_fc, self.v_out, self.v_score):
            nn.init.normal_(head.weight, std=0.01)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        if self.score_bins > 0:
            nn.init.normal_(self.score_dist_out.weight, std=0.01)
            nn.init.zeros_(self.score_dist_out.bias)
        nn.init.normal_(self.own_conv.weight, std=0.01)


    def forward(self, x: torch.Tensor, g: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.conv_input(x) + self.scalar_fc(g).unsqueeze(-1).unsqueeze(-1)
        for block in self.blocks:
            x = block(x)
        x = F.relu(self.final_gn(x))

        p = self.p_conv(x)
        gg = self.g_conv(x)
        p = self.pool_bias(p, gg)
        p = F.relu(self.head_gn(p))
        logits = self.policy_conv(p).flatten(2)  # [B,2,361]
        pooled = torch.cat([gg.mean(dim=(2, 3)), gg.amax(dim=(2, 3))], dim=1)
        pass_logits = self.pass_fc(pooled).unsqueeze(-1)  # [B,2,1]
        pol = torch.cat([logits, pass_logits], dim=2)  # [B,2,362]

        v = self.v_conv(x)
        vp = torch.cat([v.mean(dim=(2, 3)), v.amax(dim=(2, 3))], dim=1)
        h = F.relu(self.v_fc(vp))
        outcome = self.v_out(h)
        score = self.v_score(h).squeeze(-1) * 20.0
        own = torch.tanh(self.own_conv(v).flatten(1))
        out = {
            "policy": pol[:, 0],
            "opp_policy": pol[:, 1],
            "value": outcome,
            "score": score,
            "ownership": own,
        }
        if self.score_bins > 0:
            sd = self.score_dist_out(F.relu(self.score_dist_fc(vp)))
            out["score_logits"] = sd
        return out


def value_scalar(out: dict[str, torch.Tensor]) -> torch.Tensor:
    p = F.softmax(out["value"], dim=1)
    return p[:, 1] - p[:, 0]


def sakura_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], cfg: dict) -> tuple[torch.Tensor, dict[str, float]]:
    tw = cfg["train"]
    w = batch.get("weight")
    if w is None:
        w = torch.ones(out["policy"].shape[0], device=out["policy"].device)
    w = w.float().clamp_min(0.0)
    w = w / w.mean().clamp_min(1e-8)

    def wmean(x: torch.Tensor) -> torch.Tensor:
        return (x * w).sum() / w.sum().clamp_min(1e-8)

    logp = F.log_softmax(out["policy"], dim=1)
    policy_loss = wmean(-(batch["policy"] * logp).sum(dim=1))

    logpo = F.log_softmax(out["opp_policy"], dim=1)
    opp = -(batch["opp_policy"] * logpo).sum(dim=1)
    mask = batch["opp_mask"].float()
    opp_loss = (opp * mask * w).sum() / (mask * w).sum().clamp_min(1e-8)

    value_loss = wmean(F.cross_entropy(out["value"], batch["value"], reduction="none"))
    own_loss = wmean(F.mse_loss(out["ownership"], batch["ownership"], reduction="none").mean(dim=1))
    score_loss = wmean(F.smooth_l1_loss(out["score"] / 20.0, batch["score"] / 20.0, reduction="none"))
    score_dist_loss = torch.zeros((), device=own_loss.device)
    if "score_logits" in out:
        bins = out["score_logits"].shape[1]
        step = 400.0 / max(1, bins - 1)
        idx = torch.round((batch["score"] + 200.0) / step).long().clamp(0, bins - 1)
        ce = F.cross_entropy(out["score_logits"], idx, reduction="none")
        p = F.softmax(out["score_logits"], dim=1)
        cdf = torch.cumsum(p, dim=1)
        target = (torch.arange(bins, device=cdf.device)[None, :] >= idx[:, None]).float()
        cdf_loss = ((cdf - target) ** 2).mean(dim=1)
        score_dist_loss = wmean(ce + cdf_loss)

    total = (
        tw["policy_weight"] * policy_loss
        + tw["opp_policy_weight"] * opp_loss
        + tw["value_weight"] * value_loss
        + tw["ownership_weight"] * own_loss
        + tw["score_weight"] * score_loss
        + tw.get("score_dist_weight", 0.0) * score_dist_loss
    )
    return total, {
        "policy": float(policy_loss.detach()),
        "opp": float(opp_loss.detach()),
        "value": float(value_loss.detach()),
        "own": float(own_loss.detach()),
        "score": float(score_loss.detach()),
        "score_dist": float(score_dist_loss.detach()),
    }


def build_net(cfg: dict) -> SakuraNet:
    return SakuraNet(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_state_compatible(model: nn.Module, state: dict) -> None:
    """Load a checkpoint, padding/cropping shape-changed tensors.

    This lets a 15-plane/4-global checkpoint continue in a model with extra
    global rule features (the new inputs start with zero weights).
    """
    current = model.state_dict()
    for k, v in state.items():
        if k not in current:
            continue
        target = current[k]
        if tuple(v.shape) == tuple(target.shape):
            current[k] = v.to(target.dtype)
        else:
            new = target.clone()
            slices = tuple(slice(0, min(a, b)) for a, b in zip(new.shape, v.shape))
            new[slices] = v[slices].to(new.dtype)
            current[k] = new
    model.load_state_dict(current)
