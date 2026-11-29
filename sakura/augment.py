"""Dihedral augmentation for Go positions.

Square boards use all 8 symmetries; rectangular boards use the 4 symmetries
that preserve width/height. The 19x19 padding stays zero; pass stays at 361.
"""
from __future__ import annotations

from functools import lru_cache

import torch


def _source(x: int, y: int, w: int, h: int, k: int) -> tuple[int, int]:
    if k == 0:
        return x, y
    if k == 1:  # mirror x
        return w - 1 - x, y
    if k == 2:  # mirror y
        return x, h - 1 - y
    if k == 3:  # rotate 180
        return w - 1 - x, h - 1 - y
    if k == 4:  # rotate 90 clockwise (square only)
        return y, w - 1 - x
    if k == 5:  # rotate 270 (square only)
        return h - 1 - y, x
    if k == 6:  # transpose (square only)
        return y, x
    if k == 7:  # anti-transpose (square only)
        return h - 1 - y, w - 1 - x
    raise ValueError(k)


@lru_cache(maxsize=4096)
def _map_cpu(w: int, h: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fmap = torch.arange(361, dtype=torch.long)
    pmap = torch.arange(362, dtype=torch.long)
    omap = torch.arange(361, dtype=torch.long)
    for y in range(h):
        for x in range(w):
            dst = y * 19 + x
            sx, sy = _source(x, y, w, h, k)
            src = sy * 19 + sx
            fmap[dst] = src
            pmap[dst] = src
            omap[dst] = src
    return fmap, pmap, omap


def dihedral_maps(w: int, h: int, k: int, device=None):
    fmap, pmap, omap = _map_cpu(int(w), int(h), int(k))
    if device is not None:
        return fmap.to(device), pmap.to(device), omap.to(device)
    return fmap, pmap, omap


def augment_batch(feat: torch.Tensor, policy: torch.Tensor, ownership: torch.Tensor,
                  bw: torch.Tensor, bh: torch.Tensor,
                  opp_policy: torch.Tensor | None = None, generator=None):
    b = feat.shape[0]
    device = feat.device
    fout = torch.empty_like(feat)
    pout = torch.empty_like(policy)
    oout = torch.empty_like(ownership)
    opout = torch.empty_like(opp_policy) if opp_policy is not None else None
    groups = {}
    for i in range(b):
        groups.setdefault((int(bw[i]), int(bh[i])), []).append(i)
    for (w, h), idxs in groups.items():
        idx_t = torch.tensor(idxs, device=device)
        nmax = 8 if w == h else 4
        ts = torch.randint(0, nmax, (len(idxs),), device=device, generator=generator)
        for k in range(nmax):
            mask = ts == k
            if not bool(mask.any()):
                continue
            sel = idx_t[mask]
            fmap, pmap, omap = dihedral_maps(w, h, k, device)
            bm = len(sel)
            fout[sel] = feat[sel].reshape(bm, feat.shape[1], 361)[:, :, fmap].reshape(
                bm, feat.shape[1], 19, 19
            )
            pout[sel] = policy[sel][:, pmap]
            oout[sel] = ownership[sel][:, omap]
            if opp_policy is not None:
                opout[sel] = opp_policy[sel][:, pmap]
    return fout, pout, oout, opout
