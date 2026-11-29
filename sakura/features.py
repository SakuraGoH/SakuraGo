"""Neural-net input encoding for SakuraGo.

Input planes (15):
  0  on-board mask
  1  current player's stones
  2  opponent's stones
  3  stones whose group has exactly 1 liberty
  4  ... exactly 2 liberties
  5  ... exactly 3 liberties
  6  ko-forbidden point
  7-14  last 8 moves, most recent last (pass moves leave the plane empty)

Global features (14): komi, width, move number, passes, ko rule one-hot,
multi-stone-suicide, komi parity, height, territory scoring, tax flags, button,
friendly-pass. Everything is from the current player's perspective.
"""
from __future__ import annotations

import numpy as np

from .go import GoBoard, bits_to_np

N_PLANES = 15
N_GLOBALS = 14


def encode(board: GoBoard, komi: float = 7.5, input_size: int = 19) -> tuple[np.ndarray, np.ndarray]:
    w, h = board.w, board.h
    planes = np.zeros((N_PLANES, input_size, input_size), dtype=np.uint8)
    own, opp = board.own_opp()
    full = board.geo.full

    planes[0, :h, :w] = bits_to_np(full, w, h)
    planes[1, :h, :w] = bits_to_np(own, w, h)
    planes[2, :h, :w] = bits_to_np(opp, w, h)

    lib_masks = [0, 0, 0, 0]
    for stones, other in ((own, opp), (opp, own)):
        rem = stones
        while rem:
            s = rem & -rem
            grp, libs = board.group_and_liberties(stones, other, s.bit_length() - 1)
            lc = libs.bit_count()
            if 1 <= lc <= 3:
                lib_masks[lc] |= grp
            rem &= ~grp
    for lc in (1, 2, 3):
        if lib_masks[lc]:
            planes[2 + lc, :h, :w] = bits_to_np(lib_masks[lc], w, h)

    if board.ko >= 0:
        planes[6, board.ko // w, board.ko % w] = 1

    for t, m in enumerate(board.last_moves[-8:]):
        if 0 <= m < board.area:
            planes[7 + t, m // w, m % w] = 1

    area = w * h
    glob = np.array(
        [
            komi / 15.0,
            w / 19.0,
            board.move_count / float(2 * area),
            min(board.passes, 2) / 2.0,
            1.0 if board.ko_rule == 1 else 0.0,
            1.0 if board.ko_rule == 2 else 0.0,
            1.0 if board.multi_stone_suicide else 0.0,
            float(int(round(komi * 2)) % 2),
            h / 19.0,
            1.0 if board.scoring_rule == 1 else 0.0,
            1.0 if board.tax_rule == 1 else 0.0,
            1.0 if board.tax_rule == 2 else 0.0,
            1.0 if board.has_button else 0.0,
            1.0 if board.friendly_pass_ok else 0.0,
        ],
        dtype=np.float32,
    )
    return planes, glob
