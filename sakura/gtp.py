"""Minimal GTP front-end for SakuraGo."""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from .config import load_config
from .evaluator import ModelEvaluator, load_model
from .fast import FastSearcher, fast_available
from .go import BLACK, WHITE, Game, POLICY_PASS, policy_to_move
from .mcts import Node, Search

COLS = "ABCDEFGHJKLMNOPQRST"


def move_to_gtp(move: int, w: int, h: int) -> str:
    if move >= w * h:
        return "pass"
    x, y = move % w, move // w
    return f"{COLS[x]}{h - y}"


def gtp_to_move(s: str, w: int, h: int) -> int:
    s = s.strip()
    if s.lower() in ("pass", "resign"):
        return w * h
    col = COLS.index(s[0].upper())
    row = int(s[1:])
    return (h - row) * w + col


class GTP:
    def __init__(self, cfg: dict, checkpoint: str, visits: int):
        self.cfg = cfg
        self.visits = visits
        self.w = int(cfg["board"].get("width", cfg["board"]["size"]))
        self.h = int(cfg["board"].get("height", cfg["board"]["size"]))
        self.komi = float(cfg["board"]["komi"])
        device = cfg["run"]["device"]
        model, _ = load_model(checkpoint, device=device, cfg=cfg)
        self.ev = ModelEvaluator(model, device)
        self.rng = np.random.default_rng()
        self.searcher = Search(self.ev, cfg, self.rng)
        self.fast = None
        self.reset()

    def reset(self) -> None:
        self.game = Game(self.w, self.h, komi=self.komi,
                         max_moves=2 * self.w * self.h)
        self.root: Node | None = None
        self.fast = None
        self.cfg["board"]["komi"] = self.komi
        self.cfg["board"]["size"] = self.w
        self.cfg["board"]["width"] = self.w
        self.cfg["board"]["height"] = self.h

    def cmd(self, line: str) -> str:
        parts = line.strip().split()
        if not parts:
            return ""
        c = parts[0].lower()
        try:
            if c == "protocol_version":
                return "2"
            if c == "name":
                return "SakuraGo"
            if c == "version":
                return "0.1"
            if c == "list_commands":
                return ("protocol_version\nname\nversion\nlist_commands\nknown_command\n"
                        "boardsize\nclear_board\nkomi\nplay\ngenmove\nundo\nshowboard\n"
                        "final_score\nquit")
            if c == "known_command":
                known = {"protocol_version", "name", "version", "list_commands",
                         "known_command", "boardsize", "clear_board", "komi",
                         "play", "genmove", "undo", "showboard", "final_score", "quit"}
                return "true" if (len(parts) > 1 and parts[1].lower() in known) else "false"
            if c == "boardsize":
                if len(parts) >= 3:
                    w, h = int(parts[1]), int(parts[2])
                else:
                    w = h = int(parts[1])
                if not (2 <= w <= 19 and 2 <= h <= 19):
                    return "? unacceptable size"
                self.w, self.h = w, h
                self.reset()
                return ""
            if c == "clear_board":
                self.reset()
                return ""
            if c == "komi":
                self.komi = float(parts[1])
                self.reset()
                return ""
            if c == "play":
                color = parts[1].upper()
                self.game.board.player = BLACK if color == "B" else WHITE
                mv = gtp_to_move(parts[2], self.w, self.h)
                if not self.game.play(mv):
                    return "? illegal move"
                self._advance_root(mv)
                return ""
            if c == "genmove":
                color = parts[1].upper()
                self.game.board.player = BLACK if color == "B" else WHITE
                if self.game.board.terminal:
                    return "pass"
                if fast_available():
                    if self.fast is None:
                        self.fast = FastSearcher(self.game.board, self.ev, self.cfg,
                                                 seed=int(self.rng.integers(0, 1 << 62)))
                    self.fast.run(self.visits, add_noise=False, forced=False)
                    mv = self.fast.select_move(0.0)
                else:
                    if self.root is None or self.root.board is not self.game.board:
                        self.root = Node(self.game.board)
                    self.searcher.run(self.root, self.visits, add_noise=False, forced=False)
                    mv = self.searcher.select_move(self.root, 0.0)
                if not self.game.play(mv):
                    mv = self.game.legal_moves()[0]
                    self.game.play(mv)
                    self.root = None
                    self.fast = None
                else:
                    self._advance_root(mv)
                return move_to_gtp(mv, self.w, self.h)
            if c == "undo":
                if not self.game.moves:
                    return "? cannot undo"
                moves = self.game.moves[:-1]
                self.reset()
                for m in moves:
                    self.game.play(m)
                self.root = None
                return ""
            if c == "showboard":
                return "\n" + self.game.board.ascii()
            if c == "final_score":
                diff, _ = self.game.score()
                if diff > 0:
                    return f"B+{diff:.1f}"
                if diff < 0:
                    return f"W+{-diff:.1f}"
                return "0"
            if c in ("quit", "exit"):
                raise SystemExit
            if c in ("time_settings", "time_left", "set_free_handicap", "place_free_handicap"):
                return ""
            return f"? unknown command {c}"
        except (IndexError, ValueError) as e:
            return f"? bad arguments: {e}"

    def _advance_root(self, move: int) -> None:
        if self.fast is not None:
            if not self.fast.advance(move):
                self.fast = FastSearcher(self.game.board, self.ev, self.cfg,
                                         seed=int(self.rng.integers(0, 1 << 62)))
            return
        child = Search.reuse_child(self.root, move) if self.root is not None else None
        if child is not None:
            child.board = self.game.board
            self.root = child
        else:
            self.root = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--visits", type=int, default=400)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if not args.checkpoint:
        import os
        for cand in ("runs/sakura19/models/best.pt", "runs/sakura9/models/best.pt",
                     "models/best.pt"):
            if os.path.exists(cand):
                args.checkpoint = cand
                break
    if not args.checkpoint:
        ap.error("no checkpoint found; pass --checkpoint")
    if args.config:
        cfg = load_config(args.config)
    else:
        import os
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        bc = ckpt.get("config", {}).get("board", {})
        size = int(bc.get("width", bc.get("size", 19)))
        cfg_path = os.path.join("configs", f"sakura_{size}x{size}.yaml")
        cfg = load_config(cfg_path if os.path.exists(cfg_path) else "configs/sakura_19x19.yaml")
    if args.device:
        cfg["run"]["device"] = args.device
    gtp = GTP(cfg, args.checkpoint, args.visits)
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        resp = gtp.cmd(line)
        if resp == "":
            print("=", flush=True)
        elif "\n" in resp:
            print("=", resp, flush=True)
        else:
            print("=", resp, flush=True)


if __name__ == "__main__":
    main()
