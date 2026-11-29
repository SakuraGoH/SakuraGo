"""Loader/wrapper for the optional C++ search core."""
from __future__ import annotations

from .log import log

import glob
import importlib.util
import os
import sys
import time

_MODULE = None
_ERROR = None


def _cached_module(src: str):
    roots = []
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        roots.append(os.environ["TORCH_EXTENSIONS_DIR"])
    roots.append(os.path.expanduser("~/.cache/torch_extensions"))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(os.path.join(local, "torch_extensions"))
    suffixes = ("*.pyd", "*.so") if sys.platform == "win32" else ("*.so",)
    best = None
    best_mtime = 0.0
    for root in roots:
        for suffix in suffixes:
            for path in glob.glob(os.path.join(root, "**", f"sakura_fast{suffix}"), recursive=True):
                try:
                    m = os.path.getmtime(path)
                except OSError:
                    continue
                if m >= os.path.getmtime(src) and m > best_mtime:
                    best, best_mtime = path, m
    if not best:
        return None
    try:
        import torch  # noqa: F401  (load shared libs first)
        spec = importlib.util.spec_from_file_location("sakura_fast", best)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def get_module():
    global _MODULE, _ERROR
    if _MODULE is not None:
        return _MODULE
    if _ERROR is not None:
        return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(root, "cpp", "sakura_fast.cpp")
    _MODULE = _cached_module(src)
    if _MODULE is not None:
        return _MODULE
    try:
        from torch.utils.cpp_extension import load

        if sys.platform == "win32":
            flags = ["/O2", "/std:c++17"]
        else:
            flags = ["-O3", "-std=c++17"]
        _MODULE = load(
            name="sakura_fast",
            sources=[src],
            extra_cflags=flags,
            extra_cuda_cflags=[],
            with_cuda=False,
            verbose=False,
        )
    except Exception as exc:  # pragma: no cover - depends on toolchain
        _ERROR = str(exc)
        log(f"[fast] C++ core unavailable, using Python fallback: {exc}", file=sys.stderr, flush=True)
    return _MODULE


def fast_available() -> bool:
    return get_module() is not None


def _to_board(board):
    mod = get_module()
    n = board.n
    return mod.Board.from_state(
        board.w,
        board.h,
        board.black.to_bytes(46, "little"),
        board.white.to_bytes(46, "little"),
        int(board.player),
        int(board.ko),
        int(board.passes),
        int(board.move_count),
        [int(m) for m in board.last_moves],
        int(board.max_moves),
        int(board.ko_rule),
        bool(board.multi_stone_suicide),
        int(board.scoring_rule),
        int(board.tax_rule),
        bool(board.has_button),
        bool(board.friendly_pass_ok),
        bool(board.button_used),
        int(board.button_owner),
        int(board.prisoners_black),
        int(board.prisoners_white),
    )


class FastSearcher:
    """Drop-in subset of sakura.mcts.Search backed by the C++ engine."""

    def __init__(self, board, evaluator, cfg: dict, seed: int = 0, shared=None,
                 wid: int = 0, model_id: int = 0):
        self.ev = evaluator
        self.cfg = cfg
        self.mod = get_module()
        self.shared = shared
        self.wid = wid
        self.model_id = model_id
        ev = evaluator
        args = []
        if shared is not None:
            args = list(shared.addresses()) + [int(wid)]
        self.fs = self.mod.Search(_to_board(board), lambda f, g: ev.eval(f, g), cfg,
                                  int(seed), *args)
        self.fs.set_model_id(int(model_id))

    def reset(self, board, seed: int = 0) -> None:
        self.fs.reset(_to_board(board))
        if seed:
            ev = self.ev
            args = []
            if self.shared is not None:
                args = list(self.shared.addresses()) + [int(self.wid)]
            self.fs = self.mod.Search(_to_board(board), lambda f, g: ev.eval(f, g),
                                      self.cfg, int(seed), *args)
            self.fs.set_model_id(int(self.model_id))

    def set_model_id(self, model_id: int) -> None:
        self.model_id = int(model_id)
        self.fs.set_model_id(int(model_id))

    def run(self, root_or_visits, visits: int | None = None, add_noise: bool = False,
            forced: bool = True) -> None:
        if visits is None:
            visits = int(root_or_visits)
        self.fs.run(int(visits), bool(add_noise), bool(forced))

    def evaluate_root(self, root=None) -> None:
        self.fs.evaluate_root()

    def policy_target(self, root=None):
        return self.fs.policy_target()

    def root_visits(self) -> int:
        return int(self.fs.root_visits())

    def root_value(self) -> float:
        return float(self.fs.root_value())

    def move_visits(self, move: int) -> int:
        return int(self.fs.move_visits(int(move)))

    def select_move(self, root_or_temp: float, temperature: float | None = None) -> int:
        if temperature is None:
            temperature = float(root_or_temp)
        return int(self.fs.select_move(float(temperature)))

    def sample_raw_policy(self, root_or_temp=1.0, temperature: float | None = None) -> int:
        if temperature is None:
            temperature = float(root_or_temp)
        return int(self.fs.sample_raw_policy(float(temperature)))

    def advance(self, move: int) -> bool:
        return bool(self.fs.advance(int(move)))
