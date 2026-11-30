"""Build/load the C++ TensorRT shared-memory server."""
from __future__ import annotations

import glob
import importlib.util
import os
import sys

import numpy as np

_MODULE = None
_ERROR = None
TRT = os.environ.get("SAKURA_TRT_DIR", "/root/autodl-tmp/TensorRT-10.16.1.11")


def _cached(src: str):
    roots = [
        os.environ.get("TORCH_EXTENSIONS_DIR", ""),
        os.path.expanduser("~/.cache/torch_extensions"),
    ]
    for root in roots:
        if not root:
            continue
        for suffix in ("*.so", "*.pyd"):
            for path in glob.glob(os.path.join(root, "**", f"sakura_trt{suffix}"), recursive=True):
                try:
                    if os.path.getmtime(path) >= os.path.getmtime(src):
                        return path
                except OSError:
                    pass
    return None


def get_module():
    global _MODULE, _ERROR
    if _MODULE is not None:
        return _MODULE
    if _ERROR is not None:
        return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(root, "cpp", "sakura_trt.cpp")
    path = _cached(src)
    if path:
        try:
            spec = importlib.util.spec_from_file_location("sakura_trt", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _MODULE = mod
            return mod
        except Exception:
            pass
    try:
        from torch.utils.cpp_extension import load

        _MODULE = load(
            name="sakura_trt",
            sources=[src],
            extra_include_paths=[os.path.join(TRT, "include"), "/usr/local/cuda/include"],
            extra_cflags=["-O3", "-std=c++17"],
            extra_ldflags=[
                f"-L{os.path.join(TRT, 'lib')}", "-lnvinfer",
                f"-L/usr/local/cuda/lib64", "-lcudart",
                f"-Wl,-rpath,{os.path.join(TRT, 'lib')}",
            ],
            with_cuda=False,
            verbose=False,
        )
    except Exception as exc:  # pragma: no cover
        _ERROR = str(exc)
        print(f"[trt] C++ server unavailable: {exc}", file=sys.stderr, flush=True)
    return _MODULE


def run_server(engine_path: str, batch, max_batch: int, timeout: float) -> None:
    mod = get_module()
    if mod is None:
        raise RuntimeError(_ERROR or "sakura_trt unavailable")
    feat, glob, logits, value, ready, model = batch.addresses()
    mod.run_server(engine_path, feat, glob, logits, value, ready,
                   int(np.frombuffer(batch.stop, dtype=np.intc).ctypes.data),
                   int(np.frombuffer(batch.engine_ready, dtype=np.intc).ctypes.data),
                   int(batch.workers), int(max_batch), float(timeout))
