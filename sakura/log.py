"""Timestamped logging for long-running training/engine processes."""
from __future__ import annotations

from datetime import datetime


def log(*args, **kwargs):
    kwargs.setdefault("flush", True)
    stamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    print(stamp, *args, **kwargs)
