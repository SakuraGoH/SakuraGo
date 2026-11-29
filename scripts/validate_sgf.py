"""Validate SGF files/collections against the rules engine."""
from __future__ import annotations

import glob
import sys

from sakura.sgf_io import split_collection, validate_sgf

pattern = sys.argv[1] if len(sys.argv) > 1 else "runs/sakura19/data/sgfs/it00000/*.sgf"
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 50
files = sorted(glob.glob(pattern))[:limit]
ok = total = 0
for path in files:
    with open(path, "r", encoding="utf-8") as f:
        games = split_collection(f.read())
    for i, tree in enumerate(games):
        total += 1
        good, msg = validate_sgf(tree)
        if good:
            ok += 1
        else:
            print("FAIL", path, i, msg)
print(f"{ok}/{total} games validated in {len(files)} files")
