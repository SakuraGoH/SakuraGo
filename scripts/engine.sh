#!/usr/bin/env bash
# Launch the SakuraGo GTP engine (C++ search + INT8 model).
# Usage: bash scripts/engine.sh [--visits 800] [--device cuda]
set -e
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:$PATH
CONFIG="${SAKURA_CONFIG:-}"
CHECKPOINT="${SAKURA_CHECKPOINT:-}"
if [ -z "$CHECKPOINT" ]; then
  for f in runs/sakura19/models/best.pt runs/sakura9/models/best.pt models/best.pt; do
    if [ -f "$f" ]; then CHECKPOINT="$f"; break; fi
  done
fi
if [ -z "$CHECKPOINT" ]; then
  echo "no checkpoint found; set SAKURA_CHECKPOINT" >&2
  exit 1
fi
if [ -n "$CONFIG" ]; then
  exec python -m sakura.gtp --config "$CONFIG" --checkpoint "$CHECKPOINT" "$@"
else
  exec python -m sakura.gtp --checkpoint "$CHECKPOINT" "$@"
fi
