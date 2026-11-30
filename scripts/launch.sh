#!/usr/bin/env bash
# Launch a detached SakuraGo training run on the AutoDL box.
# Usage: bash scripts/launch.sh <config> <logfile> [extra orchestrator args...]
set -e
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/root/autodl-tmp/TensorRT-10.16.1.11/lib:${LD_LIBRARY_PATH:-}
cd /root/SakuraGo
mkdir -p "$(dirname "$2")"
setsid /root/miniconda3/bin/python -u -m sakura.orchestrator --config "$1" "${@:3}" \
  > "$2" 2>&1 < /dev/null &
PID=$!
mkdir -p "$(dirname "$2")"
echo "$PID" > "$(dirname "$2")/orch.pid"
echo "$PID"
