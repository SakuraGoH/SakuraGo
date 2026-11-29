#!/usr/bin/env bash
# Keep one SakuraGo orchestrator alive on the cloud box. Stop with:
#   touch runs/sakura19/STOP
set -u
cd /root/SakuraGo
LOG=runs/sakura19/watchdog.log
PIDFILE=runs/sakura19/orch.pid
while true; do
  if [ -f runs/sakura19/STOP ]; then
    echo "$(date '+%F %T') stop file present" >> "$LOG"
    exit 0
  fi
  pid=""
  [ -f "$PIDFILE" ] && pid=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    echo "$(date '+%F %T') orchestrator missing, restarting" >> "$LOG"
    bash scripts/launch.sh configs/sakura_19x19.yaml runs/sakura19/orch.log --iterations 4 >> "$LOG" 2>&1
  fi
  sleep 60
done
