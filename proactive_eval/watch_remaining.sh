#!/bin/bash
# Restart a GPU runner if it died before finishing.
set -u
ROOT=/home/coder/src/MMDuet2
EVAL="$ROOT/proactive_eval"
LOG="$EVAL/outputs/mmduet2/logs"
RUNNER="$EVAL/run_remaining.sh"

while true; do
  for gpu in 0 1 2 3; do
    log="$LOG/gpu${gpu}.log"
    if grep -q "GPU${gpu} ALL JOBS COMPLETE" "$log" 2>/dev/null; then
      continue
    fi
    if pgrep -f "run_remaining.sh ${gpu}$" >/dev/null 2>&1; then
      continue
    fi
    echo "[$(date -Is)] watchdog: restarting GPU${gpu}" >> "$LOG/watchdog.log"
    nohup "$RUNNER" "$gpu" >> "$log" 2>&1 &
  done
  sleep 120
done
