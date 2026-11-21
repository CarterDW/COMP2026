#!/usr/bin/env bash
# Stop every Rung 6c run without losing work: SIGTERM makes each finish its current 10 kyr chunk (a few minutes),
# save a checkpoint and exit. Continue later with the same launch_rung6c.sh command plus --resume.
set -euo pipefail
pgrep -f "run_rung6c.py" > /dev/null || { echo "no runs were running"; exit 0; }
pkill -TERM -f "python -u run_rung6c.py"
echo "stop requested; waiting for the runs to checkpoint..."
while pgrep -f "python -u run_rung6c.py" > /dev/null; do sleep 10; done
echo "all runs stopped and checkpointed"
