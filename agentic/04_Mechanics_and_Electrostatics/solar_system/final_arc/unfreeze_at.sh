#!/bin/bash
# Daytime load relief: resume (SIGCONT) the step-7 runs frozen with SIGSTOP at a given time (default 20:00).
# Usage: unfreeze_at.sh [HH:MM]   (PIDs from data/lyapunov/frozen_until_20.txt)
cd "$(dirname "$0")"
T=$(date -d "today ${1:-20:00}" +%s); [ "$T" -le "$(date +%s)" ] && T=$(date -d "tomorrow ${1:-20:00}" +%s)
sleep $(( T - $(date +%s) ))
kill -CONT $(cat data/lyapunov/frozen_until_20.txt) 2>/dev/null
echo "$(date +%H:%M) unfroze: $(cat data/lyapunov/frozen_until_20.txt)" >> data/lyapunov/unfreeze.log
