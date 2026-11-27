#!/usr/bin/env bash
# Detached run monitor (2026-11-26). Resumes the 32 Rung 6c solar runs and the two paused golf floor runs,
# then watches them with no deadline: logs progress every 30 min, notes runs that finish or die, and guards RAM.
#   RAM guard: if available RAM + free swap drops below 1.5 GB, golf is stopped first (STOP file, saves);
#              if it stays low with no golf running, it only logs a warning (solar runs are never killed).
# Kill switch: touch ~/COMP2026/agentic/STOP_OVERNIGHT  -> golf STOP + ./pause_rung6c.sh (lossless), then exit.
# Log: agentic/monitor_runs.log
set -u
A=~/COMP2026/agentic
SOL=$A/04_Mechanics_and_Electrostatics/solar_system/final_arc
GOLF=$A/Gravity_Golf
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=$A/monitor_runs.log
KILL=$A/STOP_OVERNIGHT
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
headroom_mb() { awk '/MemAvailable/{a=$2} /SwapFree/{s=$2} END{print int((a+s)/1024)}' /proc/meminfo; }
avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
nsolar() { pgrep -fc "python -u run_rung6c.py"; }
solar_myr() { for l in "$SOL"/data/rung6c_*.log; do b=$(basename "$l" .log); [ -f "$SOL/data/$b.npz" ] && continue
    t=$(grep -oE "(at|t =) +[0-9.]+ Myr" "$l" | tail -1 | grep -oE "[0-9.]+"); echo "$b ${t:-?}"; done; }

rm -f "$KILL" "$GOLF/STOP"
log "monitor start"
( cd "$SOL" && ./resume_all_rung6c.sh ) >> "$LOG" 2>&1
sleep 120
for p in $(pgrep -f "python -u run_rung6c.py"); do renice -n 10 -p "$p" > /dev/null; done
log "solar: $(nsolar) runs running (expect 32), reniced to +10; RAM avail $(avail_mb) MB"

# golf: one run at a time, in the background of this script
golf_queue() {
    for spec in "floor_s1|--bonus 1 --resume" "floor_s2|--bonus 1 --resume"; do
        [ -e "$KILL" ] && return; [ -e "$GOLF/STOP" ] && { log "golf: STOP present, queue halted"; return; }
        name=${spec%%|*}; args=${spec#*|}
        log "golf: started $name ($args)"
        ( cd "$GOLF" && $PY -u step3.py --run "$name" $args >> "results/step3_$name.out" 2>&1 )
        log "golf: $name ended: $(tail -n 1 "$GOLF/results/step3_$name.out" | cut -c1-110)"
    done
    log "golf: queue done"
}
# golf_queue &   (floor runs finished; golf jobs are now started separately)

prev=$(nsolar); k=0
while [ ! -e "$KILL" ]; do
    sleep 60; k=$((k + 1))
    n=$(nsolar)
    if [ "$n" -lt "$prev" ]; then   # a run exited: finished (.npz) or died
        log "solar: run count $prev -> $n. Finished so far: $(ls "$SOL"/data/rung6c_*.npz 2>/dev/null | grep -vc checkpoint)"
        log "  last lines of recently changed logs:"; ls -t "$SOL"/data/rung6c_*.log | head -$((prev - n)) | while read -r l; do
            log "  $(basename "$l"): $(tail -n 1 "$l" | cut -c1-120)"; done
    fi
    prev=$n
    h=$(headroom_mb)
    if [ "$h" -lt 1500 ]; then
        if pgrep -f "step3.py --run" > /dev/null; then touch "$GOLF/STOP"; log "RAM guard: headroom $h MB, stopping golf"
        else log "RAM guard WARNING: headroom $h MB with no golf running"; fi
    fi
    if [ $((k % 30)) -eq 0 ]; then
        log "progress: $n solar runs; Myr range $(solar_myr | awk '{print $2}' | sort -g | sed -n '1p;$p' | paste -sd- ); RAM avail $(avail_mb) MB, headroom $h MB"
    fi
done
log "kill switch: pausing everything"
touch "$GOLF/STOP"
( cd "$SOL" && ./pause_rung6c.sh ) >> "$LOG" 2>&1
wait
log "all paused; monitor exit"
