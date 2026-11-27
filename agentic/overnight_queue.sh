#!/usr/bin/env bash
# Unattended overnight queue (written 2026-11-25 ~03:00). Runs detached; needs no Claude session.
#   CPU: resume the 32 paused Rung 6c solar runs (critical path for the 12/8 talk), niced so the GPU jobs keep a core.
#   GPU: gravity golf step 3, two runs at a time: resume floor_s1/floor_s2, then train wide_s1/wide_s2, then figures.
#   STOP_AT: everything is stopped losslessly (solar SIGTERM -> checkpoint; golf STOP file -> save and exit)
#   and a morning report is written to OVERNIGHT_2026-11-25.md, so the laptop can simply be closed.
# Kill switch: touch ~/COMP2026/agentic/STOP_OVERNIGHT  (same clean stop, immediately)
set -u
STOP_AT="${STOP_AT:-07:30}"
A=~/COMP2026/agentic
SOL=$A/04_Mechanics_and_Electrostatics/solar_system/final_arc
GOLF=$A/Gravity_Golf
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=$A/overnight_2026-11-25.log
REPORT=$A/OVERNIGHT_2026-11-25.md
KILL=$A/STOP_OVERNIGHT
deadline=$(date -d "$STOP_AT" +%s); [ "$deadline" -lt "$(date +%s)" ] && deadline=$(date -d "tomorrow $STOP_AT" +%s)
log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
time_left() { [ ! -e "$KILL" ] && [ "$(date +%s)" -lt "$deadline" ]; }
solar_myr() {   # one line per unfinished run: tag and current Myr (from the log's last time stamp)
    for l in "$SOL"/data/rung6c_*.log; do b=$(basename "$l" .log); [ -f "$SOL/data/$b.npz" ] && continue
        t=$(grep -oE "(at|t =) +[0-9.]+ Myr" "$l" | tail -1 | grep -oE "[0-9.]+"); echo "$b ${t:-?}"; done; }

rm -f "$KILL"
log "queue start; hard stop at $(date -d @$deadline '+%a %H:%M') (SKIP_SOLAR=${SKIP_SOLAR:-0})"
[ -f "$A/.overnight_start_myr" ] || solar_myr > "$A/.overnight_start_myr"
if [ "${SKIP_SOLAR:-0}" != 1 ]; then

# ---------------- CPU: solar ----------------
( cd "$SOL" && ./resume_all_rung6c.sh ) >> "$LOG" 2>&1
sleep 120
n=$(pgrep -fc "python -u run_rung6c.py")
log "solar: $n run_rung6c processes running (expect 32)"
for l in "$SOL"/data/rung6c_*.log; do b=$(basename "$l" .log); [ -f "$SOL/data/$b.npz" ] && continue
    tail -n 3 "$l" | grep -q "^resumed" || log "WARNING: $b did not log 'resumed' (check it)"; done
for p in $(pgrep -f "python -u run_rung6c.py"); do renice -n 10 -p "$p" > /dev/null; done
log "solar runs reniced to +10"
fi

# ---------------- GPU: gravity golf ----------------
golf_one() {   # "run-name|args": one golf run at a time; stops it at the deadline
    time_left || return 0
    local name=${1%%|*} args=${1#*|}
    ( cd "$GOLF" && exec $PY -u step3.py --run "$name" $args >> "results/step3_$name.out" 2>&1 ) &
    local p=$!; log "golf: started $name ($args)"
    while kill -0 "$p" 2>/dev/null; do time_left || touch "$GOLF/STOP"; sleep 30; done
    log "golf: $name ended: $(grep -E 'all:|stopped after' "$GOLF/results/step3_$name.out" | tail -1 | cut -c1-90)"
}
# a golf run left over from the first launch: wait for it (or stop it at the deadline)
while pgrep -f "step3.py --run floor_s1" > /dev/null; do time_left || touch "$GOLF/STOP"; sleep 30; done
log "golf: floor_s1 ended: $(grep -E 'all:|stopped after' "$GOLF/results/step3_floor_s1.out" | tail -1 | cut -c1-90)"
rm -f "$GOLF/STOP"
WIDE="--bonus 1 --lr 1e-4 --width 512 --depth 3"
golf_one "floor_s2|--bonus 1 --resume"
golf_one "wide_s1|$WIDE --seed 1"
golf_one "wide_s2|$WIDE --seed 2"
if time_left; then
    log "golf: regenerating step 3 figures"
    ( cd "$GOLF" && timeout $(( deadline - $(date +%s) )) $PY -u step3.py --figures >> results/step3_figures_overnight.out 2>&1 )
    log "golf: figures exit code $?"
fi

# ---------------- wait for the deadline, logging progress every 30 min ----------------
k=0
while time_left; do
    sleep 60; k=$((k + 1))
    if [ $((k % 30)) -eq 0 ]; then
        log "progress: $(pgrep -fc 'python -u run_rung6c.py') solar runs; Myr range $(solar_myr | awk '{print $2}' | sort -g | sed -n '1p;$p' | paste -sd- )"
    fi
done

# ---------------- clean stop ----------------
log "stopping (deadline or kill switch)"
touch "$GOLF/STOP"
( cd "$SOL" && ./pause_rung6c.sh ) >> "$LOG" 2>&1
while pgrep -f "step3.py --run" > /dev/null; do sleep 10; done
log "all jobs stopped; writing report"

# ---------------- morning report ----------------
{
echo "# Overnight 2026-11-25 (unattended queue, overnight_queue.sh)"
echo
echo "Stopped at $(date '+%H:%M'). Everything is paused losslessly, so the laptop can be closed."
echo "Resume the solar runs later with: \`04_Mechanics_and_Electrostatics/solar_system/final_arc/resume_all_rung6c.sh\`"
echo
echo "## Solar runs (Rung 6c, of 20 Myr)"
echo
echo "| run | start Myr | end Myr |"; echo "|---|---|---|"
join <(sort "$A/.overnight_start_myr") <(solar_myr | sort) | awk '{printf "| %s | %s | %s |\n", $1, $2, $3}'
echo
echo "## Gravity golf step 3"
echo
for n in floor_s1 floor_s2 wide_s1 wide_s2; do
    f="$GOLF/results/step3_$n.out"; [ -f "$f" ] || { echo "- $n: not started"; continue; }
    echo "- $n: $(grep -E 'test success, deterministic|stopped after' "$f" | tail -1)"
done
echo
echo "## Queue log"
echo
echo '```'; cat "$LOG"; echo '```'
} > "$REPORT"
log "report written: $REPORT"
