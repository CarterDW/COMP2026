#!/bin/bash
# Overnight filler for the final arc: as solar (Rung 6c) runs finish, start step-8 long-term runs in the freed slots.
# Keeps solar + step 7 + step 8 processes <= MAX_PROCS and available RAM >= MIN_RAM_MB; launches nothing after
# the next STOP_AT (the runs themselves pause at STOP_AT and resume from checkpoints when this script runs again).
# Order: checkpointed (paused) jobs first, then the full model, the other arms, and finally the shadow copies.
cd "$(dirname "$0")"
rm -f STOP_LONGTERM                                    # launching means: run (the stop file pauses a running queue)
PY=~/anaconda3/envs/HaloPipeline/bin/python
MAX_PROCS=${MAX_PROCS:-31}; MIN_RAM_MB=${MIN_RAM_MB:-3000}; STOP_AT=${STOP_AT:-08:30}
LOG=data/longterm/queue.log; mkdir -p data/longterm
jobs() {
  local order=(pl200_inner1.87_frag pl200_inner1.87 inner1.87_frag inner1.87_frag_nested pl200_frag)
  for sh in "" " --shadow"; do for arm in "${order[@]}"; do
    for f in data/rung6c_seed[0-9]_${arm}.npz; do
      [ -e "$f" ] || continue
      t=$(basename "$f" .npz); echo "$t$sh"
    done; done; done
}
# run until the next STOP_AT from now (works whether started at night or in the day)
END=$(date -d "today $STOP_AT" +%s); [ "$END" -le "$(date +%s)" ] && END=$(date -d "tomorrow $STOP_AT" +%s)
while [ "$(date +%s)" -lt "$END" ]; do
  [ -e STOP_LONGTERM ] && { echo "$(date +%H:%M) stop file, queue exits" >> $LOG; exit 0; }
  n=$(ps aux | grep -cE "[r]un_rung6c|[l]yapunov.py|[l]ongterm.py")
  ram=$(free -m | awk '/Mem:/ {print $7}')
  if [ "$n" -lt "$MAX_PROCS" ] && [ "$ram" -ge "$MIN_RAM_MB" ]; then
    pick=""
    # paused jobs (checkpoint present) first, then fresh ones
    for pass in resume fresh; do
      while read -r job; do
        t=${job%% *}; name=$t; [[ "$job" == *--shadow ]] && name=${t}_shadow
        [ -e data/longterm/$name.npz ] && [ ! -e data/longterm/${name}_checkpoint.npz ] && continue
        ps aux | grep -q "[l]ongterm.py $job\$" && continue
        if [ $pass = resume ] && [ ! -e data/longterm/${name}_checkpoint.npz ]; then continue; fi
        pick=$job; break
      done < <(jobs)
      [ -n "$pick" ] && break
    done
    if [ -n "$pick" ]; then
      name=${pick%% *}; [[ "$pick" == *--shadow ]] && name=${name}_shadow
      env NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 STOP_AT=$STOP_AT nohup nice -n 15 $PY -u longterm.py $pick >> data/longterm/$name.log 2>&1 &
      echo "$(date +%H:%M) start $pick (procs $n, RAM $ram MB)" >> $LOG
      sleep 60; continue
    fi
  fi
  sleep 300
done
echo "$(date +%H:%M) past STOP_AT, queue exits" >> $LOG
