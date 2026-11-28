#!/bin/bash
# Ignition without diffraction spikes (frames from the flash on) and the longer assembly ending (new frames only).
cd "$(dirname "$0")/.."
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=${LOG:-/tmp}
E="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1"
for i in 0 1 2; do $E $PY beauty/ignition.py ignition_evolution movie $i 3 > $LOG/ev_$i.log 2>&1 & done
for i in $(seq 0 4); do $E $PY beauty/orrery.py movie $i 5 > $LOG/orr_$i.log 2>&1 & done
wait
for m in ignition_evolution orrery; do $PY beauty/make_movie.py $m 24; done
echo all done
