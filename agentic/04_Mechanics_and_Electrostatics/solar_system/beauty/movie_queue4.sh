#!/bin/bash
# Re-render the tweaked movies (dramatic ignition, falling clumps, formation spiral + inner edge, assembly holds).
# At most 8 workers at a time: the machine has 16 GB shared with the solar runs.
cd "$(dirname "$0")/.."
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=${LOG:-/tmp}
E="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1"
for i in 0 1; do $E $PY beauty/ignition.py ignition_evolution movie $i 2 > $LOG/ev_$i.log 2>&1 & done
for i in 0 1; do $E $PY beauty/ignition.py ignition_feeding movie $i 2 > $LOG/fd_$i.log 2>&1 & done
for i in 0 1 2 3; do $E $PY beauty/formation.py movie $i 4 > $LOG/form_$i.log 2>&1 & done
wait
for i in $(seq 0 7); do $E $PY beauty/orrery.py movie $i 8 > $LOG/orr_$i.log 2>&1 & done
wait
for m in ignition_evolution ignition_feeding formation orrery; do $PY beauty/make_movie.py $m 24; done
echo all done
