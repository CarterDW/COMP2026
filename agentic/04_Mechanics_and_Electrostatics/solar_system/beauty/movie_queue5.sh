#!/bin/bash
# Fix-up renders: formation (caption, visible 1 AU ring) and the assembly's opening hold (correct counts).
cd "$(dirname "$0")/.."
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=${LOG:-/tmp}
E="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1"
for i in $(seq 0 5); do $E $PY beauty/formation.py movie $i 6 > $LOG/form_$i.log 2>&1 & done
for i in 0 1; do $E $PY beauty/orrery.py movie $i 2 > $LOG/orr_$i.log 2>&1 & done
wait
for m in formation orrery; do $PY beauty/make_movie.py $m 24; done
echo all done
