#!/bin/bash
# After the orrery movie: re-render the collapse movie (fixed rotation) on 5 workers (RAM is 16 GB shared with the sims) and assemble all GIFs again.
cd "$(dirname "$0")/.."
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=${LOG:-/tmp}
until [ -f beauty/out/orrery.mp4 ] && ! ps aux | grep -q "[o]rrery.py movie"; do sleep 30; done
rm -rf beauty/frames/collapse
for i in $(seq 0 4); do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY beauty/collapse.py movie $i 5 > $LOG/col_$i.log 2>&1 & done
sleep 20
while ps aux | grep -q "[c]ollapse.py movie"; do sleep 30; done
for m in collapse ignition_evolution ignition_feeding formation orrery; do $PY beauty/make_movie.py $m 24; done
echo all done
