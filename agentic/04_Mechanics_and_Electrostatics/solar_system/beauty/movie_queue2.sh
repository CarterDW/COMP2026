#!/bin/bash
# After the formation workers finish: render the orrery movie on 10 workers and assemble it.
cd "$(dirname "$0")/.."
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=${LOG:-/tmp}
while ps aux | grep -q "[f]ormation.py movie"; do sleep 30; done
for i in $(seq 0 9); do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY beauty/orrery.py movie $i 10 > $LOG/orr_$i.log 2>&1 & done
sleep 20
while ps aux | grep -q "[o]rrery.py movie"; do sleep 30; done
$PY beauty/make_movie.py orrery 24
echo orrery done
