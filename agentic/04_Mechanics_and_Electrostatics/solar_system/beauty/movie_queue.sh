#!/bin/bash
# Waits for the collapse and ignition workers, renders the formation movie on the freed cores, then assembles movies.
cd "$(dirname "$0")/.."
PY=~/anaconda3/envs/HaloPipeline/bin/python
LOG=${LOG:-/tmp}
while ps aux | grep -q "[c]ollapse.py movie"; do sleep 30; done
$PY beauty/make_movie.py collapse 24
for i in $(seq 0 9); do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY beauty/formation.py movie $i 10 > $LOG/form_$i.log 2>&1 & done
while ps aux | grep -q "[i]gnition.py ignition_"; do sleep 30; done
$PY beauty/make_movie.py ignition_evolution 24
$PY beauty/make_movie.py ignition_feeding 24
while ps aux | grep -q "[f]ormation.py movie"; do sleep 30; done
$PY beauty/make_movie.py formation 24
echo all done
