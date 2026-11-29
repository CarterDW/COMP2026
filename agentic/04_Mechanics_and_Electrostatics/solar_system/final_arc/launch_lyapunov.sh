#!/bin/bash
# Step 7 (at low priority, nice 15, so the PC stays responsive): launch (or resume) the 12 Lyapunov runs, one core each. They pause themselves at STOP_AT (default 08:30)
# or when final_arc/STOP_LYAPUNOV exists, and resume from their checkpoints when this script is run again.
cd "$(dirname "$0")"
rm -f STOP_LYAPUNOV
PY=~/anaconda3/envs/HaloPipeline/bin/python
for r in ref d1e-14 d1e-13 d1e-12 d1e-11 d1e-10 d1e-09 d1e-08 d1e-07 d1e-06; do
  env NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup nice -n 15 $PY -u lyapunov.py $r >> data/lyapunov/$r.log 2>&1 &
done
for r in ref_half d1e-10_half; do
  env NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 T_END_MYR=25 nohup nice -n 15 $PY -u lyapunov.py $r >> data/lyapunov/$r.log 2>&1 &
done
