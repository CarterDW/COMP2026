#!/usr/bin/env bash
# Resume every unfinished Rung 6c run (final arc step 5) from its checkpoint: 32 runs, one per core.
# ecc x3 stays paused (it can't reach 20 Myr in time) unless WITH_ECC3=1. Finished runs exit at once.
# Same arguments they were launched with, plus --resume. Pause again with ./pause_rung6c.sh (lossless).
set -euo pipefail
cd "$(dirname "$0")"
B="--planetesimals 200 --inner-mass 1.87"
./launch_rung6c.sh 1 2 3 4 5 6 7 8 -- $B --resume                                      # arm B (mass-matched)
./launch_rung6c.sh 1 2 3 4 5 6 7 8 -- $B --fragment --resume                           # arm C (+ fragmentation)
./launch_rung6c.sh 1 2 3 4 -- $B --fragment --no-giant --resume                        # removal: no giant
./launch_rung6c.sh 1 2 3 4 -- --planetesimals 0 --inner-mass 1.87 --fragment --nested --resume   # removal: no swarm
[ -n "${WITH_ECC3:-}" ] && ./launch_rung6c.sh 1 2 3 4 -- $B --fragment --ecc-scale 3 --nested --resume            # removal: ecc x3
./launch_rung6c.sh 1 2 3 4 -- $B --fragment --ecc-scale 0.333 --nested --resume        # removal: ecc x1/3
