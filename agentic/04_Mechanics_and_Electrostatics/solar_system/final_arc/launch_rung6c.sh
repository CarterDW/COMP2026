#!/usr/bin/env bash
# Start Rung 6c runs (final arc step 5) detached (they survive closing the app; sleep only pauses them).
# Usage: ./launch.sh SEED [SEED ...] [-- run_rung6c.py options]   e.g.  ./launch.sh 1 2 3 -- --planetesimals 200
# Logs: data/rung6c_seedN[_plM].log, appended to, so a --resume continues the same log.
# Pause: ./pause.sh (keeps the last checkpoint); continue with the same launch command plus --resume.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
seeds=(); while [[ $# -gt 0 && "$1" != "--" ]]; do seeds+=("$1"); shift; done
[[ $# -gt 0 ]] && shift
suffix=""; args=("$@")
for ((k = 0; k < ${#args[@]}; k++)); do
    [[ "${args[k]}" == "--planetesimals" && "${args[k+1]}" != "0" ]] && suffix="_pl${args[k+1]}"
done
for ((k = 0; k < ${#args[@]}; k++)); do
    [[ "${args[k]}" == "--inner-mass" ]] && suffix="${suffix}_inner${args[k+1]}"
done
for a in "${args[@]}"; do
    [[ "$a" == "--fragment" ]] && suffix="${suffix}_frag"
    [[ "$a" == "--no-giant" ]] && suffix="${suffix}_nogiant"
done
for ((k = 0; k < ${#args[@]}; k++)); do
    [[ "${args[k]}" == "--ecc-scale" ]] && suffix="${suffix}_ecc${args[k+1]}"
done
for a in "${args[@]}"; do [[ "$a" == "--nested" ]] && suffix="${suffix}_nested"; done
for s in "${seeds[@]}"; do
    log="data/rung6c_seed$s$suffix.log"
    setsid nohup ~/anaconda3/envs/HaloPipeline/bin/python -u run_rung6c.py --seed "$s" "$@" >> "$log" 2>&1 < /dev/null &
    echo "started seed $s (pid $!), log: $(pwd)/$log"
done
