#!/bin/bash
# Submit N copies of a resumable sbatch script, each starting after the previous
# one ends (afterany: also after a 16 h timeout). Jobs that find their work
# finished exit within seconds.
# Usage: Batch/chain.sh N [--dependency=afterok:JOBID] SCRIPT [args...]
#   Batch/chain.sh 2 Batch/train.sbatch configs/finetune_csl.yaml csl
# Prints the job id of the last job in the chain.
set -euo pipefail
N="$1"; shift
DEP=""
if [[ "${1:-}" == --dependency=* ]]; then DEP="${1#--dependency=}"; shift; fi
for ((i = 1; i <= N; i++)); do
    JOB=$(sbatch --parsable ${DEP:+--dependency=$DEP} "$@")
    echo "submitted $JOB ($i/$N): $*" >&2
    DEP="afterany:$JOB"
done
echo "$JOB"
