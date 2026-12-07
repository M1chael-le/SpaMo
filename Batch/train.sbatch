#!/bin/bash
#SBATCH --job-name=spamo-train
#SBATCH --partition=gpu_a100_il
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000
#SBATCH --time=16:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.err

# Step 3 of the rerun: training on one A100, at most 16 h per job.
# Resumable: if a run named NAME already has checkpoints/last.ckpt it continues
# from there (same log dir and wandb run); once training has finished, the run
# dir gets a DONE marker and later jobs exit right away. Submit chained jobs
# with Batch/chain.sh.
# Logs and checkpoints go to the slt-models workspace, metrics to wandb project "spamo".
# Usage: sbatch Batch/train.sbatch CONFIG NAME [extra main.py args]
#   sbatch Batch/train.sbatch configs/finetune.yaml phoenix

set -euo pipefail
source /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo/Batch/env.sh

CONFIG="${1:?usage: train.sbatch CONFIG NAME [extra main.py args]}"
NAME="${2:?usage: train.sbatch CONFIG NAME [extra main.py args]}"
shift 2

latest_run() { ls -d "$LOG_DIR"/*_"$NAME" 2>/dev/null | sort | tail -n 1 || true; }

RUN_DIR="$(latest_run)"
if [[ -n "$RUN_DIR" && -f "$RUN_DIR/DONE" ]]; then
    echo "$RUN_DIR is finished, nothing to do."
    exit 0
fi

if [[ -n "$RUN_DIR" && -f "$RUN_DIR/checkpoints/last.ckpt" ]]; then
    echo "Resuming $RUN_DIR from last.ckpt"
    srun python main.py -r "$RUN_DIR" --ckpt last.ckpt -e bleu --save_top_k "$SAVE_TOP_K" --wandb_project "$WANDB_PROJECT" "$@"
else
    echo "Starting new run $NAME"
    srun python main.py -c "$CONFIG" -n "$NAME" -e bleu --save_top_k "$SAVE_TOP_K" -l "$LOG_DIR" --wandb_project "$WANDB_PROJECT" "$@"
fi

# Only reached if training ended on its own (max_epochs or early stopping), not on timeout
touch "$(latest_run)/DONE"
