#!/bin/bash
#SBATCH --job-name=spamo-llmpruner
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000
#SBATCH --time=24:00:00
#SBATCH --array=0-8:2
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%A_%a.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%A_%a.err

# LLM-Pruner sweep (default ratios 0, 20, 40, 60, 80 %): array task i prunes i*10 % of the heads and FFN neurons in every pruned
# layer (blocks 3-22 of each stack), tests the pruned model (test_pruned/*), runs the
# LLM-Pruner recovery (LoRA on all linear layers, 1,554 steps) and tests again (test/*).
# The share of all T5 parameters removed is lower than the ratio (first 3 and last block
# and the embeddings stay dense); the log prints it ("T5 params ... removed").
# Run llm_pruner_scores.sbatch first so all tasks share the cached scores.
# Usage: sbatch Batch/llm_pruner_sweep.sbatch phoenix|csl
#   other ratios: sbatch --array=85,88 Batch/llm_pruner_sweep.sbatch phoenix (ids >= 10 are percentages)

set -euo pipefail
DATASET="${1:?usage: llm_pruner_sweep.sbatch phoenix|csl}"
source /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo/Batch/llm_pruner_common.sh

# task id 0-9 -> 0 %, 10 %, ..., 90 %; task id >= 10 -> that percentage (e.g. 85 -> 0.85)
if (( SLURM_ARRAY_TASK_ID < 10 )); then PCT=$((SLURM_ARRAY_TASK_ID * 10)); else PCT=$SLURM_ARRAY_TASK_ID; fi
RATIO=$(awk "BEGIN { print $PCT / 100 }")

srun python main.py -c "$CONFIG" -e bleu -l "$LOG_DIR" --ckpt "$CKPT" \
    --pruning_ratio "$RATIO" -n "${NAME}${PCT}"
