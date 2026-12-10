#!/bin/bash
#SBATCH --job-name=spamo-llmpruner-scores
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --mem=50000
#SBATCH --time=01:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.err

# Computes and caches the LLM-Pruner importance scores (pruning.scores_path) of the main
# checkpoint of a dataset.
# Usage: sbatch Batch/llm_pruner_scores.sbatch phoenix|csl
# Then:  sbatch --dependency=afterok:<jobid> Batch/llm_pruner_sweep.sbatch phoenix|csl

set -euo pipefail
DATASET="${1:?usage: llm_pruner_scores.sbatch phoenix|csl}"
source /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo/Batch/llm_pruner_common.sh

srun python main.py -c "$CONFIG" -e bleu -l "$LOG_DIR" --ckpt "$CKPT" --scores_only
