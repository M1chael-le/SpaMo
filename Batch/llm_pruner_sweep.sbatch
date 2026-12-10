#!/bin/bash
#SBATCH --job-name=spamo-llmpruner
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --mem=50000
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

# LLM-Pruner sweep: array task i prunes i*10 % of the heads and FFN neurons in every pruned
# layer (blocks 3-22 of each stack), tests the pruned model (test_pruned/*), runs the
# LLM-Pruner recovery (LoRA on all linear layers, 2 epochs) and tests again (test/*).
# The share of all T5 parameters removed is lower than the ratio (first 3 and last block
# and the embeddings stay dense); the log prints it ("T5 params ... removed").
# Run llm_pruner_scores.sbatch first so all tasks share the cached scores.
# Usage: sbatch llm_pruner_sweep.sbatch [ckpt] [config] [run name prefix]

set -euo pipefail

CKPT="${1:-/pfs/work9/workspace/scratch/ka_uvelk-models/SpaMo/logs/2026-10-27T10-32-00_finetune/checkpoints/epoch=00073-step=0032856-bleu4=24.35.ckpt}"
CONFIG="${2:-configs/llm_pruner.yaml}"
NAME="${3:-llmpruner}"
LOG_DIR="/pfs/work9/workspace/scratch/ka_uvelk-models/SpaMo/logs"

PCT=$((SLURM_ARRAY_TASK_ID * 10))
RATIO=$(printf "0.%d" "$SLURM_ARRAY_TASK_ID")

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate SpaMo
cd /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo

srun python main.py -c "$CONFIG" -e bleu -l "$LOG_DIR" --ckpt "$CKPT" \
    --pruning_ratio "$RATIO" -n "${NAME}${PCT}"
