#!/bin/bash
#SBATCH --job-name=spamo-llmpruner-scores
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --mem=50000
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# Computes and caches the LLM-Pruner importance scores (pruning.scores_path) of a checkpoint.
# Usage: sbatch llm_pruner_scores.sbatch [ckpt] [config]
#   Phoenix: sbatch Batch/llm_pruner_scores.sbatch <phoenix e73 ckpt> configs/llm_pruner.yaml
#   CSL:     sbatch Batch/llm_pruner_scores.sbatch <csl e79 ckpt> configs/llm_pruner_csl.yaml
# Then:  sbatch --dependency=afterok:<jobid> Batch/llm_pruner_sweep.sbatch [ckpt] [config]

set -euo pipefail

CKPT="${1:-/pfs/work9/workspace/scratch/ka_uvelk-models/SpaMo/logs/2026-10-27T10-32-00_finetune/checkpoints/epoch=00073-step=0032856-bleu4=24.35.ckpt}"
CONFIG="${2:-configs/llm_pruner.yaml}"
LOG_DIR="/pfs/work9/workspace/scratch/ka_uvelk-models/SpaMo/logs"

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate SpaMo
cd /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo

srun python main.py -c "$CONFIG" -e bleu -l "$LOG_DIR" --ckpt "$CKPT" --scores_only
