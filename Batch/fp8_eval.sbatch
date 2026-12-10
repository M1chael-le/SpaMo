#!/bin/bash
#SBATCH --job-name=spamo-fp8-eval
#SBATCH --partition=dev_gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000
#SBATCH --time=00:30:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.err

# Post-training FP8 weight-only quantization (no retraining), on the same checkpoint and
# config as the LLM-Pruner sweep (Batch/llm_pruner_common.sh): tests the checkpoint as is
# (test/*) and with the T5 weights quantized to FP8 after merging LoRA (test_fp8/*).
# Runs the code of the checkout it is submitted from (submit from the repo root).
# Test runs are logged under $WS/eval_logs as <dataset>_bf16eval / <dataset>_fp8eval.
# Usage: sbatch Batch/fp8_eval.sbatch phoenix|csl

set -euo pipefail
DATASET="${1:?usage: fp8_eval.sbatch phoenix|csl}"
source "$SLURM_SUBMIT_DIR/Batch/llm_pruner_common.sh"  # CKPT, CONFIG, env (cds to the SpaMo repo)
cd "$SLURM_SUBMIT_DIR"
echo "code: $(pwd) @ $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
echo "checkpoint: $CKPT"
echo "config: $CONFIG"

EVAL_DIR="$WS/eval_logs"
mkdir -p "$EVAL_DIR"
echo "===== baseline (bf16) ====="
srun python main.py -c "$CONFIG" -e bleu --train False --test True --ckpt "$CKPT" \
    -l "$EVAL_DIR" -n "${DATASET}_bf16eval"
echo "===== FP8 weights ====="
srun python main.py -c "$CONFIG" -e bleu --train False --test True --ckpt "$CKPT" \
    -l "$EVAL_DIR" -n "${DATASET}_fp8eval" --fp8_weights
