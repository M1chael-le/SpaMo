#!/bin/bash
#SBATCH --job-name=spamo-fp8-eval
#SBATCH --partition=dev_gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000
#SBATCH --time=00:30:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.err

# Post-training FP8 quantization (no retraining), on the same checkpoint and config as
# the LLM-Pruner sweep (Batch/llm_pruner_common.sh). Tests every variant of
# spamo/fp8_quant.py one after the other on the same GPU, so the timings compare:
#   none (merged bf16 baseline), fp8_w, fp8_w_all, fp8_w8a8
# and logs, per variant, BLEU/ROUGE plus model size, peak GPU memory, generation time
# and compression time as test_<variant>/*.
# Runs the code of the checkout it is submitted from (submit from the repo root).
# Test runs are logged under $WS/eval_logs as <dataset>_<variant>.
# Usage: sbatch Batch/fp8_eval.sbatch phoenix|csl [variants...]
#   e.g. sbatch Batch/fp8_eval.sbatch csl none fp8_w8a8

set -euo pipefail
DATASET="${1:?usage: fp8_eval.sbatch phoenix|csl [variants...]}"
shift
if [[ $# -gt 0 ]]; then VARIANTS=("$@"); else VARIANTS=(none fp8_w fp8_w_all fp8_w8a8); fi
source "$SLURM_SUBMIT_DIR/Batch/llm_pruner_common.sh"  # CKPT, CONFIG, env (cds to the SpaMo repo)
cd "$SLURM_SUBMIT_DIR"

# torchao (real FP8 tensors and kernels) is installed outside the SpaMo env:
#   pip install --no-deps --target $WS/pylibs/torchao-0.18.0 torchao==0.18.0
export PYTHONPATH="$WS/pylibs/torchao-0.18.0${PYTHONPATH:+:$PYTHONPATH}"

echo "code: $(pwd) @ $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
echo "checkpoint: $CKPT"
echo "config: $CONFIG"
echo "variants: ${VARIANTS[*]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

EVAL_DIR="$WS/eval_logs"
mkdir -p "$EVAL_DIR"
for V in "${VARIANTS[@]}"; do
    echo "===== $V ====="
    srun python main.py -c "$CONFIG" -e bleu --train False --test True --ckpt "$CKPT" \
        -l "$EVAL_DIR" -n "${DATASET}_${V}" --compress "$V"
done
