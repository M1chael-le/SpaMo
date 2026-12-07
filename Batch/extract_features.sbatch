#!/bin/bash
#SBATCH --job-name=spamo-extract
#SBATCH --partition=gpu_a100_il
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000
#SBATCH --time=16:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.err

# Step 2 of the rerun: feature extraction (paper Sec. 4.1) on one A100, at most 16 h per job.
#   vit: CLIP ViT-L/14 with S2 (scales 1 2)  -> features/clip-vit-large-patch14_feat_<ds>/<split>/<id>_s2wrapping.npy
#   mae: VideoMAE-L, 16-frame clips, stride 8 -> features/mae_feat_<ds>/<split>/<id>_overlap-8.npy
# Every job prints "[timing]" lines (model load, videos and seconds per split);
# the sum over all jobs is the total feature extraction time.
# Extra args go to the script, to split work that does not fit into 16 h:
#   --mode train --shard 0 --num_shards 2   (first half of the train split)
# Usage: sbatch Batch/extract_features.sbatch {phoenix|csl} {vit|mae} [--mode ...] [--shard K --num_shards N]

set -euo pipefail
source /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo/Batch/env.sh

DATASET="${1:?usage: extract_features.sbatch {phoenix|csl} {vit|mae}}"
ENCODER="${2:?usage: extract_features.sbatch {phoenix|csl} {vit|mae}}"
shift 2

echo "[timing] job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader), start $(date -Is)"

case "$DATASET" in
    phoenix) ANNO_ROOT=./preprocess/Phoenix14T; VIDEO_ROOT="$PHOENIX_FRAMES" ;;
    csl)     ANNO_ROOT=./preprocess/CSL-Daily;  VIDEO_ROOT="$CSL_RAW" ;;
    *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

case "$ENCODER" in
    vit)
        srun python scripts/vit_extract_feature.py \
            --anno_root "$ANNO_ROOT" \
            --model_name openai/clip-vit-large-patch14 \
            --video_root "$VIDEO_ROOT" \
            --cache_dir "$HF_HUB_CACHE" \
            --save_dir "$FEAT_DIR" \
            --s2_mode s2wrapping \
            --scales 1 2 \
            --batch_size 32 \
            --device cuda:0 "$@" ;;
    mae)
        srun python scripts/mae_extract_feature.py \
            --anno_root "$ANNO_ROOT" \
            --model_name MCG-NJU/videomae-large \
            --video_root "$VIDEO_ROOT" \
            --cache_dir "$HF_HUB_CACHE" \
            --save_dir "$FEAT_DIR" \
            --overlap_size 8 \
            --batch_size 32 \
            --device cuda:0 "$@" ;;
    *) echo "unknown encoder $ENCODER"; exit 1 ;;
esac

echo "[timing] job $SLURM_JOB_ID end $(date -Is)"
