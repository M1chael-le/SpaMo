# Shared paths for the SpaMo rerun (workspace "slt-models", allocated 2026-12-07 for 60 days).
WS=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/SpaMo
REPO=/pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo
DATASETS=/pfs/work9/workspace/scratch/ka_uvelk-datasets

PHOENIX_RAW=$DATASETS/PHOENIX-2014-T-release-v3/PHOENIX-2014-T
PHOENIX_FRAMES=$WS/data/Phoenix14T          # resized 256x256 frames (scripts/resize_phoenix.py)
CSL_RAW=$DATASETS/CSL-Daily
FEAT_DIR=$WS/features
LOG_DIR=$WS/logs
WANDB_PROJECT=spamo
SAVE_TOP_K=10                                # best checkpoints kept per run (+ last.ckpt)

# Some from_pretrained calls ignore --cache_dir
export HF_HUB_CACHE=$WS/hf_cache
export WANDB_PROJECT

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate SpaMo
cd "$REPO"
