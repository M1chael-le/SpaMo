#!/bin/bash
#SBATCH --job-name=spamo-prepare
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32000
#SBATCH --time=03:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/slurm/%x-%j.err

# Step 1 of the rerun: data preprocessing.
#  - resizes the Phoenix14T frames (210x260 -> 256x256) into the slt-models workspace
#  - rebuilds the CSL-Daily annotations and checks them against preprocess/CSL-Daily
# Usage: sbatch Batch/prepare_data.sbatch

set -euo pipefail
source /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo/Batch/env.sh

python scripts/resize_phoenix.py \
    --src_root "$PHOENIX_RAW" \
    --dst_root "$PHOENIX_FRAMES" \
    --workers "$SLURM_CPUS_PER_TASK"

python scripts/prepare_csl_daily.py \
    --label_dir "$CSL_RAW/sentence_label" \
    --frame_root "$CSL_RAW/CSL-Daily_256x256px" \
    --out_dir "$WS/preprocess/CSL-Daily"

# The committed annotations are what training uses; make sure the rebuild matches them
python - "$WS/preprocess/CSL-Daily" ./preprocess/CSL-Daily <<'PY'
import sys, numpy as np
new, old = sys.argv[1], sys.argv[2]
for split in ['train', 'dev', 'test']:
    a = np.load(f'{new}/{split}_info_ml.npy', allow_pickle=True).item()
    b = np.load(f'{old}/{split}_info_ml.npy', allow_pickle=True).item()
    a.pop('prefix', None); b.pop('prefix', None)
    print(split, len(a), 'samples,', 'identical' if a == b else 'DIFFERENT from committed annotations')
PY
