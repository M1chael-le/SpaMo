# Shared settings for the LLM-Pruner scripts. Everything lives in the slt-models workspace.
# Usage (sourced): DATASET=phoenix|csl
WS=/pfs/work9/workspace/scratch/ka_uvelk-slt-models/SpaMo
LOG_DIR=$WS/logs                       # run dirs, incl. the recovery checkpoints
case "$DATASET" in
    phoenix)
        CKPT=$WS/checkpoints/2026-10-27T10-32-00_finetune/epoch=00073-step=0032856-bleu4=24.35.ckpt
        CONFIG=configs/llm_pruner.yaml
        NAME=llmpruner_phoenix ;;
    csl)
        CKPT=$WS/checkpoints/2026-10-27T10-36-25_finetune_csl/epoch=00079-step=0092000-bleu4=18.31.ckpt
        CONFIG=configs/llm_pruner_csl.yaml
        NAME=llmpruner_csl ;;
    *) echo "first argument must be phoenix or csl" >&2; exit 1 ;;
esac
export HF_HUB_CACHE=$WS/hf_cache        # some from_pretrained calls ignore cache_dir
source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate SpaMo
cd /pfs/data6/home/ka/ka_stud/ka_uvelk/models/SpaMo
