#!/bin/bash
# Full-episode rollouts of a whole eval set (for FVD), one model load per array task.
#
#   SET=hudnav_eval MODEL=static_hudnav LORA=<weights.safetensors> NUM_CHUNKS=10 \
#     sbatch --account=<acct> --array=0-9 tools/slurm/rollout_eval_set.slurm
#
# Task k generates episodes k, k+NUM_CHUNKS, ... of data/${SET}_mg/eval_inputs into
# outputs/fvd_rollouts/$SET/$MODEL/<id>/; finished episodes are skipped on rerun.
# GEN_EXTRA adds generation flags, e.g. the YOLO memory filter (also set YOLO_ADDON=1).
#SBATCH --job-name=mg35-rollout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv
source tools/slurm/lib_env.sh
# YOLO_ADDON=1: needed by --validation_dynamic_object_filter (build_yolo_addon.slurm)
if [ -n "${YOLO_ADDON:-}" ]; then
  tar -C /tmp -xf .cache/env/yolo_addon.tar
  export PYTHONPATH=/tmp/yolo_addon YOLO_OFFLINE=true
fi
MERGED="${TMPDIR:-/tmp}/merged_${SLURM_JOB_ID}.safetensors"
cleanup_merged() { rm -f "$MERGED"; _mg35_release_env; }
trap cleanup_merged EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# keep the 11 GB T5 on CPU between prompt encodings so generation fits a 40 GB A100
export MG35_T5_OFFLOAD=1

"$PY" tools/merge_lora.py --base checkpoints/first-person.safetensors --lora "$LORA" --out "$MERGED"
"$PY" tools/rollout_eval_set.py --eval-inputs "data/${SET}_mg/eval_inputs" \
    --out "outputs/fvd_rollouts/$SET/$MODEL" --ckpt "$MERGED" \
    --chunk "${SLURM_ARRAY_TASK_ID:-0}" --num-chunks "${NUM_CHUNKS:-1}" \
    -- --height 352 --width 640 ${GEN_EXTRA:-}
