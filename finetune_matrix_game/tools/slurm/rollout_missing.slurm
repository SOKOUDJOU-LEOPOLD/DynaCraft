#!/bin/bash
# One missing eval episode per array task, so the gaps of a rollout_eval_set run
# finish in parallel instead of one after another. Submit via rollout_missing.sh,
# which writes the episode list ($LIST) and sets --array to match it.
#SBATCH --job-name=mg35-ro-missing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

EP=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
[ -n "$EP" ] || { echo "no episode for task $SLURM_ARRAY_TASK_ID in $LIST"; exit 1; }
echo "[missing] task $SLURM_ARRAY_TASK_ID -> $SET/$MODEL/$EP"

nvidia-smi --query-gpu=name,memory.total --format=csv
source tools/slurm/lib_env.sh
TAG="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
MERGED="${TMPDIR:-/tmp}/merged_${TAG}.safetensors"
# a one-episode eval-inputs dir, and a workspace no other job can share
ONE=".cache/rollout_missing/inputs_${TAG}"
WORK=".cache/rollout_missing/work_${TAG}"
cleanup() { rm -f "$MERGED"; rm -rf "$ONE"; _mg35_release_env; }
trap cleanup EXIT
mkdir -p "$ONE"
ln -sfn "$(realpath "data/${SET}_mg/eval_inputs/$EP")" "$ONE/$EP"

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MG35_T5_OFFLOAD=1

"$PY" tools/merge_lora.py --base checkpoints/first-person.safetensors --lora "$LORA" --out "$MERGED"
"$PY" tools/rollout_eval_set.py --eval-inputs "$ONE" \
    --out "outputs/fvd_rollouts/$SET/$MODEL" --ckpt "$MERGED" --work "$WORK" \
    -- --height 352 --width 640
