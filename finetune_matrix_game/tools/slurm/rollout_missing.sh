#!/bin/bash
# Find eval episodes with no finished rollout and submit one GPU task per episode.
#
#   SET=hudnav_eval MODEL=static_hudnav LORA=<weights.safetensors> \
#     bash tools/slurm/rollout_missing.sh [--account=<acct>] [other sbatch flags]
#
# DRY_RUN=1 only lists the missing episodes.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${SET:?set SET}" "${MODEL:?set MODEL}"

IN="data/${SET}_mg/eval_inputs"
OUT="outputs/fvd_rollouts/$SET/$MODEL"
LIST=".cache/rollout_missing/${SET}_${MODEL}_$(date +%Y%m%d_%H%M%S).txt"
mkdir -p .cache/rollout_missing

for ep in $(ls "$IN" | sort); do
  [ -s "$OUT/$ep/result_600f_24fps.mp4" ] || echo "$ep"
done > "$LIST"

N=$(wc -l < "$LIST")
echo "[missing] $N of $(ls "$IN" | wc -l) episodes missing in $OUT (list: $LIST)"
cat "$LIST"
[ "$N" -gt 0 ] || exit 0
[ -z "${DRY_RUN:-}" ] || exit 0
: "${LORA:?set LORA}"
[ -f "$LORA" ] || { echo "LORA not found: $LORA"; exit 1; }

sbatch --job-name="mg35-ro-missing-${MODEL}" --array=0-$((N - 1)) \
    --export=ALL,SET="$SET",MODEL="$MODEL",LORA="$(realpath "$LORA")",LIST="$LIST" \
    "$@" tools/slurm/rollout_missing.slurm
