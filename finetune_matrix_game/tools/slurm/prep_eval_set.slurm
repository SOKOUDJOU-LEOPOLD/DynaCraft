#!/bin/bash
# Convert a folder of Craftium eval episodes and write infer.py inputs (CPU only).
#
#   sbatch --account=<acct> tools/slurm/prep_eval_set.slurm <src> <out root>
#   e.g. data/persist_eval data/persist_eval_mg
#   # only the episodes of one split listed in a splits.json (hudnav-20k):
#   SPLITS=data/hudnav-20k/motworld-hudnav-20k.splits.json SPLIT=eval \
#     sbatch ... prep_eval_set.slurm data/hudnav-20k/OpenWorldCreativeHud-v0 data/hudnav_eval_mg
#
# Writes <out>/{scenes,captions} and <out>/eval_inputs/<id>/. Generation needs
# nothing else; val/loss also needs depth (depth_da3_array.slurm) and an index.
#SBATCH --job-name=mg35-prep-eval
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source tools/slurm/lib_env.sh

SRC=${1:?usage: prep_eval_set.slurm <src> <out root>}
OUT=${2:?usage: prep_eval_set.slurm <src> <out root>}
SRC_ARGS=()
[ -n "${SPLITS:-}" ] && SRC_ARGS=(--splits "$SPLITS" --split "${SPLIT:-eval}")
"$PY" tools/craftium_to_matrixgame.py --src "$SRC" "${SRC_ARGS[@]}" --out "$OUT" | tail -3
"$PY" tools/craftium_eval_inputs.py --root "$OUT" --out "$OUT/eval_inputs" | tail -1
echo "[prep] $OUT: $(ls "$OUT/scenes" | wc -l) scenes, $(ls "$OUT/eval_inputs" | wc -l) eval inputs"
