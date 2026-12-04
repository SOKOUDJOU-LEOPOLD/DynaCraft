#!/bin/bash
# Write objects/dynamic_masks.jsonl from HUDseg for converted seg10k scenes (CPU only).
#
#   sbatch --account=<acct> tools/slurm/build_dynamic_masks.slurm <scenes dir> [flags...]
#   e.g. data/seg10k_mg/unseen200/scenes
#        data/seg10k_mg/train/scenes --ids splits/seg10k_seen200_ids.txt
#SBATCH --job-name=mg35-dyn-masks
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source tools/slurm/lib_env.sh

SCENES=${1:?usage: build_dynamic_masks.slurm <scenes dir> [flags...]}
"$PY" tools/seg_to_dynamic_masks.py --scenes "$SCENES" --seg-root data/HUDseg \
    --workers "$SLURM_CPUS_PER_TASK" "${@:2}" | tail -8
