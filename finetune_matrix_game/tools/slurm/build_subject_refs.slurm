#!/bin/bash
# Write objects/protagonist_refs/ from HUDseg for converted seg10k scenes (CPU only).
#
#   sbatch --account=<acct> tools/slurm/build_subject_refs.slurm <scenes dir> [flags...]
#SBATCH --job-name=mg35-subject-refs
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

SCENES=${1:?usage: build_subject_refs.slurm <scenes dir> [flags...]}
"$PY" tools/build_subject_refs.py --scenes "$SCENES" --seg-root data/HUDseg \
    --workers "$SLURM_CPUS_PER_TASK" "${@:2}" | grep -E 'NOREFS|^Done' | tail -40
