#!/bin/bash
# Build and pack the Python environment on a CPU node (see tools/build_env.sh).
#
#   sbatch --account=<acct> tools/slurm/build_env.slurm     # -> .cache/env/mg35_env.tar
#SBATCH --job-name=mg35-build-env
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load WebProxy 2>/dev/null || true   # TAMU HPRC compute nodes reach the internet only through it
bash tools/build_env.sh
