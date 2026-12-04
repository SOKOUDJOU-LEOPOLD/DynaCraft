#!/bin/bash
# FVD@200/400/600 with tools/LeopoldFVD.py (Leopold's PERSIST scorer) for one eval set.
#
#   SET=hudnav_eval MODELS="static_hudnav seg10k_final" [EXCLUDE=<file>] [EPISODES=<file>] \
#   [TAG=<name>] [SELF_TEST=1] sbatch --account=<acct> tools/slurm/LeopoldFVD.slurm
#
# MODELS are dirs under outputs/fvd_rollouts/$SET. Results go to
# outputs/leopold_fvd/$SET/${TAG:-all}/<model>/fvd.json.
#SBATCH --job-name=mg35-leopold-fvd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${SET:?set SET}" "${MODELS:?set MODELS}"

source tools/slurm/lib_env.sh
trap _mg35_release_env EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

IN="data/${SET}_mg/eval_inputs"
SUB=()
[ -n "${EPISODES:-}" ] && SUB+=(--episodes "$EPISODES")
[ -n "${EXCLUDE:-}" ] && SUB+=(--exclude "$EXCLUDE")

if [ -n "${SELF_TEST:-}" ]; then
  "$PY" tools/LeopoldFVD.py --eval-inputs "$IN" --self-test "${SUB[@]}"
fi
for m in $MODELS; do
  "$PY" tools/LeopoldFVD.py --eval-inputs "$IN" --rollout-dir "outputs/fvd_rollouts/$SET/$m" \
      --output-dir "outputs/leopold_fvd/$SET/${TAG:-all}/$m" "${SUB[@]}"
done
