#!/bin/bash
# Rollouts of an eval set with the released models, no fine-tuning:
#   base      checkpoints/first-person.safetensors via rollout_eval_set.py (same path
#             as the fine-tuned rollouts, just no LoRA merged)
#   distilled checkpoints/distilled-first-person.safetensors via infer_distilled.py
#             (CONFIG, default 640x352, 8 blocks; camera padded by holding the last pose)
# into outputs/fvd_rollouts/$SET/{base,distilled}/<id>/; finished episodes are skipped.
#
#   SET=seg10k_seen2 sbatch --account=<acct> tools/slurm/rollout_base_distilled.slurm
#   # then the grids:  SET=seg10k_seen2 STEP=grid sbatch ... (same script, cpu is fine)
#SBATCH --job-name=mg35-base-distilled
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SET=${SET:?set SET, e.g. seg10k_seen2}
IN=data/${SET}_mg/eval_inputs
R=outputs/fvd_rollouts/$SET
CONFIG=${CONFIG:-configs/infer_distilled_8blocks_352p.yaml}
BLOCKS=${BLOCKS:-8}
FT_MODEL=${FT_MODEL:-seg10k_final}
FT_LABEL=${FT_LABEL:-seg10k step 20000}
source tools/slurm/lib_env.sh
trap _mg35_release_env EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MG35_T5_OFFLOAD=1

if [ "${STEP:-rollout}" = grid ]; then
  for d in "$IN"/*/; do
    EP=$(basename "$d")
    "$PY" tools/make_grid_video.py --out "$R/grid_gt_base_distilled_${FT_MODEL}_$EP.mp4" \
        --panel 640x352 --fps 24 --frames 600 --cols 2 \
        --video "Ground truth=$IN/$EP/gt.mp4" \
        --video "Base (released)=$R/base/$EP/result_600f_24fps.mp4" \
        --video "Distilled (released)=$R/distilled/$EP/result_600f_24fps.mp4" \
        --video "$FT_LABEL=$R/$FT_MODEL/$EP/result_600f_24fps.mp4"
  done
  exit 0
fi

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "[base] $IN -> $R/base"
"$PY" tools/rollout_eval_set.py --eval-inputs "$IN" --out "$R/base" \
    --ckpt checkpoints/first-person.safetensors --work ".cache/rollout_${SET}_base" \
    -- --height 352 --width 640

for d in "$IN"/*/; do
  EP=$(basename "$d"); DST=$R/distilled/$EP
  [ -s "$DST/result_600f_24fps.mp4" ] && { echo "[distilled] skip $EP"; continue; }
  mkdir -p "$DST"
  "$PY" - "$d/camera.npz" "$DST/camera_padded.npz" "$BLOCKS" <<'EOF'
import sys, numpy as np
src, dst, blocks = sys.argv[1], sys.argv[2], int(sys.argv[3])
z = np.load(src)
e, k = z["extrinsics_c2w"], z["intrinsics"]
need = 1 + 84 * blocks
if len(e) < need:
    pad = need - len(e)
    e = np.concatenate([e, np.repeat(e[-1:], pad, 0)])
    k = np.concatenate([k, np.repeat(k[-1:], pad, 0)])
np.savez(dst, extrinsics_c2w=e, intrinsics=k)
print(f"[distilled] camera {len(z['extrinsics_c2w'])} -> {len(e)} poses")
EOF
  "$PY" infer_distilled.py --config "$CONFIG" \
      --checkpoint checkpoints/distilled-first-person.safetensors \
      --image "$d/input.png" --camera "$DST/camera_padded.npz" \
      --prompt-file "$d/prompt.txt" --output "$DST/result.mp4"
  N_GT=$("$PY" -c "import cv2,sys; print(int(cv2.VideoCapture(sys.argv[1]).get(7)))" "$d/gt.mp4")
  "$PY" tools/export_episode_video.py --src "$DST/result.mp4" --frames "$N_GT" --size 640x360
done
echo "[base-distilled] done -> $R/{base,distilled}"
