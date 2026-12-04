#!/bin/bash
# Train the YOLO segmentation model that filters creatures, the held block and the
# HUD out of memory during generation (--validation_dynamic_object_filter).
#
#   sbatch --account=<acct> tools/slurm/train_yolo_seg.slurm
#
# Trains on seg10k train episodes outside seen200 and validates on eval2, whose
# creature list differs. The dataset is built on node-local /tmp.
# Env overrides: TRAIN_EPISODES (300), VAL_EPISODES (100), EPOCHS (30).
#SBATCH --job-name=mg35-yolo-seg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source tools/slurm/lib_env.sh
tar -C /tmp -xf .cache/env/yolo_addon.tar
export PYTHONPATH=/tmp/yolo_addon YOLO_OFFLINE=true
DATA=/tmp/seg10k_yolo_$SLURM_JOB_ID
OUT=$PWD/outputs/yolo_seg
RAW=data/seg10k

"$PY" tools/seg_to_yolo_dataset.py --raw "$RAW/train/raw/OpenWorldCreative-v0" --seg data/HUDseg/train \
    --out "$DATA" --name train --episodes "${TRAIN_EPISODES:-300}" \
    --exclude-sha splits/seg10k_seen200_ids.txt
"$PY" tools/seg_to_yolo_dataset.py --raw "$RAW/eval2/raw/OpenWorldCreative-v0" --seg data/HUDseg/eval2 \
    --out "$DATA" --name val --episodes "${VAL_EPISODES:-100}"
cat > "$DATA/data.yaml" <<E
path: $DATA
train: images/train
val: images/val
names: {0: creature, 1: wielded_item, 2: hud}
E

"$PY" - "$DATA/data.yaml" "$OUT" "${EPOCHS:-30}" <<'E'
import sys
from ultralytics import YOLO

data, out, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3])
model = YOLO("checkpoints/yolo/yolo11n-seg.pt")
model.train(data=data, epochs=epochs, imgsz=640, batch=32, device=0, workers=7,
            project=out, name="seg10k", exist_ok=True, plots=False, amp=True)
metrics = YOLO(f"{out}/seg10k/weights/best.pt").val(data=data, imgsz=640, device=0, plots=False)
print("[yolo] mask mAP50", round(float(metrics.seg.map50), 4), "mAP50-95", round(float(metrics.seg.map), 4))
print("[yolo] per class mask mAP50-95", dict(zip(metrics.names.values(), metrics.seg.maps.round(4).tolist())))
E
rm -rf "$DATA"
