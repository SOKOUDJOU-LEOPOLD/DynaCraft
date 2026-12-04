#!/bin/bash
# Pack ultralytics and the packages it needs beyond mg35_env into one tar, so the
# scratch file quota takes one file. Also fetches the starting YOLO weights.
#
#   sbatch --account=<acct> tools/slurm/build_yolo_addon.slurm
#
# Jobs unpack .cache/env/yolo_addon.tar to /tmp/yolo_addon and add it to PYTHONPATH.
#SBATCH --job-name=mg35-yolo-addon
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load WebProxy
source tools/slurm/lib_env.sh

ADDON=/tmp/yolo_addon
rm -rf "$ADDON"
# --no-deps: torch, numpy and opencv must stay the ones in mg35_env
python3 -m pip install -q --no-deps --target "$ADDON" ultralytics ultralytics-thop polars \
    polars-runtime-32 matplotlib kiwisolver cycler pyparsing contourpy fonttools \
    python-dateutil seaborn lap
PYTHONPATH="$ADDON" "$PY" -c "import ultralytics; print('[addon] ultralytics', ultralytics.__version__)"
tar -C /tmp -cf .cache/env/yolo_addon.tar yolo_addon
ls -la .cache/env/yolo_addon.tar

mkdir -p checkpoints/yolo
curl -fsSL -o checkpoints/yolo/yolo11n-seg.pt \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt
ls -la checkpoints/yolo/yolo11n-seg.pt
rm -rf "$ADDON"
