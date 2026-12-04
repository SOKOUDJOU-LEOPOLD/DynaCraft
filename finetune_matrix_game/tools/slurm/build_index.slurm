#!/bin/bash
# Build the sqlite training index for one or more converted roots on a CPU node.
#
#   sbatch --account=<acct> tools/slurm/build_index.slurm <root> [<root> ...]
#   e.g. data/seg10k_mg/train data/seg10k_mg/seen200 data/seg10k_mg/unseen200
#
# Each <root> holds scenes/ and captions/; writes <root>/index.sqlite
# (an existing index is rebuilt). Every scene should have depth (_DONE) first.
#SBATCH --job-name=mg35-index
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ $# -gt 0 ] || { echo "usage: build_index.slurm <root> [<root> ...]"; exit 1; }
source tools/slurm/lib_env.sh

for root in "$@"; do
  n=$(ls "$root/scenes" | wc -l)
  done_n=$(find -L "$root/scenes" -maxdepth 2 -name _DONE | wc -l)
  echo "[index] $root: $n scenes, $done_n with depth"
  rm -f "$root/index.sqlite"
  "$PY" -m diffsynth.core.data.build_da3_video_index \
      --camera_params_path "$root/scenes" --prompt_path "$root/captions" \
      --output_path "$root/index.sqlite" --min_frame_count 200 \
      --workers "$SLURM_CPUS_PER_TASK" --quiet
  "$PY" -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); \
print('[index] kept', c.execute('select count(*) from records where scan_error is null').fetchone()[0], \
'rejected', c.execute('select count(*) from records where scan_error is not null').fetchone()[0])" "$root/index.sqlite"
done
