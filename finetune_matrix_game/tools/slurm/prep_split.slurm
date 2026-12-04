#!/bin/bash
# Convert recorded episodes into training scenes (CPU only; depth comes afterwards
# from depth_da3_array.slurm). Two modes:
#
#   # hudnav-20k: one split listed in its splits.json
#   sbatch --account=<acct> tools/slurm/prep_split.slurm <split> <out root> [first N]
#   e.g. eval 16 -> data/hudnav20k_mg/val16 ; train -> data/hudnav20k_mg/train
#
#   # DynaCraft (or any folder of episodes): set SRC and leave SPLITS empty
#   SRC=data/dynacraft/train/raw/OpenWorldCreative-v0 SPLITS= \
#     sbatch --account=<acct> tools/slurm/prep_split.slurm all data/dynacraft_mg/train
#
#   # parallel: NUM_SHARDS=8 sbatch --array=0-7 ... prep_split.slurm <split> <out>
#
# On clusters with `showquota` (TAMU HPRC), stops before writing anything if the
# scratch file quota lacks room for ~13 entries per episode (scenes now + depth later).
#SBATCH --job-name=mg35-prep
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source tools/slurm/lib_env.sh

SPLIT=${1:?split: train | eval (hudnav-20k) or any label (folder mode)}
OUT=${2:?output root}
FIRST=${3:-}
SRC=${SRC:-data/hudnav-20k/OpenWorldCreativeHud-v0}
SPLITS=${SPLITS-data/hudnav-20k/motworld-hudnav-20k.splits.json}
NUM_SHARDS=${NUM_SHARDS:-1}
SHARD=${SLURM_ARRAY_TASK_ID:-0}

if [ -n "$SPLITS" ]; then
  N=$("$PY" -c "import json,sys; e=[x for x in json.load(open(sys.argv[1]))['episodes'] if x['split']==sys.argv[2]]; \
n=len(e) if not sys.argv[3] else min(len(e), int(sys.argv[3])); print(n)" "$SPLITS" "$SPLIT" "$FIRST")
  SRC_ARGS=(--splits "$SPLITS" --split "$SPLIT")
  [ -n "$FIRST" ] && SRC_ARGS+=(--first "$FIRST")
else
  N=$(find -L "$SRC" -name rgb.mp4 | wc -l)
  [ -n "$FIRST" ] && N=$(( FIRST < N ? FIRST : N ))
  SRC_ARGS=()
  [ -n "$FIRST" ] && SRC_ARGS+=(--limit "$FIRST")
fi
DONE=$( (ls "$OUT/scenes" 2>/dev/null || true) | wc -l)
echo "[prep] $SRC ($SPLIT): $N episodes ($DONE converted), shard $SHARD/$NUM_SHARDS"

# quota guard: room for every not-yet-converted episode (~13 entries each incl.
# later depth), so concurrent shards cannot overshoot
QLINE=$(showquota 2>/dev/null | grep -F "/scratch/user/$USER" || true)
if [ -n "$QLINE" ]; then
  read -r _ _ _ USED_F LIM_F <<<"$QLINE"
  NEED=$(( (N - DONE) * 13 + 5000 ))
  echo "[prep] files used $USED_F of $LIM_F, remaining need ~$NEED"
  if [ $(( USED_F + NEED )) -gt "$LIM_F" ]; then
    echo "[prep] ABORT: not enough file quota; nothing written"; exit 2
  fi
fi

"$PY" tools/craftium_to_matrixgame.py --src "$SRC" "${SRC_ARGS[@]}" --out "$OUT" \
    --num-shards "$NUM_SHARDS" --shard-id "$SHARD" | tail -3
