#!/bin/bash
# Download a whole (gated) Hugging Face repo of loose files on a compute node.
#
#   sbatch --account=<acct> tools/slurm/download_hf_repo.slurm <owner/name> <dest_dir> [repo_type]
#   e.g. Subarna2026/seg10k data/seg10k dataset
#
# Files are fetched with curl (huggingface_hub's local-dir mode writes ~3 extra
# metadata entries per file, which can exhaust the file quota). Each file is
# written as .part and renamed when complete; re-submitting skips files whose
# size already matches. Reads the token from $HF_HOME/token (or
# ~/.cache/huggingface/token); it is never printed.
#SBATCH --job-name=hf-download-repo
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"

REPO=${1:?repo, e.g. Subarna2026/seg10k}
DEST=${2:?destination directory}
TYPE=${3:-dataset}
PREFIX=$([ "$TYPE" = model ] && echo "" || echo "${TYPE}s/")

module load WebProxy 2>/dev/null || true   # compute nodes have no direct internet
TOKEN_FILE="${HF_HOME:-$HOME/.cache/huggingface}/token"
[ -s "$TOKEN_FILE" ] || TOKEN_FILE="$HOME/.cache/huggingface/token"
[ -s "$TOKEN_FILE" ] || { echo "no Hugging Face token found"; exit 1; }
export TOKEN_FILE DEST URL_BASE="https://huggingface.co/${PREFIX}${REPO}/resolve/main"

files_used() { showquota 2>/dev/null | grep -F "/scratch/user/$USER " | head -1 | awk '{print $4}' || true; }
echo "[download] $TYPE $REPO -> $DEST; files used $(files_used)"

# "<size> <path>" for every file still missing or with the wrong size
mkdir -p "$DEST"
LIST=$(mktemp)
curl -fsSL -H "Authorization: Bearer $(cat "$TOKEN_FILE")" \
    "https://huggingface.co/api/${PREFIX}${REPO}?blobs=true" |
  python3 -c '
import json, os, sys
dest = sys.argv[1]
for s in json.load(sys.stdin)["siblings"]:
    p = os.path.join(dest, s["rfilename"])
    if not (os.path.isfile(p) and os.path.getsize(p) == s.get("size")):
        print(s["rfilename"])' "$DEST" > "$LIST"
echo "[download] $(wc -l < "$LIST") files to fetch"

fetch() {
  mkdir -p "$DEST/$(dirname "$1")"
  curl -fsSL --retry 10 --retry-delay 10 --retry-all-errors \
      -H "Authorization: Bearer $(cat "$TOKEN_FILE")" \
      -o "$DEST/$1.part" "$URL_BASE/$1" \
    && mv "$DEST/$1.part" "$DEST/$1" || echo "FAILED $1"
}
export -f fetch
xargs -a "$LIST" -P 8 -I{} bash -c 'fetch "$@"' _ {}
rm -f "$LIST"
echo "[download] done: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1); files used $(files_used)"
