#!/bin/bash
# Build the Python environment every script uses, and pack it for the Slurm jobs.
#
#   bash tools/build_env.sh          # -> /tmp/mg35_env, packed to .cache/env/mg35_env.tar
#
# The environment is a uv-managed Python 3.10 plus a virtualenv with the exact package
# versions of requirements-lock.txt. Its paths are absolute, so it must live at
# /tmp/mg35_env: tools/slurm/lib_env.sh unpacks the tar there on each compute node
# (node-local disk, and ~42k files that would not fit a scratch file quota).
# On a single machine you can skip the tar and run $ENV_DIR/venv/bin/python directly.
#
# Needs internet access (on TAMU HPRC compute nodes: module load WebProxy) and ~20 GB
# of free space in /tmp. Takes about 10-30 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_DIR=/tmp/mg35_env
OUT=${MG35_ENV_TAR:-.cache/env/mg35_env.tar}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/mg35_uv_cache}
export UV_PYTHON_INSTALL_DIR=$ENV_DIR/python

if ! command -v uv >/dev/null; then
  echo "[env] installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

rm -rf "$ENV_DIR"
mkdir -p "$ENV_DIR"
uv python install 3.10
uv venv --python 3.10 --managed-python "$ENV_DIR/venv"
PY=$ENV_DIR/venv/bin/python
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0 torchvision==0.25.0
uv pip install --python "$PY" -r requirements-lock.txt

"$PY" -c "import torch, torchvision, accelerate, transformers, peft, cv2, decord, imageio; \
print('[env] torch', torch.__version__, '| CUDA build', torch.version.cuda)"

mkdir -p "$(dirname "$OUT")"
tar -C /tmp -cf "$OUT" mg35_env
rm -rf "$UV_CACHE_DIR"
echo "[env] packed $ENV_DIR -> $OUT ($(du -h "$OUT" | cut -f1))"
