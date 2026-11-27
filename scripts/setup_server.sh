#!/usr/bin/env bash
# One-time environment setup on the NVIDIA GPU server.
#   bash scripts/setup_server.sh
# The environment is `uv sync --locked`: pyproject.toml + uv.lock pin everything, including
# torch 2.15.0+cu132 from the PyTorch CUDA index (see the comment in pyproject.toml).
# Afterwards run `python scripts/env_check.py` and log the output in the day's notebook entry.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: is this the GPU server?" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv not found: install it (https://docs.astral.sh/uv/)" >&2; exit 1; }
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

uv sync --locked
# shellcheck disable=SC1091
source .venv/bin/activate

# Optional extras, installed on top of the synced env. A later plain `uv sync` removes them again
# (use `uv sync --inexact` to keep them).
# flash-attn: SDPA works without it; building it needs nvcc and can take a while.
if [[ "${WITH_FLASH_ATTN:-0}" == "1" ]]; then
  uv pip install flash-attn --no-build-isolation
fi

# VLMEvalKit from source, only for E002 (pin the commit in third_party/README.md once E002 works).
if [[ "${WITH_VLMEVALKIT:-0}" == "1" ]]; then
  mkdir -p third_party/src
  [[ -d third_party/src/VLMEvalKit ]] || git clone https://github.com/open-compass/VLMEvalKit third_party/src/VLMEvalKit
  if [[ -n "${VLMEVALKIT_COMMIT:-}" ]]; then git -C third_party/src/VLMEvalKit checkout "$VLMEVALKIT_COMMIT"; fi
  uv pip install -e third_party/src/VLMEvalKit --no-deps
  echo "VLMEvalKit commit: $(git -C third_party/src/VLMEvalKit rev-parse --short HEAD)  <- record in third_party/README.md"
fi

python scripts/env_check.py
echo "Done. Activate with: source .venv/bin/activate"
