#!/usr/bin/env bash
# The Python environment for training (PyTorch + CUDA on the RTX GPU): ml/pyproject.toml with the
# train extra, synced by uv into brandmask-ml/venv (gitignored). Inference never uses Python.
# Evaluation scripts need no setup: scripts/py installs the default dependencies on first use.
# Usage: scripts/setup_ml.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT="$(cygpath -w "$PWD/brandmask-ml/venv")"
uv sync --project ml --extra train
scripts/py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
