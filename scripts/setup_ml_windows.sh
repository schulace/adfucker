#!/usr/bin/env bash
# Creates the Windows-side Python venv used to train the branding-region proposal model
# (PyTorch + CUDA on the RTX GPU). Inference does not use Python: the trained weights run in
# our own WGSL kernels (crates/gpu).
#
# Venv: %USERPROFILE%\brandmask-ml\venv  (WSL: /mnt/c/Users/<you>/brandmask-ml/venv)
# Resumable: pip skips what is already installed. Runs in tmux window "setup-ml".
# Usage: scripts/setup_ml_windows.sh [--cuda cu124]
# Log: logs/setup-ml.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window setup-ml "$@"

cuda=cu124
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda) cuda="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

win_init
ml="$WIN_HOME/brandmask-ml"
py_win="$WIN_HOME/AppData/Local/Programs/Python/Python312/python.exe"
venv_py="$ml/venv/Scripts/python.exe"
mkdir -p "$ml"
log "ml venv: $ml/venv (torch index $cuda)"
if [[ ! -x "$venv_py" ]]; then
    log "create venv"
    (cd "$ml" && "$py_win" -m venv venv) 2>&1 | tee -a "$LOG"
fi
(cd "$ml" && "$venv_py" -m pip install --upgrade pip) 2>&1 | tail -n 1 | tee -a "$LOG"
log "install torch (large download)"
(cd "$ml" && "$venv_py" -m pip install torch --index-url "https://download.pytorch.org/whl/$cuda") 2>&1 | tail -n 2 | tee -a "$LOG"
(cd "$ml" && "$venv_py" -m pip install numpy pillow) 2>&1 | tail -n 1 | tee -a "$LOG"
(cd "$ml" && "$venv_py" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')") 2>&1 | tr -d '\r' | tee -a "$LOG"
log "done"
