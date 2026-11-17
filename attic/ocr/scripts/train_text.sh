#!/usr/bin/env bash
# Trains the text branch (ml/train_text.py) on the Windows GPU: the text-region map net (det)
# and the CTC line recogniser (rec), in parallel. Training data is rendered on the fly
# (Windows fonts + library wordmark logos on data/footage/frames), so no synth clips are
# needed. Inputs are mirrored to a Windows-local folder first (reading PNGs over
# \\wsl.localhost is slow).
#
# Weights: data/models/text_det.json, data/models/text_rec.json
# Runs in tmux window "train-text".
# Data generation: ml/text_data.py (numpy + PIL pool workers); nets: ml/train_text_nets.py.
# Usage: scripts/train_text.sh [--det-steps N] [--rec-steps N] [--only det|rec]
# Log: logs/train-text.log (per net: logs/train-text-det.log, logs/train-text-rec.log)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window train-text "$@"

det_steps=5000; rec_steps=5000; only=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --det-steps) det_steps="$2"; shift 2 ;;
        --rec-steps) rec_steps="$2"; shift 2 ;;
        --only) only="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

lib=data/library_bench
[[ -f "$lib/library.json" ]] || { log "no library at $lib"; exit 1; }
ls data/footage/frames/*/DONE >/dev/null 2>&1 || { log "no footage in data/footage/frames (run scripts/fetch_test_footage.sh)"; exit 1; }
win_init
venv_py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
[[ -x "$venv_py" ]] || { log "no venv at $venv_py (run scripts/setup_ml_windows.sh)"; exit 1; }

data="$WIN_HOME/brandmask-ml/text-data"
log "mirror ml/, footage frames and library logos to $data"
mkdir -p "$data"
rsync -a --delete ml/ "$data/ml/"
rsync -a --delete data/footage/frames/ "$data/footage/"
rsync -a --delete --include='*/' --include='rgba.png' --include='info.json' --exclude='*' "$lib/" "$data/library/"

mkdir -p data/models
w() { wslpath -w "$1"; }
train() {
    local what="$1" steps="$2" workers="$3"
    log "train $what: $steps steps, $workers workers -> data/models/text_$what.json (log logs/train-text-$what.log)"
    "$venv_py" "$(w "$data/ml/train_text.py")" --what "$what" --steps "$steps" --workers "$workers" \
        --footage "$(w "$data/footage")" --library "$(w "$data/library")" --fonts 'C:\Windows\Fonts' \
        --out "$(w "data/models/text_$what.json")" 2>&1 | sed -u 's/\r$//' > "logs/train-text-$what.log"
    log "$what finished: $(tail -n 1 "logs/train-text-$what.log")"
}
pids=()
[[ "$only" == "" || "$only" == "det" ]] && { train det "$det_steps" 6 & pids+=($!); }
[[ "$only" == "" || "$only" == "rec" ]] && { train rec "$rec_steps" 7 & pids+=($!); }
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[[ $fail == 0 ]] || { log "FAILED (see logs/train-text-*.log)"; exit 1; }
log "done: data/models/text_det.json data/models/text_rec.json"
