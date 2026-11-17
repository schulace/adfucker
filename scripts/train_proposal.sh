#!/usr/bin/env bash
# Trains the branding-region proposal model (ml/train_proposal.py) on the Windows GPU.
#
#   1. synth training/validation clips at 1280x720 (resumable: finished clips are skipped)
#        data/synth/prop_train_fg    library logos on real footage (data/footage/frames)
#        data/synth/prop_train_proc  library logos on procedural backgrounds
#        data/synth/prop_val_fg      held-out seed, real footage
#   2. train with the Windows venv (scripts/setup_ml_windows.sh), one model per --factors entry
#        weights: data/models/proposal_f<F><TAG>.json   cache: %USERPROFILE%\brandmask-ml\cache
#      --cues adds the logo-cue planes: `brandmask cue-maps` writes clip/cues/*.png first.
#
# Runs in tmux window "train-proposal".
# Usage: scripts/train_proposal.sh [--factors "8 16 32"] [--epochs N] [--clips-fg N] [--clips-proc N] [--blur S] [--cues] [--tag SUFFIX] [--batch N]
# Log: logs/train-proposal.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window train-proposal "$@"

factors="8 16 32"; epochs=40; clips_fg=280; clips_proc=120; blur=0; cues=0; tag=""; batch=32
while [[ $# -gt 0 ]]; do
    case "$1" in
        --factors) factors="$2"; shift 2 ;;
        --epochs) epochs="$2"; shift 2 ;;
        --clips-fg) clips_fg="$2"; shift 2 ;;
        --clips-proc) clips_proc="$2"; shift 2 ;;
        --blur) blur="$2"; shift 2 ;;
        --cues) cues=1; shift ;;
        --tag) tag="$2"; shift 2 ;;
        --batch) batch="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

lib=data/library_bench
[[ -f "$lib/library.json" ]] || { log "no library at $lib"; exit 1; }
ls data/footage/frames/*/DONE >/dev/null 2>&1 || { log "no footage in data/footage/frames (run scripts/fetch_test_footage.sh)"; exit 1; }
win_init
venv_py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
[[ -x "$venv_py" ]] || { log "no venv at $venv_py (run scripts/setup_ml_windows.sh)"; exit 1; }

log "train proposal: factors [$factors] epochs $epochs, synth fg $clips_fg + proc $clips_proc clips, blur $blur"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask
synth() {
    local out="$1"; shift
    # Skip when every requested clip is finished (synth would load the whole library just to
    # skip them).
    local want; want=$(sed -n 's/.*--clips \([0-9]*\).*/\1/p' <<<"$*")
    local have; have=$(ls "$out"/clip_*/DONE 2>/dev/null | wc -l)
    if [[ -n "$want" && "$have" -ge "$want" ]]; then log "synth -> $out: all $want clips done"; return; fi
    log "synth -> $out"
    "$bm" synth --library "$lib" --out "$out" --width 1280 --height 720 "$@" 2>&1 | tail -n 1 | tee -a "$LOG"
}
synth data/synth/prop_train_fg --backgrounds data/footage/frames --clips "$clips_fg" --frames 6 --seed 101
synth data/synth/prop_train_proc --clips "$clips_proc" --frames 6 --seed 202
synth data/synth/prop_val_fg --backgrounds data/footage/frames --clips 40 --frames 4 --seed 303

cue_args=()
if [[ $cues == 1 ]]; then
    log "cue maps (GPU kernel) -> clip/cues/"
    "$bm" cue-maps data/synth/prop_train_fg data/synth/prop_train_proc data/synth/prop_val_fg 2>&1 | tail -n 2 | tee -a "$LOG"
    cue_args=(--cues)
fi

until "$venv_py" -c "import torch, numpy, PIL" >/dev/null 2>&1; do
    log "waiting for torch/numpy/pillow in the venv (scripts/setup_ml_windows.sh)"; sleep 60
done

mkdir -p data/models
w() { wslpath -w "$1"; }
for f in $factors; do
    log "train factor $f -> data/models/proposal_f$f$tag.json"
    "$venv_py" "$(w ml/train_proposal.py)" \
        --train "$(w data/synth/prop_train_fg)" "$(w data/synth/prop_train_proc)" \
        --val "$(w data/synth/prop_val_fg)" \
        --factor "$f" --blur "$blur" --epochs "$epochs" --batch "$batch" \
        --cache "$(w "$WIN_HOME/brandmask-ml/cache")" --out "$(w "data/models/proposal_f$f$tag.json")" "${cue_args[@]}" 2>&1 | tr -d '\r' | tee -a "$LOG"
done
log "done: data/models/proposal_f*.json"
