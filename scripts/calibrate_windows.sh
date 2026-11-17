#!/usr/bin/env bash
# Fits the keypoint/shape score calibration (brandmask calibrate-scores) natively on Windows.
#
#   1. synth calibration clips at 2560x1440 (resumable; never the eval clips in data/synth/bench)
#        data/synth/calib_fg    library logos on real footage (data/footage/frames)
#        data/synth/calib_proc  library logos on procedural backgrounds
#   2. syncs sources, library, clips (+ proposal model) to Windows and runs calibrate-scores
#   3. copies the calibration JSON back
#
# Runs in tmux window "calibrate".
# Usage: scripts/calibrate_windows.sh [--proposal MODEL.json] [--every N] [--out FILE] [--gpu SUBSTR] [--library DIR] [--clips-fg N] [--clips-proc N] [--dest WSLPATH]
# Log: logs/calibrate.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window calibrate "$@"

library=data/library_bench; proposal=""; every=2; out=data/models/score_calibration.json; gpu=geforce; dest=""; clips_fg=12; clips_proc=6
while [[ $# -gt 0 ]]; do
    case "$1" in
        --library) library="$2"; shift 2 ;;
        --proposal) proposal="$2"; shift 2 ;;
        --every) every="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --dest) dest="$2"; shift 2 ;;
        --clips-fg) clips_fg="$2"; shift 2 ;;
        --clips-proc) clips_proc="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

log "calibrate: library=$library proposal=${proposal:-none} every=$every out=$out gpu=$gpu"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask
log "synth -> data/synth/calib_fg, data/synth/calib_proc"
"$bm" synth --library "$library" --out data/synth/calib_fg --backgrounds data/footage/frames --clips "$clips_fg" --frames 8 --seed 404 2>&1 | tail -n 1 | tee -a "$LOG"
"$bm" synth --library "$library" --out data/synth/calib_proc --clips "$clips_proc" --frames 8 --seed 505 2>&1 | tail -n 1 | tee -a "$LOG"

win_init "$dest"
log "sync sources, library, clips"
win_sync_sources
win_sync_data "$library" data/synth/calib_fg data/synth/calib_proc
args=()
if [[ -n "$proposal" ]]; then
    mkdir -p "$WIN_DEST/$(dirname "$proposal")"
    rsync -a "$proposal" "$WIN_DEST/$proposal"
    args=(--proposal "$proposal")
fi
win_wait_msvc
log "calibrate-scores (on Windows)"
WGPU_ADAPTER_NAME="$gpu" win_cargo run --release -q -p brandmask-cli -- calibrate-scores --library "$library" --gt data/synth/calib_fg data/synth/calib_proc --out "$out" --every "$every" "${args[@]}" 2>&1 | tr -d '\r' | tee -a "$LOG"
mkdir -p "$(dirname "$out")"
cp "$WIN_DEST/$out" "$out"
log "done: $out"
