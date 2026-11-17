#!/usr/bin/env bash
# run -> eval on existing synthetic clips, natively on Windows (DX12) from WSL, on one GPU.
# Copies the report (metrics.md/json + frame|mask|correct-mask previews) back to reports/<name>/.
#
# Resumable: `brandmask run` skips clips it already finished in data/runs/<name> (on the
# Windows side), so re-running the same command continues where it stopped.
# Runs in tmux window "eval-win-<name>".
#
# Usage: scripts/eval_windows.sh NAME [--library DIR] [--synth DIR] [--gpu SUBSTR] [--keyframe-every N] [--proposal MODEL.json] [--scores CAL.json] [--min-confidence P] [--work-side N] [--set key=value]... [--serial] [--dest WSLPATH]
#   --library  built library (default data/library_bench)
#   --synth    synth clips with ground truth (default data/synth/bench)
#   --gpu      adapter name substring, WGPU_ADAPTER_NAME (default geforce)
#   --proposal branding-region proposal model gating the matchers (default: none)
#   --scores   score calibration (calibrate-scores); --min-confidence drops less likely detections
#   --work-side detect + track at this longest side (masks stay full resolution)
#   --serial   run all stages on one thread (default: pipelined; identical output)
# Log: logs/eval-win-<name>.log
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?usage: scripts/eval_windows.sh NAME [options]}"
shift
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window "eval-win-$name" "$name" "$@"

library=data/library_bench; synth=data/synth/bench; gpu=geforce; keyframe_every=5; dest=""; proposal=""; scores=""; min_conf=0.3; prop_work=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --library) library="$2"; shift 2 ;;
        --synth) synth="$2"; shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --keyframe-every) keyframe_every="$2"; shift 2 ;;
        --dest) dest="$2"; shift 2 ;;
        --proposal) proposal="$2"; shift 2 ;;
        --scores) scores="$2"; shift 2 ;;
        --min-confidence) min_conf="$2"; shift 2 ;;
        --work-side) prop_work+=(--work-side "$2"); shift 2 ;;
        --set) prop_work+=(--set "$2"); shift 2 ;;
        --serial) prop_work+=(--serial); shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
run="data/runs/$name"; report="reports/$name"

win_init "$dest"
log "eval_windows '$name': library=$library synth=$synth gpu=$gpu keyframe_every=$keyframe_every proposal=${proposal:-none} scores=${scores:-none} min_confidence=$min_conf dest=$WIN_DEST"
[[ -f "$library/library.json" ]] || { log "no library at $library"; exit 1; }
log "sync sources, library, clips"
win_sync_sources
win_sync_data "$library" "$synth"
prop_args=("${prop_work[@]}")
if [[ -n "$proposal" ]]; then
    mkdir -p "$WIN_DEST/$(dirname "$proposal")"
    rsync -a "$proposal" "$WIN_DEST/$proposal"
    prop_args+=(--proposal "$proposal")
fi
if [[ -n "$scores" ]]; then
    mkdir -p "$WIN_DEST/$(dirname "$scores")"
    rsync -a "$scores" "$WIN_DEST/$scores"
    prop_args+=(--scores "$scores" --min-confidence "$min_conf")
fi
win_wait_msvc
win_cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"

log "run -> $run (on Windows)"
WGPU_ADAPTER_NAME="$gpu" win_cargo run --release -q -p brandmask-cli -- run --library "$library" --input "$synth" --out "$run" --masks-only --keyframe-every "$keyframe_every" "${prop_args[@]}" 2>&1 | tee -a "$LOG"
log "eval -> $report"
win_cargo run --release -q -p brandmask-cli -- eval --gt "$synth" --pred "$run" --out "$report" 2>&1 | tee -a "$LOG"
mkdir -p "$report"
rsync -a "$WIN_DEST/$report/" "$report/"
log "done. metrics: $report/metrics.md  previews: $report/previews/"
