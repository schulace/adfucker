#!/usr/bin/env bash
# Stage-1 segmenter speed, natively on Windows (DX12): GPU tests of brandmask-segment, then the
# criterion bench crates/segment/benches/seg_bench.rs, holding the shared GPU lock
# (logs/gpu.lock) for the whole run. Separate Windows dest (default %USERPROFILE%\brandmask-s1;
# never the default brandmask-bench).
#
# Usage: scripts/seg_bench_windows.sh [--dest WSLPATH] [--gpu NAME] [--tag T] [--only REGEX]
#   --gpu  WGPU_ADAPTER_NAME substring (default geforce)
# Runs in tmux window s1-bench; log logs/s1-bench.log (bench output logs/s1-bench-<tag>.out).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window s1-bench "$@"

dest=""; gpu=geforce; tag=nvidia; only=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) dest="$2"; shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --tag) tag="$2"; shift 2 ;;
        --only) only="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
win_init
[[ -n "$dest" ]] || dest="$WIN_HOME/brandmask-s1"
win_init "$dest"
out="logs/s1-bench-$tag.out"
log "segmenter bench: dest=$WIN_DEST gpu=$gpu tag=$tag"
win_sync_sources
win_sync_data data/synth/bench/clip_0000
win_wait_msvc
log "build tests + bench (release)"
win_cargo test --release -p brandmask-segment --no-run 2>&1 | tail -n 3 | tee -a "$LOG"
win_cargo bench -p brandmask-segment --bench seg_bench --no-run 2>&1 | tail -n 3 | tee -a "$LOG"
log "waiting for the GPU lock"
: > "$out"
flock /home/schulace/prog/adfucker/logs/gpu.lock bash -c '
    source scripts/_tmux.sh; source scripts/_windows.sh; LOG="$1"; WIN_DEST="$2"; CARGO_EXE="$3"; gpu="$4"; out="$5"; only="$6"; tag="$7"
    log "GPU lock held"
    WGPU_ADAPTER_NAME="$gpu" win_cargo test --release -p brandmask-segment 2>&1 | tee -a "$out" | grep -E "^(test result|failures|test .* FAILED)" | tee -a "$LOG" || log "tests FAILED (see $out)"
    filter=(); [[ -n "$only" ]] && filter=("$only")
    WGPU_ADAPTER_NAME="$gpu" win_cargo bench -p brandmask-segment --bench seg_bench -- "${filter[@]}" --save-baseline "$tag" 2>&1 | tee -a "$out" || log "bench FAILED (see $out)"
' _ "$LOG" "$WIN_DEST" "$CARGO_EXE" "$gpu" "$out" "$only" "$tag"
log "GPU lock released"
grep -E "^seg_1440p|time:" "$out" | tee -a "$LOG" || true
log "done ($out)"
