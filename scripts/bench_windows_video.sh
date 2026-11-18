#!/usr/bin/env bash
# Per-frame timing of the keyframe pipeline (brandmask run) and the two-stage pipeline
# (brandmask run2) on one video, natively on Windows (RTX 3080 Ti, DX12). Masks only (no
# frame writes), so the numbers are decode + pipeline. Holds logs/gpu.lock for the whole run
# (other tmux windows' WSL jobs are paused meanwhile: scripts/_bench_quiet.sh).
# Results: data/runs/<tag>-run and <tag>-run2 (timing.json, masks, detections.jsonl) copied
# back from the Windows dest; summary in logs/bench-video-<tag>.log.
# Usage: scripts/bench_windows_video.sh [--video data/synth/bench30s/bench30s.y4m (Y4M or PNG dir: no ffmpeg on Windows)] [--tag bench30s]
#        [--dest /mnt/c/Users/schulace/brandmask-video] [--gpu geforce] [--modes "run run2"]
set -euo pipefail
cd "$(dirname "$0")/.."
video=data/synth/bench30s/bench30s.y4m; tag=bench30s; dest=/mnt/c/Users/schulace/brandmask-video; gpu=geforce; modes="run run2"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --video) video="$2"; shift 2 ;;
        --tag) tag="$2"; shift 2 ;;
        --dest) dest="$2"; shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --modes) modes="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
LOG=logs/bench-video-$tag.log
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
source scripts/_windows.sh
win_init "$dest"
log "sync sources + data -> $dest"
win_sync_sources
win_sync_data data/library_bench data/models data/brands.csv data/brand_groups.toml
mkdir -p "$WIN_DEST/$(dirname "$video")"
rsync -aL "$video" "$WIN_DEST/$video"
win_wait_msvc
win_dxc release
log "build"
win_cargo build --release -q -p brandmask-cli 2>&1 | tr -d '\r' | tail -n 3 | tee -a "$LOG"
for mode in $modes; do
    out="data/runs/$tag-$mode"
    rm -rf "$WIN_DEST/$out"
    if [[ $mode == run ]]; then
        args=(run --library data/library_bench --proposal data/models/proposal_f8.json --scores data/models/score_calibration.json --keyframe-every 5)
    else
        args=(run2)
    fi
    log "$mode: waiting for gpu.lock"
    flock /home/schulace/prog/adfucker/logs/gpu.lock bash -c "
        source scripts/_windows.sh; source scripts/_bench_quiet.sh; LOG='$LOG'; log() { :; }; win_init '$dest'
        quiet_begin
        WGPU_ADAPTER_NAME='$gpu' win_cargo run --release -q -p brandmask-cli -- ${args[*]} --input '$video' --out '$out' --masks-only --force" 2>&1 | tr -d '\r' | grep -v "^ *Compiling" | tee -a "$LOG"
    rm -rf "$out"
    mkdir -p "$(dirname "$out")"
    rsync -a "$WIN_DEST/$out/" "$out/"
    t="$out/$(basename "$video" .mp4)/timing.json"
    [[ -f $t ]] || t="$out/timing.json"
    log "$mode: $(python3 -c "
import json, statistics as st, sys
j = json.load(open(sys.argv[1])); p = sorted(j['per_frame_ms']); n = len(p)
print(f\"{j['frames']} frames, mean {st.mean(p):.1f} ms, median {p[n // 2]:.1f}, p90 {p[int(n * 0.9)]:.1f}, p99 {p[int(n * 0.99)]:.1f}, max {p[-1]:.1f}; wall incl. load {j['total_ms'] / j['frames']:.1f} ms/frame\")
" "$t")"
done
log "done"
