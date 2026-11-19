#!/usr/bin/env bash
# Reference outputs for checking GPU kernel changes: run2 (masks, filled frames, crops /
# classification via detections + segments), segment (net maps + upsampled masks) and synth
# (ground-truth masks), all deterministic. Compare two recordings with scripts/golden_compare.py.
# Usage: scripts/golden.sh NAME [BINARY (default target/release/brandmask.exe)]
#   -> data/runs/golden-NAME/, log logs/golden-NAME.log. Holds the GPU lock per command.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
name=$1
bm=${2:-target/release/brandmask.exe}
out=data/runs/golden-$name
LOG=logs/golden-$name.log
rm -rf "$out"
mkdir -p "$out"
: > "$LOG"
run() {
    log "$*"
    with_gpu_lock "$bm" "$@" >> "$LOG" 2>&1 || { log "FAILED: $*"; exit 1; }
}
run run2 --input data/synth/demo_long --out "$out/run2-demo_long" --masks-only --force
run run2 --input data/synth/eval2_fg --out "$out/run2-eval2_fg" --masks-only --force
run run2 --input data/synth/demo_long/clip_0002/frames --out "$out/run2-frames" --force
run segment --input data/synth/eval2_fg --out "$out/segment-eval2_fg" --maps --max-clips 4
run synth --library data/library_bench --out "$out/synth" --clips 2 --frames 4 --seed 77 --width 1280 --height 720 --distractors 8 --distractors-max 2
log "done: $out ($(du -sh "$out" | cut -f1))"
