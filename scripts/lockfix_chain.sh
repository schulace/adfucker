#!/usr/bin/env bash
# Lock fix, end to end: builds the closed-loop binary (scripts/build_seg_variant.sh) and the shipped one,
# runs the cli tests, the over-masking diagnosis on the Tide ad (adds G_lockfix), and side-by-sides of the
# Tide and Coca-Cola ads (shipped vs the fixed closed-loop pipeline, SUFFIX _lockfix).
# Detached under the claudash relay (in_job_window).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
source scripts/_windows.sh
in_job_window lockfix "$@"
bash scripts/build_seg_variant.sh data/models/seg_closed_hr/segmenter.onnx data/bin/brandmask-e2e.exe
win_init
log "cli tests"
with_gpu_lock win_cargo test --release -p brandmask-cli 2>&1 | tr -d '\r' | grep -E "^test |test result|panicked"
BM_IN_WINDOW=1 bash scripts/diag_overmask.sh data/demo_inputs/tide__Sx-zwF0A4pc.mp4
cat data/runs/diag/summary.md
RIGHT_ARGS="--seg-threshold 0.3 --model data/models/stage2_closed_hr --max-classify 64 --top-segments 8" SUFFIX=_lockfix \
    BM_IN_WINDOW=1 bash scripts/e2e_demo.sh --skip-build tide=data/demo_inputs/tide__Sx-zwF0A4pc.mp4 coke=/c/Users/schulace/Desktop/test_video.webm
log "done"
