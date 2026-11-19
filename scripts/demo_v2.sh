#!/usr/bin/env bash
# Demo video v2: run2 with the default (closed-loop) stage-2 model on data/synth/demo_long,
# frames written, then scripts/demo_compare.sh against the keypoint pipeline (data/runs/demo-old).
# Real GPU (DX12), under the GPU lock. Output $BM_ROOT/reports/demo/before_after_v2.mp4.
# Window brandmask:demo-v2, log logs/demo-v2.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
LOG=logs/demo-v2.log
echo "[$(date '+%F %T')] run2 demo_long: waiting for the GPU lock" | tee -a "$LOG"
with_gpu_lock target/release/brandmask run2 --input data/synth/demo_long --out data/runs/demo-v2 --force 2>&1 | tee -a "$LOG"
old=$BM_ROOT/data/runs/demo-old
[[ -d $old ]] || old=data/runs/demo-old
scripts/demo_compare.sh data/synth/demo_long "$old" data/runs/demo-v2 $BM_ROOT/reports/demo/before_after_v2.mp4 "before: keypoint pipeline" "after: run2, closed-loop stage 2" 2>&1 | tail -n 3 | tee -a "$LOG"
echo "[$(date '+%F %T')] done" | tee -a "$LOG"
