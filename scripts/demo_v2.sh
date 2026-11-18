#!/usr/bin/env bash
# Demo video v2: run2 with the default (closed-loop) stage-2 model on data/synth/demo_long,
# frames written, then scripts/demo_compare.sh against the keypoint pipeline (data/runs/demo-old).
# Real GPU (WSL GL), under logs/gpu.lock. Output /home/schulace/prog/adfucker/reports/demo/before_after_v2.mp4.
# Window brandmask:demo-v2, log logs/demo-v2.log.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=logs/demo-v2.log
gpu_env=(env WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA)
echo "[$(date '+%F %T')] run2 demo_long: waiting for the GPU lock" | tee -a "$LOG"
flock /home/schulace/prog/adfucker/logs/gpu.lock "${gpu_env[@]}" target/release/brandmask run2 --input data/synth/demo_long --out data/runs/demo-v2 --force 2>&1 | tee -a "$LOG"
old=/home/schulace/prog/adfucker/data/runs/demo-old
[[ -d $old ]] || old=data/runs/demo-old
scripts/demo_compare.sh data/synth/demo_long "$old" data/runs/demo-v2 /home/schulace/prog/adfucker/reports/demo/before_after_v2.mp4 "before: keypoint pipeline" "after: run2, closed-loop stage 2" 2>&1 | tail -n 3 | tee -a "$LOG"
echo "[$(date '+%F %T')] done" | tee -a "$LOG"
