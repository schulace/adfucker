#!/usr/bin/env bash
# End-to-end check of a stage-2 model: brandmask run2 (masks only, real GPU, under the GPU lock)
# on data/synth/demo_long and data/synth/eval2_fg, then brandmask eval and the demo breakdown
# (logs/demo_breakdown.py) of each run.
# Usage: scripts/cl_e2e.sh NAME MODEL_DIR [RUN2 ARGS...]
#   -> /home/schulace/prog/adfucker/data/runs/cl-NAME/<set>/ (+ <set>-eval/), window brandmask:cl-e2e,
#      log logs/cl-e2e.log. Resumable: run2 skips finished clips (DONE).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window cl-e2e "$@"
name="$1"; model="$2"; shift 2
bin="$PWD/target/release/brandmask"
runs=/home/schulace/prog/adfucker/data/runs/cl-$name
# BM_GPU_LOCK: another lock file, for accuracy-only runs next to a long GPU job (timings then meaningless).
lock=${BM_GPU_LOCK:-/home/schulace/prog/adfucker/logs/gpu.lock}
gpu_env=(env WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA)
# BM_SOFT=1: WSL's software adapter (llvmpipe; accuracy only, no GPU lock). WSL's real-GPU path
# lost the GPU mid-run (2026-11-18): GPU work belongs on Windows.
[[ "${BM_SOFT:-0}" == 1 ]] && gpu_env=(env) && lock=/dev/null
for set in demo_long eval2_fg; do
    out="$runs/$set"
    log "run2 $name on $set (model $model $*): waiting for the GPU lock"
    flock "$lock" "${gpu_env[@]}" "$bin" run2 --input "data/synth/$set" --out "$out" --model "$model" --masks-only "$@" 2>&1 | tee -a "$LOG"
    log "GPU lock released"
    "$bin" eval --gt "data/synth/$set" --pred "$out" --out "$runs/$set-eval" --previews 0 2>&1 | tee -a "$LOG"
    log "breakdown $name $set:"
    python3 /home/schulace/prog/adfucker/logs/demo_breakdown.py "$out" "data/synth/$set" 2>&1 | tee -a "$LOG"
done
log "done"
