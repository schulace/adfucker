#!/usr/bin/env bash
# End-to-end check of a stage-2 model: brandmask run2 (masks only, real GPU, under the GPU lock)
# on data/synth/demo_long and data/synth/eval2_fg, then brandmask eval and the demo breakdown
# (logs/demo_breakdown.py) of each run.
# Usage: scripts/cl_e2e.sh NAME MODEL_DIR [RUN2 ARGS...]
#   -> $BM_ROOT/data/runs/cl-NAME/<set>/ (+ <set>-eval/), window brandmask:cl-e2e,
#      log logs/cl-e2e.log. Resumable: run2 skips finished clips (DONE).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window cl-e2e "$@"
name="$1"; model="$2"; shift 2
bin="$PWD/target/release/brandmask"
runs=$BM_ROOT/data/runs/cl-$name
# BM_GPU_LOCK: another lock file, for accuracy-only runs next to a long GPU job (timings then meaningless).
# BM_SOFT=1: WARP, the DX12 software adapter (accuracy only, no GPU lock).
for set in demo_long eval2_fg; do
    out="$runs/$set"
    log "run2 $name on $set (model $model $*): waiting for the GPU lock"
    with_gpu_lock "$bin" run2 --input "data/synth/$set" --out "$out" --model "$model" --masks-only "$@" 2>&1 | tee -a "$LOG"
    log "GPU lock released"
    "$bin" eval --gt "data/synth/$set" --pred "$out" --out "$runs/$set-eval" --previews 0 2>&1 | tee -a "$LOG"
    log "breakdown $name $set:"
    "$PY" $BM_ROOT/logs/demo_breakdown.py "$out" "data/synth/$set" 2>&1 | tee -a "$LOG"
done
log "done"
