#!/usr/bin/env bash
# Router segmenter for the mixture-of-experts classifier (reports/moe_plan.md P2b; ml/train_router.py):
#   1. sanity: the shipped segmenter (data/runs/closed_hr_kd/seg_only.pt) grown to N + 1 channels, evaluated
#      as it is at step 0 next to the 1-channel original (OUT/init/eval.json, eval_source_1ch.json: solo@4 must match)
#   2. training from the grown model (OUT/ckpt.pt, best.pt, history.json, previews/), resumable
#   3. export of OUT/best.pt (ml/seg_export.py, N + 1 softmax channels, "outputs" in segmenter.json) -> OUT/export
# Usage: scripts/router_train.sh N GROUPS.json OUT [EPOCHS [STEPS [train_router.py args...]]]
#   e.g. scripts/router_train.sh 10 data/moe/groups_10.json data/runs/router_n10 20 400
# Detached under the claudash relay (in_job_window; BM_NO_WINDOW=1 runs in the foreground). GPU via with_gpu_lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
n=$1 groups=$2 out=$3 epochs=${4:-20} steps=${5:-400}
shift $(( $# < 5 ? $# : 5 ))
in_job_window "router-n$n-$(basename "$out")" "$n" "$groups" "$out" "$epochs" "$steps" "$@"
seg=data/runs/closed_hr_kd/seg_only.pt
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "Warning|warnings.warn" | tee -a "$LOG"; }
mkdir -p "$out"

if [[ ! -f $out/init/eval.json ]]; then
    log "grown-at-init sanity eval (N=$n): waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_router.py --seg $seg --experts "$n" --groups "$groups" --out "$out/init" --eval-only
fi
if ! grep -q "done; best" "$out/train.log" 2>/dev/null; then
    log "training N=$n, $epochs x $steps steps: waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_router.py --seg $seg --experts "$n" --groups "$groups" --out "$out" \
        --epochs "$epochs" --steps "$steps" "$@" 2>&1 | sed -u 's/\r$//' | tee -a "$out/train.log"
    grep -q "done; best" "$out/train.log" || { log "training failed"; exit 1; }
fi
if [[ ! -f $out/export/segmenter.onnx ]]; then
    log "export $out/best.pt -> $out/export"
    # onnx / onnxruntime are not project dependencies: added for this call only
    (cd ml && UV_PROJECT_ENVIRONMENT="$(cygpath -w "$ML_HOME/venv")" run_py uv run --quiet --project . --with onnx --with onnxruntime \
        python seg_export.py --ckpt "../$out/best.pt" --out "../$out/export")
    [[ -f $out/export/segmenter.onnx ]] || { log "export failed"; exit 1; }
fi
log "done"
