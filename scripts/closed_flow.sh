#!/usr/bin/env bash
# Closed-loop pass for the chosen classifier: ml/train_joint.py --no-prob (closed loop only; the
# probability channel was unused, decisions 3.15) with deskew, from seg_l6_aug + the deskew student trained
# on the flow-carried real crops (flowS_deskew_s1, decisions 3.18), 20 epochs, one seed. Then the final
# checkpoint on the held-out ads, level and rotated +-40 deg.
# Output data/runs/closed_flow/ (train.log, previews/, eval_rot0/, eval_rot40/).
# Window brandmask:closed-flow, log logs/closed-flow.log. GPU via with_gpu_lock (claudash gpu0).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window closed-flow "$@"
cls=$WIN_HOME/brandmask-ml/cls_cache/ckpt/flowS_deskew_s1.pt
seg=data/real_ads/models/seg_l6_aug.pt
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
d=$BM_ROOT/data/runs/closed_flow
mkdir -p "$d"
if ! grep -q "done; best" "$d/train.log" 2>/dev/null; then
    log "closed loop from flowS_deskew_s1: waiting for the GPU lease"
    with_gpu_lock "$PY" ml/train_joint.py --seg $seg --cls "$(cygpath -w "$cls")" "${lib[@]}" --out "$d" --no-prob --seed 1 2>&1 \
        | sed -u 's/\r$//' | tee -a "$d/train.log" | grep --line-buffered -E "epoch|done|Error|Traceback" | tee -a "$LOG"
fi
for rot in 0 40; do
    o=$d/eval_rot$rot
    [[ -f $o/eval.json ]] && continue
    log "eval rotated $rot: waiting for the GPU lease"
    with_gpu_lock "$PY" ml/train_joint.py --seg "$d/ckpt.pt" --cls "$d/ckpt.pt" "${lib[@]}" --out "$o" --eval-only --no-prob \
        --eval-rotate $rot 2>&1 | sed -u 's/\r$//' | grep -E "eval \{|Error|Traceback" | tee -a "$LOG"
done
log "done"
