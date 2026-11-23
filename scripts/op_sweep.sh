#!/usr/bin/env bash
# Operating-point sweep: end-to-end recall vs false masks on the held-out ads (1280x720 crops, deskew) as
# the not-branding logit is biased (ml/train_joint.py --eval-only --nb-bias-sweep; > 0 masks more), for the
# classifier before the closed loop (flowS_deskew_s1 with seg_l6_aug) and after it (data/runs/closed_hr).
# Output data/runs/op_sweep/<model>/sweep.json. GPU via with_gpu_lock. Start with in_job_window (detached,
# under the claudash relay).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window op-sweep "$@"
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
biases=-2,-1,0,1,2,3,4,6,8
cls=$WIN_HOME/brandmask-ml/cls_cache/ckpt/flowS_deskew_s1.pt
out=$BM_ROOT/data/runs/op_sweep
mkdir -p "$out"
log "before the closed loop: waiting for the GPU lock"
with_gpu_lock "$PY" ml/train_joint.py --seg data/real_ads/models/seg_l6_aug.pt --cls "$(cygpath -w "$cls")" "${lib[@]}" \
    --out "$out/before" --eval-only --no-prob --hr --nb-bias-sweep="$biases" 2>&1 | sed -u 's/\r$//'
log "after the closed loop: waiting for the GPU lock"
with_gpu_lock "$PY" ml/train_joint.py --seg data/runs/closed_hr/ckpt.pt --cls data/runs/closed_hr/ckpt.pt "${lib[@]}" \
    --out "$out/after" --eval-only --no-prob --hr --nb-bias-sweep="$biases" 2>&1 | sed -u 's/\r$//'
log "done"
