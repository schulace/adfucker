#!/usr/bin/env bash
# Closed-loop training with the classifier's crops from native-resolution frames (decisions 3.18: the 640x360
# closed loop gave up the flow student's native-resolution gain).
#   1. 1280x720 copies of the hand-masked frames (ml/real_ads_hr_frames.py -> data/real_ads/frames_hr; no GPU)
#   2. ml/train_joint.py --hr --no-prob (deskew) from seg_l6_aug + flowS_deskew_s1 -> data/runs/closed_hr
#   3. held-out evaluation with 1280x720 crops, level and rotated +-40 deg: this run, and the 640x360
#      closed-loop run (data/runs/closed_flow) for a like-for-like comparison
# Run under the relay (all output on stdout):
#   BM_IN_WINDOW=1 claudash relay run --source brandmask --run closed-hr -- bash scripts/closed_hr.sh
# GPU steps via with_gpu_lock (claudash relay lock gpu0). Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window closed-hr "$@"
cls=$WIN_HOME/brandmask-ml/cls_cache/ckpt/flowS_deskew_s1.pt
seg=data/real_ads/models/seg_l6_aug.pt
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
d=$BM_ROOT/data/runs/closed_hr

log "1280x720 frames; C: $(c_free_gb) GB free"
(cd ml && "$PY" real_ads_hr_frames.py --root ../data/real_ads --jobs 3)
log "frames: $(find data/real_ads/frames_hr -name 't*.jpg' | wc -l); C: $(c_free_gb) GB free"

mkdir -p "$d"
if ! grep -q "done; best" "$d/train.log" 2>/dev/null; then
    log "closed loop at 1280x720 crops from flowS_deskew_s1: waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_joint.py --seg $seg --cls "$(cygpath -w "$cls")" "${lib[@]}" --out "$d" --no-prob --hr --seed 1 2>&1 \
        | sed -u 's/\r$//' | tee -a "$d/train.log"
fi
for run in closed_hr closed_flow; do
    r=$BM_ROOT/data/runs/$run
    for rot in 0 40; do
        o=$r/eval_hr_rot$rot
        [[ -f $o/eval.json ]] && continue
        log "eval $run with 1280x720 crops, rotated $rot: waiting for the GPU lock"
        with_gpu_lock "$PY" ml/train_joint.py --seg "$r/ckpt.pt" --cls "$r/ckpt.pt" "${lib[@]}" --out "$o" --eval-only --no-prob --hr \
            --eval-rotate $rot 2>&1 | sed -u 's/\r$//'
    done
done
log "done"
