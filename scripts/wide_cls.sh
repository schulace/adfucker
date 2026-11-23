#!/usr/bin/env bash
# Is the 48 px student too small? Trains s_wide (2.8 M params, stem 48, 64/128/256) on exactly the recipe
# of rotS_deskew_s1 (s_plain, 1.6 M): from scratch, EPOCHS (60) epochs, deskew views, teacher
# dino_rot_deskew on the same view, packs r2 + r4s + real-ad train crops. Then
#   - ml/rot_cls_eval.py on both (upright / rotated real and synthetic crops, direct / deskewed)
#   - end to end on the held-out ads with seg_l6_aug (ml/train_joint.py --eval-only, deskew, no
#     closed-loop training): both students as they come out of crop training
# Checkpoint cls_cache/ckpt/rotW_deskew_s1.pt (resumable per epoch). Results data/runs/wide/.
# Window brandmask:wide, log logs/wide.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window wide "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
w() { cygpath -w "$1"; }
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
epochs=${EPOCHS:-60}
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]" | tee -a "$LOG"; }
out=$cache/ckpt/rotW_deskew_s1.pt
narrow=$cache/ckpt/rotS_deskew_s1.pt
res=data/runs/wide
mkdir -p $res

if [[ ! -f $out ]]; then
    log "student rotW_deskew_s1 (s_wide, $epochs epochs from scratch): waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
        --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$cache/ckpt/dino_rot_deskew.pt")" \
        --arch s_wide --kd 1 --emb 4 --init-protos teacher --epochs "$epochs" \
        --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real data/real_ads/cls_export \
        --rot deskew --teacher-view same --seed 1 --out "$(w "$out")"
fi
[[ -f $out ]] || { log "rotW_deskew_s1 failed"; exit 1; }

log "crop evaluation: waiting for the GPU lock"
with_gpu_lock run_py "$PY" ml/rot_cls_eval.py --ckpt rotS_deskew_s1="$(w "$narrow")" rotW_deskew_s1="$(w "$out")" \
    --real data/real_ads/cls_export --cache "$(w "$cache")" "${lib[@]}" --out $res/crops.json

for s in rotS_deskew_s1 rotW_deskew_s1; do
    for rot in 0 40; do
        o=$res/e2e_${s}_rot$rot
        [[ -f $o/eval.json ]] && continue
        log "end to end $s rotated $rot: waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/train_joint.py --seg data/real_ads/models/seg_l6_aug.pt --cls "$(w "$cache/ckpt/$s.pt")" \
            "${lib[@]}" --out "$o" --eval-only --no-prob --eval-rotate $rot
    done
done
log "done"
