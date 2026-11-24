#!/usr/bin/env bash
# Rotation training of the stage-2 classifier (FUTURE_WORK §3). Per arm, a DINO teacher and students
# all trained on the same views, from scratch (c6r's data: packs r2 (+ r4s for students), real-ad train crops):
#   none    the usual +-10 deg (control)
#   any     every view rotated U(0, 360) deg: the classifier learns rotation itself
#   deskew  every view rotated U(0, 360) deg, then levelled by the gradient-histogram rotater as at
#           inference: it may end up 90 / 180 / 270 deg off upright, but in the same orientation for a
#           given logo every time
# Teachers: ml/train_classifier.py dino 112 (dino_r2's recipe + real crops + --rot), 20 epochs, one each:
#   cls_cache/ckpt/dino_rot_<arm>.pt. Students: ml/train_student.py from scratch, EPOCHS (60) epochs,
#   distilled from their arm's teacher on the same view (--teacher-view same): rotS_<arm>_s<seed>.pt,
#   one seed per arm (seed noise has been ~0.5 point, far below the effects tested here).
# Then ml/rot_cls_eval.py on all students and c6r: upright and rotated crops, direct and deskewed.
# All resumable per epoch. Results: data/runs/rotcls/. Window brandmask:rot-cls, log logs/rot-cls.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window rot-cls "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
c6=$cache/ckpt/c6r_plain_emb4.pt
w() { cygpath -w "$1"; }
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
epochs=${EPOCHS:-60}
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]" | tee -a "$LOG"; }

for arm in deskew any none; do
    t=$cache/ckpt/dino_rot_$arm.pt
    [[ -f $t ]] && continue
    log "teacher dino_rot_$arm (20 epochs): waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_classifier.py --cache "$(w "$cache")" "${lib[@]}" --arch dino --input 112 \
        --alpha 0.5 --epochs 20 --batch 512 --pack "$(w "$cache/packs/r2")" --real data/real_ads/cls_export \
        --rot $arm --out "$(w "$t")"
    [[ -f $t ]] || { log "teacher dino_rot_$arm failed"; exit 1; }
done

runs=(deskew:1 any:1 none:1)
for r in "${runs[@]}"; do
    arm=${r%%:*}; seed=${r#*:}
    out=$cache/ckpt/rotS_${arm}_s$seed.pt
    [[ -f $out ]] && continue
    log "student rotS_${arm}_s$seed ($epochs epochs from scratch, teacher dino_rot_$arm on the same view): waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
        --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$cache/ckpt/dino_rot_$arm.pt")" \
        --arch s_plain --kd 1 --emb 4 --init-protos teacher --epochs "$epochs" \
        --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real data/real_ads/cls_export \
        --rot "$arm" --teacher-view same --seed "$seed" --out "$(w "$out")"
    [[ -f $out ]] || { log "rotS_${arm}_s$seed failed"; exit 1; }
done

cks=(c6r="$(w "$c6")")
for arm in none any deskew; do cks+=(dino_rot_$arm="$(w "$cache/ckpt/dino_rot_$arm.pt")"); done
for r in "${runs[@]}"; do
    arm=${r%%:*}; seed=${r#*:}
    cks+=(rotS_${arm}_s$seed="$(w "$cache/ckpt/rotS_${arm}_s$seed.pt")")
done
mkdir -p data/runs/rotcls
log "evaluate: waiting for the GPU lock"
with_gpu_lock run_py "$PY" ml/rot_cls_eval.py --ckpt "${cks[@]}" --real data/real_ads/cls_export --cache "$(w "$cache")" \
    "${lib[@]}" --out data/runs/rotcls/results.json
log "done"
