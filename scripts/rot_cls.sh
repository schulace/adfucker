#!/usr/bin/env bash
# Rotation training of the stage-2 classifier (FUTURE_WORK §3), from scratch for EPOCHS (60) epochs on
# c6r's data and recipe (packs r2 + r4s, real-ad train crops, teacher dino_r2). Not fine-tuned from c6r:
# a deskew-trained classifier has to learn the rotater's orientations per logo from the start.
#   any     student views rotated U(0, 360) deg: the classifier learns rotation itself (2 seeds)
#   deskew  rotated U(0, 360) deg, then levelled by the gradient-histogram rotater, as at inference: the
#           crop may end up 90 / 180 / 270 deg off upright, but in the same orientation for a given
#           logo every time (2 seeds)
#   none    the usual +-10 deg only: control at the same length (1 seed)
# The teacher always sees the upright crop. Then ml/rot_cls_eval.py on all of them and c6r: upright and
# rotated crops, direct and deskewed.
# Checkpoints: cls_cache/ckpt/rotS_<arm>_s<seed>.pt (resumable per epoch). Results: data/runs/rotcls/.
# Window brandmask:rot-cls, log logs/rot-cls.log. GPU steps hold the GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window rot-cls "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
c6=$cache/ckpt/c6r_plain_emb4.pt
w() { cygpath -w "$1"; }
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
epochs=${EPOCHS:-60}
runs=(any:1 deskew:1 any:2 deskew:2 none:1)
for r in "${runs[@]}"; do
    arm=${r%%:*}; seed=${r#*:}
    out=$cache/ckpt/rotS_${arm}_s$seed.pt
    [[ -f $out ]] && continue
    log "train rotS_${arm}_s$seed ($epochs epochs from scratch): waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
        --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$cache/ckpt/dino_r2.pt")" \
        --arch s_plain --kd 1 --emb 4 --init-protos teacher --epochs "$epochs" \
        --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real data/real_ads/cls_export \
        --rot "$arm" --seed "$seed" --out "$(w "$out")" 2>&1 \
        | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]" | tee -a "$LOG"
    [[ -f $out ]] || { log "rotS_${arm}_s$seed failed"; exit 1; }
done
cks=(c6r="$(w "$c6")")
for r in "${runs[@]}"; do
    arm=${r%%:*}; seed=${r#*:}
    cks+=(rotS_${arm}_s$seed="$(w "$cache/ckpt/rotS_${arm}_s$seed.pt")")
done
mkdir -p data/runs/rotcls
log "evaluate: waiting for the GPU lock"
with_gpu_lock "$PY" ml/rot_cls_eval.py --ckpt "${cks[@]}" --real data/real_ads/cls_export --cache "$(w "$cache")" "${lib[@]}" \
    --out data/runs/rotcls/results.json 2>&1 | sed -u 's/\r$//' | grep -v xFormers | tee -a "$LOG"
log "done"
