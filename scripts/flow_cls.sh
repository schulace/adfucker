#!/usr/bin/env bash
# More real crops for the classifier: hand masks carried to nearby frames by optical flow, at native
# resolution (ml/real_ads_flow_export.py -> data/real_ads/cls_export_flow), then the 1.6 M students
# retrained on them, with teachers retrained the same way:
#   teachers dino_flow_<arm>.pt (dino 112, 20 epochs, pack r2 + flow crops, --rot <arm>)
#   students flowS_<arm>_s1.pt (s_plain, 60 epochs from scratch, packs r2 + r4s + flow crops, distilled from
#   their arm's teacher on the same view), arms none (upright) and deskew
# Evaluation (ml/rot_cls_eval.py), new students and teachers against the current ones (rotS_*, dino_rot_*):
#   on the old 640x360 held-out crops (like for like) and on the native-resolution hand-masked held-out
#   crops of the flow export (--hand-only). Results data/runs/flowcls/.
# Window brandmask:flow-cls, log logs/flow-cls.log. GPU steps hold the GPU lock. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window flow-cls "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
w() { cygpath -w "$1"; }
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]|Warning" | tee -a "$LOG"; }
real=data/real_ads/cls_export_flow

if [[ ! -f $real/meta.npz ]]; then
    log "flow export: waiting for the GPU lock; C: $(c_free_gb) GB free"
    (cd ml && with_gpu_lock run_py "$PY" real_ads_flow_export.py --root ../data/real_ads --head ../data/models/stage2/head.json \
        --out "../$real" --jobs 3)
    [[ -f $real/meta.npz ]] || { log "flow export failed"; exit 1; }
    log "flow export done; C: $(c_free_gb) GB free"
fi

for arm in none deskew; do
    t=$cache/ckpt/dino_flow_$arm.pt
    if [[ ! -f $t ]]; then
        log "teacher dino_flow_$arm: waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/train_classifier.py --cache "$(w "$cache")" "${lib[@]}" --arch dino --input 112 \
            --alpha 0.5 --epochs 20 --batch 512 --pack "$(w "$cache/packs/r2")" --real $real --rot $arm --out "$(w "$t")"
        [[ -f $t ]] || { log "teacher dino_flow_$arm failed"; exit 1; }
    fi
    s=$cache/ckpt/flowS_${arm}_s1.pt
    if [[ ! -f $s ]]; then
        log "student flowS_${arm}_s1: waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
            --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$t")" \
            --arch s_plain --kd 1 --emb 4 --init-protos teacher --epochs 60 \
            --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real $real \
            --rot $arm --teacher-view same --seed 1 --out "$(w "$s")"
        [[ -f $s ]] || { log "student flowS_${arm}_s1 failed"; exit 1; }
    fi
done

cks=()
for n in rotS_none_s1 flowS_none_s1 rotS_deskew_s1 flowS_deskew_s1 dino_rot_none dino_flow_none dino_rot_deskew dino_flow_deskew; do
    cks+=($n="$(w "$cache/ckpt/$n.pt")")
done
mkdir -p data/runs/flowcls
log "evaluate on the old 640x360 held-out crops: waiting for the GPU lock"
with_gpu_lock run_py "$PY" ml/rot_cls_eval.py --ckpt "${cks[@]}" --real data/real_ads/cls_export --cache "$(w "$cache")" "${lib[@]}" \
    --out data/runs/flowcls/old_crops.json
log "evaluate on the native-resolution hand-masked held-out crops: waiting for the GPU lock"
with_gpu_lock run_py "$PY" ml/rot_cls_eval.py --ckpt "${cks[@]}" --real $real --hand-only --cache "$(w "$cache")" "${lib[@]}" \
    --out data/runs/flowcls/native_crops.json
log "done"
