#!/usr/bin/env bash
# The classifier trained on (the MoE spike's N = 1 control, decisions 7.6, made a ship candidate): fine-tune the
# rebuilt P0 student (flowS_deskew_kd) with strong online augmentation, with and without more strongly augmented
# rendered views, then check each end to end like the shipped model (scripts/p0_baseline.sh).
#   1. a second strong view set, refs_train_v160s2 (160 views per variant, seed 780, cls_refs.py --strong), beside
#      refs_train_v160s (seed 779, from scripts/rebuild_r2.sh)
#   2. A: fine-tune 20 epochs, --aug-strong;  B: the same plus both strong view sets (--extra-views)
#   3. each: native-resolution held-out crops (ml/rot_cls_eval.py) -> data/runs/more_aug/native_crops.json
#   4. each: closed loop (ml/train_joint.py, the shipped recipe) -> data/runs/closed_more_aug_{a,b}/train.log;
#      compare with data/runs/closed_hr_kd_rb (rebuilt baseline) and data/runs/p0/shipped_eval.log
# Every step resumes or is skipped when done. Rerun the same command to resume. Detached under claudash.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
# Settings as KEY=VALUE arguments (the detached job does not inherit this shell): SEED (default 1; other seeds
# write *_s$SEED names), VARIANTS (default "a b").
for kv in "$@"; do [[ $kv == [A-Z_]*=* ]] && export "$kv"; done
in_job_window cls-more-aug "$@"
SEED=${SEED:-1}
sfx=""; [[ $SEED == 1 ]] || sfx=_s$SEED
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1  # Intel Fortran runtime (numpy / scipy): ignore console close events
cache=$ML_HOME/cls_cache
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
real=data/real_ads/cls_export_flow
teacher=$cache/ckpt/dino_flow_deskew.pt
init=$cache/ckpt/flowS_deskew_kd.pt
out=data/runs/more_aug
mkdir -p "$out"
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|Warning" | tee -a "$LOG"; }

# 1. more strong views (CPU)
if [[ ! -d $cache/refs_train_v160s2 ]]; then
    log "rendering refs_train_v160s2"
    BM_IN_WINDOW=1 bash scripts/cls_views.sh --views 160 --seed 780 --name refs_train_v160s2 --strong --workers 8
    [[ -d $cache/refs_train_v160s2 ]] || { log "view set failed"; exit 1; }
fi

# 2-4 per variant
for v in ${VARIANTS:-a b}; do
    s=$cache/ckpt/flowS_deskew_kd_aug$v$sfx.pt
    views=()
    # B's store (packs + both view sets) is 12.6 GB at 80 px, more than the 12 GB card: cap the GPU part (the rest stays
    # in pinned host memory); uncapped it spilled into shared memory at ~3.4 s/step (2026-11-29)
    [[ $v == b ]] && views=(--extra-views "$(w "$cache/refs_train_v160s")" "$(w "$cache/refs_train_v160s2")" --store-gpu-gb 6)
    if [[ ! -f $s ]]; then
        log "fine-tune $v: waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
            --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" "${views[@]}" --teacher "$(w "$teacher")" \
            --init "$(w "$init")" --arch s_plain --kd 1 --emb 4 --epochs 20 --lr 1e-3 --aug-strong \
            --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real $real \
            --rot deskew --teacher-view same --kd-real 1 --real-weight 3 --seed $SEED --out "$(w "$s")"
        [[ -f $s ]] || { log "fine-tune $v failed"; exit 1; }
    fi
    if [[ ! -f $out/native_crops_$v$sfx.json ]]; then
        log "native-crop eval $v: waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/rot_cls_eval.py --ckpt flowS_deskew_kd_aug$v$sfx="$(w "$s")" \
            --real $real --hand-only --cache "$(w "$cache")" "${lib[@]}" --out $out/native_crops_$v$sfx.json
    fi
    d=data/runs/closed_more_aug_$v$sfx
    mkdir -p "$d"
    if ! grep -q "done; best" "$d/train.log" 2>/dev/null; then
        log "closed loop $v: waiting for the GPU lock"
        with_gpu_lock bash -c "'$PY' ml/train_joint.py --seg data/real_ads/models/seg_l6_aug.pt --cls '$(w "$s")' ${lib[*]} --out '$d' --no-prob --hr --seed $SEED 2>&1 | sed -u 's/\r\$//' | tee -a '$d/train.log'"
        grep -q "done; best" "$d/train.log" || { log "closed loop $v failed"; exit 1; }
    fi
done
log "done: compare $out/native_crops_{a,b}.json with data/runs/p0/native_crops.json, and data/runs/closed_more_aug_{a,b}/train.log with data/runs/closed_hr_kd_rb/train.log and data/runs/p0/shipped_eval.log"
