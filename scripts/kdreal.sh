#!/usr/bin/env bash
# Cheap classifier retraining: the flow-crop deskew student (flowS_deskew_s1 recipe, decisions 3.16) with
# the real-ad crops distilled too (--kd-real 1; before 0: hard labels only) and upweighted (--real-weight 3),
# then the same closed loop and export as the current model, scored end to end in run2.
#   1. student flowS_deskew_kd (s_plain, 60 epochs, packs r2 + r4s + flow crops, teacher dino_flow_deskew)
#   2. student-level eval (ml/rot_cls_eval.py, native hand-masked held-out crops) against flowS_deskew_s1
#   3. closed loop ml/train_joint.py --no-prob --hr from seg_l6_aug + the new student -> data/runs/closed_hr_kd
#   4. export: segmenter data/models/seg_closed_hr_kd (binary data/bin/brandmask-e2e-kd.exe), classifier
#      data/models/stage2_closed_hr_kd (not-branding bias 2)
#   5. run2 end to end on the held-out ads (scripts/run2_e2e.sh) as kd_b2, next to the earlier configurations
# Usage: scripts/kdreal.sh   Detached under the claudash relay (in_job_window). GPU via with_gpu_lock. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window kdreal "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
w() { cygpath -w "$1"; }
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]|Warning" | tee -a "$LOG"; }
real=data/real_ads/cls_export_flow
teacher=$cache/ckpt/dino_flow_deskew.pt
s=$cache/ckpt/flowS_deskew_kd.pt
d=$BM_ROOT/data/runs/closed_hr_kd
seg_dir=data/models/seg_closed_hr_kd
cls_dir=data/models/stage2_closed_hr_kd
bin=data/bin/brandmask-e2e-kd.exe

if [[ ! -f $s ]]; then
    log "student flowS_deskew_kd (--kd-real 1 --real-weight 3): waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
        --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$teacher")" \
        --arch s_plain --kd 1 --emb 4 --init-protos teacher --epochs 60 \
        --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real $real \
        --rot deskew --teacher-view same --kd-real 1 --real-weight 3 --seed 1 --out "$(w "$s")"
    [[ -f $s ]] || { log "student flowS_deskew_kd failed"; exit 1; }
fi

mkdir -p data/runs/kdreal
if [[ ! -f data/runs/kdreal/native_crops.json ]]; then
    log "student-level eval on the native-resolution hand-masked held-out crops: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/rot_cls_eval.py --ckpt flowS_deskew_s1="$(w "$cache/ckpt/flowS_deskew_s1.pt")" \
        flowS_deskew_kd="$(w "$s")" --real $real --hand-only --cache "$(w "$cache")" "${lib[@]}" \
        --out data/runs/kdreal/native_crops.json
fi

mkdir -p "$d"
if ! grep -q "done; best" "$d/train.log" 2>/dev/null; then
    log "closed loop at 1280x720 crops from flowS_deskew_kd: waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_joint.py --seg data/real_ads/models/seg_l6_aug.pt --cls "$(w "$s")" "${lib[@]}" --out "$d" \
        --no-prob --hr --seed 1 2>&1 | sed -u 's/\r$//' | tee -a "$d/train.log"
    grep -q "done; best" "$d/train.log" || { log "closed loop failed"; exit 1; }
fi

if [[ ! -f $seg_dir/segmenter.onnx ]]; then
    log "export segmenter -> $seg_dir"
    # seg_export.py reads a segmenter checkpoint ({arch, model}); the joint checkpoint keeps it under "seg"
    rel=${d#$BM_ROOT/}
    "$PY" -c "
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
torch.save({'arch': c['arch'], 'model': c['seg'], 'source': '../' + sys.argv[1], 'finetuned_from': '../' + c['args']['seg']}, sys.argv[2])
" "$rel/ckpt.pt" "$rel/seg_only.pt"
    (cd ml && run_py "$PY" seg_export.py --ckpt "../$rel/seg_only.pt" --out "../$seg_dir")
    [[ -f $seg_dir/segmenter.onnx ]] || { log "segmenter export failed"; exit 1; }
fi
if [[ ! -f $cls_dir/student.onnx ]]; then
    log "export classifier (not-branding bias 2) -> $cls_dir"
    run_py "$PY" ml/cls_export_burn.py --cache "$(w "$cache")" --library "$(w data/library_bench)" --spend "$(w ml/brand_spend.tsv)" \
        --ckpt "$(w "$d/ckpt.pt")" --out "$(w "$cls_dir")" --not-branding-bias 2
    [[ -f $cls_dir/student.onnx ]] || { log "classifier export failed"; exit 1; }
fi
# the build replaces target/release/brandmask.exe: not while the earlier scoring job may be running it
while job_running run2-e2e; do sleep 60; done
[[ -f $bin ]] || bash scripts/build_seg_variant.sh "$seg_dir/segmenter.onnx" "$bin"

C="--seg-threshold,0.3,--max-classify,64,--top-segments,8,--lock-recheck,5,--lock-unlock-strikes,2,--unknown-reclassify,1,--model"
bash scripts/run2_e2e.sh kd_b2=$bin:$C,$cls_dir
log "done"
