#!/usr/bin/env bash
# MoE plan phase P0 (reports/moe_plan.md): rebuild the lost training data and retrain today's
# models with the shipped recipe (scripts/flow_cls.sh teacher, scripts/kdreal.sh student and
# closed loop), then check the rebuilt models against the shipped ones.
#   1. packs r2 (+ eval shards, refs_train_v160s) and r4s, in parallel (scripts/rebuild_r2.sh,
#      scripts/rebuild_r4s.sh; both resumable, GPU steps queue for gpu0)
#   2. teacher dino_flow_deskew (DINOv2 ViT-S 112 px, 20 epochs, r2 + real flow crops, deskew)
#   3. student flowS_deskew_kd (s_plain, 60 epochs, KD)
#   4. student eval on the native-resolution hand-masked held-out crops (ml/rot_cls_eval.py)
#   5. closed loop into data/runs/closed_hr_kd_rb (the shipped data/runs/closed_hr_kd stays as
#      the reference), then the shipped closed loop scored by the same code (--eval-only)
# Every step resumes / is skipped when done. Run under claudash:
#   claudash relay run --title "P0 baseline" --goal "..." -- bash scripts/p0_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
LOG=${LOG:-$BM_ROOT/logs/p0-baseline.log}
export BM_NO_WINDOW=1
cache=$ML_HOME/cls_cache
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
real=data/real_ads/cls_export_flow
teacher=$cache/ckpt/dino_flow_deskew.pt
s=$cache/ckpt/flowS_deskew_kd.pt
d=$BM_ROOT/data/runs/closed_hr_kd_rb
out=data/runs/p0
mkdir -p "$out" "$cache/ckpt"
step() { claudash relay run --title "$1" --goal "$2" -- "${@:3}"; }
# A step holding gpu0: with_gpu_lock (scripts/_job.sh) waits out a claudash outage instead of failing
# (a bare `claudash relay lock` fails at once when the server is briefly unreachable).
locked() { BM_GPU_SHARED=0 BM_GPU_PRIORITY=10 step "$1" "$2" bash -c 'source scripts/_job.sh; with_gpu_lock "$@"' _ "${@:3}"; }

# 1. data, both packs at once. The rebuilds take shared GPU leases (light on VRAM and on the GPU: they can
# run beside each other and the router sweep); training steps (locked) are exclusive at priority 10, so a
# stream of shared jobs can't starve them.
# Re-synthesised clips differ from the originals only in the last digit of some floats (Windows vs
# Linux libm, checked 2026-11-28 on cls_train_fg_a): allowed.
BM_GPU_SHARED=1 R2_ALLOW_DIFF=1 step "rebuild r2" "Rebuild pack r2, eval shards and rendered views" bash scripts/rebuild_r2.sh & p2=$!
BM_GPU_SHARED=1 step "rebuild r4s" "Rebuild closed-loop pack r4s and the c4 eval shards" bash scripts/rebuild_r4s.sh & p4=$!
rc=0
wait $p2 || rc=1
wait $p4 || rc=1
[[ $rc == 0 ]] || { log "a data rebuild failed"; exit 1; }

# 2. teacher
if [[ ! -f $teacher ]]; then
    locked "teacher dino_flow_deskew" "DINOv2 teacher on rebuilt r2 + real flow crops (deskew)" \
        "$PY" ml/train_classifier.py --cache "$(w "$cache")" "${lib[@]}" --arch dino --input 112 \
        --alpha 0.5 --epochs 20 --batch 512 --pack "$(w "$cache/packs/r2")" --real $real --rot deskew --out "$(w "$teacher")"
    [[ -f $teacher ]] || { log "teacher failed"; exit 1; }
fi

# 3. student (the shipped classifier's recipe, scripts/kdreal.sh)
if [[ ! -f $s ]]; then
    locked "student flowS_deskew_kd" "Student distilled from the rebuilt teacher (shipped recipe)" \
        "$PY" ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
        --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$teacher")" \
        --arch s_plain --kd 1 --emb 4 --init-protos teacher --epochs 60 \
        --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg --real $real \
        --rot deskew --teacher-view same --kd-real 1 --real-weight 3 --seed 1 --out "$(w "$s")"
    [[ -f $s ]] || { log "student failed"; exit 1; }
fi

# 4. student eval (the shipped student's numbers: data/runs/kdreal/native_crops.json)
if [[ ! -f $out/native_crops.json ]]; then
    locked "P0 student eval" "Rebuilt student on the held-out hand-masked real crops" \
        "$PY" ml/rot_cls_eval.py --ckpt flowS_deskew_kd_rb="$(w "$s")" \
        --real $real --hand-only --cache "$(w "$cache")" "${lib[@]}" --out $out/native_crops.json
fi

# 5. closed loop, and the shipped one scored by the same code
mkdir -p "$d"
if ! grep -q "done; best" "$d/train.log" 2>/dev/null; then
    locked "closed loop (rebuilt)" "Closed loop from the rebuilt student (shipped recipe)" \
        bash -c "'$PY' ml/train_joint.py --seg data/real_ads/models/seg_l6_aug.pt --cls '$(w "$s")' ${lib[*]} --out '$d' --no-prob --hr --seed 1 2>&1 | sed -u 's/\r\$//' | tee -a '$d/train.log'"
    grep -q "done; best" "$d/train.log" || { log "closed loop failed"; exit 1; }
fi
if [[ ! -f $out/shipped_eval.log ]]; then
    locked "P0 shipped eval" "Shipped closed loop scored by today's evaluation code" \
        bash -c "'$PY' ml/train_joint.py --eval-only --seg data/runs/closed_hr_kd/seg_only.pt --cls data/runs/closed_hr_kd/ckpt.pt ${lib[*]} --out $out/shipped_eval --no-prob --hr 2>&1 | sed -u 's/\r\$//' > $out/shipped_eval.log.tmp && mv $out/shipped_eval.log.tmp $out/shipped_eval.log"
fi
log "P0 done: compare $out/native_crops.json with data/runs/kdreal/native_crops.json, and $d/train.log with $out/shipped_eval.log"
