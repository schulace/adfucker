#!/usr/bin/env bash
# Real-ad classifier and joint training, chained (each step skips work already done, so rerunning
# resumes):
#   1. waits for the real-ad re-download (scripts/real_ads_rebuild.sh, window ads-rebuild)
#   2. exports the hand-masked shapes as classifier crops (ml/real_ads_cls_export.py)
#   3. trains the classifier c6r: the shipped c4 recipe (packs r2 + r4s, teacher dino_r2, 30 epochs)
#      plus the real-ad train crops (ml/train_student.py --real) -> cls_cache/ckpt/c6r_plain_emb4.pt
#   4. end-to-end baselines on the held-out ads (ml/train_joint.py --eval-only), seg_l6_aug with:
#      c4 (shipped), c6r, c6r + deskew
#   5. joint training (ml/train_joint.py) from seg_l6_aug + c6r:
#      joint (probability channel + closed loop + deskew), 2 seeds; closed loop only (--no-prob)
# Window brandmask:joint, log logs/joint.log. GPU steps hold the GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window joint "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
c6=$cache/ckpt/c6r_plain_emb4.pt
seg=data/real_ads/models/seg_l6_aug.pt
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
runs=$BM_ROOT/data/runs/joint
w() { cygpath -w "$1"; }
py() { "$PY" "$@" 2>&1 | tr -d '\r' | grep --line-buffered -v "xFormers" | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }

if job_running ads-rebuild; then log "waiting for the re-download (window ads-rebuild)"; wait_job ads-rebuild; fi
log "frames: $(find data/real_ads/frames -name 't*.png' | wc -l); failed videos: $(wc -l < data/real_ads/rebuild_failed.txt 2>/dev/null || echo ?)"

if [[ ! -f data/real_ads/cls_export/meta.npz ]]; then
    log "export real-ad classifier crops; C: $(c_free_gb) GB free"
    py ml/real_ads_cls_export.py
fi

if [[ ! -f $c6 ]]; then
    log "train classifier c6r (c4 recipe + real crops): waiting for the GPU lock"
    with_gpu_lock py ml/train_student.py --cache "$(w "$cache")" "${lib[@]}" \
        --pack "$(w "$cache/packs/r2")" "$(w "$cache/packs/r4s")" --teacher "$(w "$cache/ckpt/dino_r2.pt")" \
        --arch s_plain --kd 1 --emb 4 --init-protos teacher --epochs 30 \
        --seg-ambig 0.25 --seg-min-frac 0.1 --seg-val-set c4_val_fg \
        --real data/real_ads/cls_export --out "$(w "$c6")"
fi
[[ -f $c6 ]] || { log "c6r missing; stopping"; exit 1; }

base() {  # NAME CLS [ARGS]
    local name=$1 cls=$2; shift 2
    [[ -f $runs/$name/eval.json ]] && return 0
    log "baseline $name: waiting for the GPU lock"
    with_gpu_lock py ml/train_joint.py --seg $seg --cls "$(w "$cls")" "${lib[@]}" --out "$runs/$name" --eval-only "$@"
}
base sep_c4 "$cache/ckpt/c4_plain_emb4.pt" --no-deskew
base sep_c6r "$c6" --no-deskew
base sep_c6r_deskew "$c6"

joint() {  # NAME [ARGS]
    local name=$1; shift
    if grep -q "done; best" "$runs/$name/train.log" 2>/dev/null; then return 0; fi
    log "joint $name ($*): waiting for the GPU lock"
    mkdir -p "$runs/$name"
    with_gpu_lock "$PY" ml/train_joint.py --seg $seg --cls "$(w "$c6")" "${lib[@]}" --out "$runs/$name" "$@" 2>&1 \
        | tr -d '\r' | tee -a "$runs/$name/train.log" | grep --line-buffered -E "epoch|done|Error|Traceback" | tee -a "$LOG"
}
joint joint_s1 --seed 1
joint closed_s1 --seed 1 --no-prob
joint joint_s2 --seed 2

"$PY" - "$runs" <<'EOF' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
keys = ["found", "masked", "brand_ok", "small_masked", "false_masks_per_frame", "regions_per_frame"]
print("| run | " + " | ".join(keys) + " |")
print("|---" * (len(keys) + 1) + "|")
for d in sorted(root.iterdir()):
    if (d / "eval.json").exists():
        r = json.loads((d / "eval.json").read_text())
    elif (d / "history.json").exists():
        h = json.loads((d / "history.json").read_text())
        r = max(h[1:] or h, key=lambda e: e["masked"] + e["brand_ok"])
        d = d.with_name(f"{d.name} (best ep {r['epoch']})")
    else:
        continue
    print(f"| {d.name} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
EOF
log "done"
