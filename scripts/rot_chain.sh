#!/usr/bin/env bash
# Does the gradient-histogram deskew (FUTURE_WORK §3 b') help? Closed-loop training (ml/train_joint.py
# --no-prob; it matched joint training) from seg_l6_aug + c6r, 2 seeds per arm:
#   deskew        deskew, level training frames          (seed 1 = data/runs/joint/closed_s1)
#   nodeskew      no deskew, level training frames
#   rotaug        no deskew, training frames rotated U(-40, 40) deg half the time (option a)
#   rotaug_deskew deskew + rotated training frames
# Then every final checkpoint (ckpt.pt, last epoch: no selection on the held-out ads) is evaluated on
# the held-out ads level and rotated by U(-40, 40) deg (same angles for every run), with its own
# deskew setting. Table -> data/runs/rot/summary.md.
# Window brandmask:rot, log logs/rot.log. GPU steps hold the GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window rot "$@"
c6=$WIN_HOME/brandmask-ml/cls_cache/ckpt/c6r_plain_emb4.pt
seg=data/real_ads/models/seg_l6_aug.pt
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
runs=$BM_ROOT/data/runs/rot
mkdir -p "$runs"
[[ -e $runs/deskew_s1 ]] || cp -r "$BM_ROOT/data/runs/joint/closed_s1" "$runs/deskew_s1"

train() {  # NAME ARGS...
    local name=$1; shift
    if grep -q "done; best" "$runs/$name/train.log" 2>/dev/null; then return 0; fi
    mkdir -p "$runs/$name"
    log "train $name ($*): waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_joint.py --seg $seg --cls "$(cygpath -w "$c6")" "${lib[@]}" --out "$runs/$name" --no-prob "$@" 2>&1 \
        | sed -u 's/\r$//' | tee -a "$runs/$name/train.log" | grep --line-buffered -E "epoch|done|Error|Traceback" | tee -a "$LOG"
}
train deskew_s2 --seed 2
train nodeskew_s1 --seed 1 --no-deskew
train nodeskew_s2 --seed 2 --no-deskew
train rotaug_s1 --seed 1 --no-deskew --train-rotate 40
train rotaug_s2 --seed 2 --no-deskew --train-rotate 40
train rotaug_deskew_s1 --seed 1 --train-rotate 40
train rotaug_deskew_s2 --seed 2 --train-rotate 40

for d in "$runs"/*/; do
    name=$(basename "$d")
    flag=()
    [[ $name == nodeskew* || ($name == rotaug_* && $name != rotaug_deskew*) ]] && flag=(--no-deskew)
    for rot in 0 40; do
        o="$d/eval_rot$rot"
        [[ -f $o/eval.json ]] && continue
        log "eval $name rotated $rot ${flag[*]:-}: waiting for the GPU lock"
        with_gpu_lock "$PY" ml/train_joint.py --seg "$d/ckpt.pt" --cls "$d/ckpt.pt" "${lib[@]}" --out "$o" --eval-only --no-prob \
            --eval-rotate $rot "${flag[@]}" 2>&1 | tr -d '\r' | grep -E "eval \{|Error|Traceback" | tee -a "$LOG"
    done
done

"$PY" - "$runs" <<'EOF' 2>&1 | tee "$runs/summary.md" | tee -a "$LOG"
import json, sys, statistics
from pathlib import Path
root = Path(sys.argv[1])
keys = ["masked", "brand_ok", "small_masked", "false_masks_per_frame", "found"]
arms = {}
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    arm = d.name.rsplit("_s", 1)[0]
    for rot in (0, 40):
        f = d / f"eval_rot{rot}" / "eval.json"
        if f.exists():
            arms.setdefault((arm, rot), []).append(json.loads(f.read_text()))
for rot in (0, 40):
    print(f"\n### held-out ads {'level' if rot == 0 else 'rotated U(-40, 40) deg'} (mean of seeds, final epoch)\n")
    print("| arm | seeds | " + " | ".join(keys) + " |")
    print("|---|---" + "|---" * len(keys) + "|")
    for (arm, r), rs in sorted(arms.items()):
        if r != rot:
            continue
        print(f"| {arm} | {len(rs)} | " + " | ".join(f"{statistics.mean(x[k] for x in rs):.3f}" + (f" ±{abs(rs[0][k] - rs[1][k]) / 2:.3f}" if len(rs) == 2 else "") for k in keys) + " |")
EOF
log "done"
