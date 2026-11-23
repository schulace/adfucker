#!/usr/bin/env bash
# Probability channel re-test with a real-ad-aware classifier. Waits for scripts/rot_cls.sh (window
# rot-cls), then:
#   1. picks the rotation arm and student from data/runs/rotcls/results.json: per arm, the mean over its
#      seeds of (upright + rotated) / 2 real-ad brand top-1, each arm scored with its own crop handling
#      (deskew arm: deskewed crops; any / none: direct); the best seed of the best arm is the student
#   2. ml/train_joint.py from seg_l6_aug + that student (also the frozen distillation target), deskew on
#      iff the deskew arm won, 2 seeds each:
#        joint_s1/s2   probability channel (gradient from the classifier into the segmenter)
#        closed_s1/s2  --no-prob (closed loop only)
#   3. table of the last-5-epoch means (level held-out ads) and the final checkpoints on rotated held-out ads
# Output data/runs/joint2/ (choice.json, runs, summary.md). Window brandmask:joint2, log logs/joint2.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window joint2 "$@"
cache=$WIN_HOME/brandmask-ml/cls_cache
seg=data/real_ads/models/seg_l6_aug.pt
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
runs=$BM_ROOT/data/runs/joint2
mkdir -p "$runs"

if job_running rot-cls; then log "waiting for the rotation experiment (window rot-cls)"; wait_job rot-cls; fi
[[ -f data/runs/rotcls/results.json ]] || { log "no data/runs/rotcls/results.json; stopping"; exit 1; }

"$PY" - "$runs/choice.json" <<'EOF' 2>&1 | tee -a "$LOG"
import json, statistics, sys
r = json.load(open("data/runs/rotcls/results.json"))
arms = {}
for name, m in r.items():
    if not name.startswith("rotS_"):
        continue
    arm = name[5:].rsplit("_s", 1)[0]
    prep = "deskew" if arm == "deskew" else "direct"
    score = (m[f"upright/{prep}"]["real_brand"] + m[f"rotated/{prep}"]["real_brand"]) / 2
    arms.setdefault(arm, []).append((score, name))
for arm, v in arms.items():
    print(f"{arm}: seeds {[f'{s:.3f}' for s, _ in v]}, mean {statistics.mean(s for s, _ in v):.3f}")
best_arm = max(arms, key=lambda k: statistics.mean(s for s, _ in arms[k]))
score, student = max(arms[best_arm])
json.dump({"arm": best_arm, "student": student, "score": score, "deskew": best_arm == "deskew"}, open(sys.argv[1], "w"), indent=1)
print(f"chosen: arm {best_arm}, student {student} ({score:.3f})")
EOF
student=$("$PY" -c "import json;print(json.load(open('$runs/choice.json'))['student'])" | tr -d '\r')
deskew=$("$PY" -c "import json;print(json.load(open('$runs/choice.json'))['deskew'])" | tr -d '\r')
cls=$cache/ckpt/$student.pt
dflag=(); [[ $deskew == True ]] || dflag=(--no-deskew)
log "classifier $student, deskew $deskew"

train() {  # NAME ARGS...
    local name=$1; shift
    if grep -q "done; best" "$runs/$name/train.log" 2>/dev/null; then return 0; fi
    mkdir -p "$runs/$name"
    log "train $name ($*): waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_joint.py --seg $seg --cls "$(cygpath -w "$cls")" "${lib[@]}" --out "$runs/$name" "${dflag[@]}" "$@" 2>&1 \
        | sed -u 's/\r$//' | tee -a "$runs/$name/train.log" | grep --line-buffered -E "epoch|done|Error|Traceback" | tee -a "$LOG"
}
train joint_s1 --seed 1
train closed_s1 --seed 1 --no-prob
train joint_s2 --seed 2
train closed_s2 --seed 2 --no-prob

for d in "$runs"/*/; do
    name=$(basename "$d")
    o="$d/eval_rot40"
    [[ -f $d/ckpt.pt && ! -f $o/eval.json ]] || continue
    pflag=(); [[ $name == closed* ]] && pflag=(--no-prob)
    log "eval $name rotated: waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_joint.py --seg "$d/ckpt.pt" --cls "$d/ckpt.pt" "${lib[@]}" --out "$o" --eval-only \
        --eval-rotate 40 "${dflag[@]}" "${pflag[@]}" 2>&1 | sed -u 's/\r$//' | grep -E "eval \{|Error|Traceback" | tee -a "$LOG"
done

"$PY" - "$runs" <<'EOF' 2>&1 | tee "$runs/summary.md" | tee -a "$LOG"
import json, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
keys = ["masked", "brand_ok", "small_masked", "false_masks_per_frame", "found"]
rows = {}
for d in sorted(root.iterdir()):
    if not (d / "history.json").exists():
        continue
    arm = d.name.rsplit("_s", 1)[0]
    h = json.loads((d / "history.json").read_text())[1:][-5:]
    lvl = {k: statistics.mean(e[k] for e in h) for k in keys}
    f = d / "eval_rot40" / "eval.json"
    rot = json.loads(f.read_text()) if f.exists() else None
    rows.setdefault(arm, []).append((lvl, rot))
for title, idx in (("level held-out ads, mean of the last 5 epochs", 0), ("rotated held-out ads, final checkpoint", 1)):
    print(f"\n### {title} (mean over seeds, +- half the seed spread)\n")
    print("| arm | seeds | " + " | ".join(keys) + " |")
    print("|---|---" + "|---" * len(keys) + "|")
    for arm, v in sorted(rows.items()):
        rs = [x[idx] for x in v if x[idx] is not None]
        if not rs:
            continue
        cell = lambda k: f"{statistics.mean(x[k] for x in rs):.3f}" + (f" ±{abs(rs[0][k] - rs[1][k]) / 2:.3f}" if len(rs) == 2 else "")
        print(f"| {arm} | {len(rs)} | " + " | ".join(cell(k) for k in keys) + " |")
EOF
log "done"
