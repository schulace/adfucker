#!/usr/bin/env bash
# Joint training with the probability channel from a real-ad-aware classifier, and an ablation of the
# channel. Waits for scripts/rot_cls.sh (window rot-cls), then:
#   1. picks the rotation arm's student from data/runs/rotcls/results.json: the best mean of upright and
#      rotated real-ad brand top-1, each arm scored with its own crop handling (deskew arm: deskewed
#      crops; any / none: direct)
#   2. ml/train_joint.py from seg_l6_aug + that student (also the frozen distillation target), probability
#      channel on, deskew on iff the deskew arm won; one seed (data/runs/joint2/joint)
#   3. ablation: the final checkpoint evaluated on the held-out ads, level and rotated, with the channel
#      as trained and with it zeroed (--no-prob; the same as zeroing the stem weights of that input). This
#      shows whether the classifier uses the channel; the segmenter keeps its jointly trained weights in both.
# Output data/runs/joint2/ (choice.json, joint/, summary.md). Window brandmask:joint2, log logs/joint2.log.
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
import json, sys
r = json.load(open("data/runs/rotcls/results.json"))
best = None
for name, m in r.items():
    if not name.startswith("rotS_"):
        continue
    arm = name[5:].rsplit("_s", 1)[0]
    prep = "deskew" if arm == "deskew" else "direct"
    score = (m[f"upright/{prep}"]["real_brand"] + m[f"rotated/{prep}"]["real_brand"]) / 2
    print(f"{name}: upright {m[f'upright/{prep}']['real_brand']:.3f} rotated {m[f'rotated/{prep}']['real_brand']:.3f} ({prep}) -> {score:.3f}")
    if best is None or score > best[0]:
        best = (score, name, arm)
score, student, arm = best
json.dump({"arm": arm, "student": student, "score": score, "deskew": arm == "deskew"}, open(sys.argv[1], "w"), indent=1)
print(f"chosen: {student} (arm {arm}, {score:.3f})")
EOF
student=$("$PY" -c "import json;print(json.load(open(r'$(cygpath -w "$runs/choice.json")'))['student'])" | tr -d '\r')
deskew=$("$PY" -c "import json;print(json.load(open(r'$(cygpath -w "$runs/choice.json")'))['deskew'])" | tr -d '\r')
cls=$cache/ckpt/$student.pt
dflag=(); [[ $deskew == True ]] || dflag=(--no-deskew)
log "classifier $student, deskew $deskew"

d=$runs/joint
if ! grep -q "done; best" "$d/train.log" 2>/dev/null; then
    mkdir -p "$d"
    log "train joint (probability channel): waiting for the GPU lock"
    with_gpu_lock "$PY" ml/train_joint.py --seg $seg --cls "$(cygpath -w "$cls")" "${lib[@]}" --out "$d" "${dflag[@]}" --seed 1 2>&1 \
        | sed -u 's/\r$//' | tee -a "$d/train.log" | grep --line-buffered -E "epoch|done|Error|Traceback" | tee -a "$LOG"
fi

for rot in 0 40; do
    for p in prob noprob; do
        o=$d/ablate_rot${rot}_$p
        [[ -f $o/eval.json ]] && continue
        pflag=(); [[ $p == noprob ]] && pflag=(--no-prob)
        log "eval joint, rotated $rot, channel $p: waiting for the GPU lock"
        with_gpu_lock "$PY" ml/train_joint.py --seg "$d/ckpt.pt" --cls "$d/ckpt.pt" "${lib[@]}" --out "$o" --eval-only \
            --eval-rotate $rot "${dflag[@]}" "${pflag[@]}" 2>&1 | sed -u 's/\r$//' | grep -E "eval \{|Error|Traceback" | tee -a "$LOG"
    done
done

"$PY" - "$d" <<'EOF' 2>&1 | tee "$runs/summary.md" | tee -a "$LOG"
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
keys = ["masked", "brand_ok", "small_masked", "false_masks_per_frame", "found"]
print("### Probability channel ablation (final checkpoint, held-out ads)\n")
print("| held-out ads | channel | " + " | ".join(keys) + " |")
print("|---|---" + "|---" * len(keys) + "|")
for rot in (0, 40):
    for p in ("prob", "noprob"):
        f = d / f"ablate_rot{rot}_{p}" / "eval.json"
        if f.exists():
            r = json.loads(f.read_text())
            print(f"| {'level' if rot == 0 else 'rotated +-40'} | {'as trained' if p == 'prob' else 'zeroed'} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
EOF
log "done"
