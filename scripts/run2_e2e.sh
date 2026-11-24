#!/usr/bin/env bash
# run2 scored end to end on the held-out real ads (ml/run2_e2e_eval.py: logos masked, small logos masked,
# right brand, false masks per frame, masked area off the logos, at every hand-masked frame).
#   1. held-out videos (ml/real_ads_heldout_videos.py -> data/heldout_videos)
#   2. per configuration LABEL=BINARY[:ARGS,comma-separated]: run2 --masks-only over all of them (one process),
#      score, then delete the per-frame masks (disk; detections and e2e.json stay)
#   3. table data/runs/run2_e2e/summary.md
# Usage: scripts/run2_e2e.sh [--build] CONFIG...
#   --build: first rebuild data/bin/brandmask-e2e.exe (closed-loop segmenter) and target/release/brandmask.exe
# Detached under the claudash relay (in_job_window). GPU via with_gpu_lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window run2-e2e "$@"
if [[ ${1:-} == --build ]]; then
    shift
    bash scripts/build_seg_variant.sh data/models/seg_closed_hr/segmenter.onnx data/bin/brandmask-e2e.exe
fi
(cd ml && "$PY" real_ads_heldout_videos.py --root ../data/real_ads --out ../data/heldout_videos --jobs 3)
log "held-out videos: $(ls data/heldout_videos/*.mp4 | wc -l); C: $(c_free_gb) GB free"
out=$BM_ROOT/data/runs/run2_e2e
mkdir -p "$out"
total=$(ls data/heldout_videos/*.mp4 | wc -l)
# E2E_PROCS run2 processes at once, each on its share of the videos (hardlinked into data/heldout_shards/<i>):
# one run2 runs frame by frame synchronously and keeps the GPU only about half busy
procs=${E2E_PROCS:-3}
rm -rf data/heldout_shards
i=0
for v in data/heldout_videos/*.mp4; do
    mkdir -p data/heldout_shards/$((i % procs))
    ln "$v" data/heldout_shards/$((i % procs))/
    i=$((i + 1))
done
run_shards() {  # BIN OUT ARGS...: one run2 per shard, all under the caller's GPU lock
    local bin=$1 out=$2 s rc=0; shift 2
    for s in "$BM_ROOT"/data/heldout_shards/*/; do
        "$bin" run2 --input "$(cygpath -w "$s")" --out "$(cygpath -w "$out")" --masks-only "$@" &
    done
    for s in $(jobs -p); do wait "$s" || rc=1; done
    return $rc
}
for spec in "$@"; do
    label=${spec%%=*}; rest=${spec#*=}
    bin=${rest%%:*}; args=()
    [[ $rest == *:* ]] && IFS=, read -r -a args <<< "${rest#*:}"
    d=$out/$label
    if [[ ! -f $d/e2e.json ]]; then
        log "run2 $label ($bin ${args[*]:-}) on the held-out videos: waiting for the GPU lock"
        # progress for the dashboard: run2 prints nothing per video, so count the finished ones (timing.json)
        (while sleep 30; do
            echo "config=$label video=$(ls "$d"/*/timing.json 2>/dev/null | wc -l) video_total=$total"
        done) &
        progress=$!
        with_gpu_lock run_shards "$bin" "$d" "${args[@]}" 2>&1 \
            | tr -d '\r' | grep --line-buffered -E "ms/frame|warm-up|decision|rror" || true
        kill $progress 2>/dev/null || true
        (cd ml && "$PY" run2_e2e_eval.py --run "$d" --videos ../data/heldout_videos --root ../data/real_ads)
        rm -rf "$d"/*/masks
    fi
done
"$PY" - "$out" <<'EOF' | tee "$out/summary.md"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
keys = [("masked", "logos masked", 1), ("small_masked", "small logos masked", 1), ("brand_ok", "right brand", 1),
        ("false_masks_per_frame", "false masks / frame", 0), ("false_area_pct", "masked area off logos (%)", 0),
        ("masked_area_pct", "masked area (%)", 0)]
print("| configuration | " + " | ".join(k[1] for k in keys) + " | frames scored |")
print("|---" * (len(keys) + 2) + "|")
for d in sorted(root.iterdir()):
    f = d / "e2e.json"
    if f.exists():
        r = json.loads(f.read_text())
        cells = [f"{100 * r[k]:.1f}%" if pct else f"{r[k]:.2f}" for k, _, pct in keys]
        print(f"| {d.name} | " + " | ".join(cells) + f" | {r['frames']} |")
EOF
log "done"
