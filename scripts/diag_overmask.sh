#!/usr/bin/env bash
# Over-masking diagnosis of the closed-loop pipeline on one video: run2 (masks only) with one setting
# changed per run, then ml/run2_mask_stats.py (mask records per frame, masked tracks, masked area).
#   A base: --seg-threshold 0.3 --max-classify 64 --top-segments 8, bias 2 (the e2e demo settings)
#   B --track block (flow lock off: block-matched carry, re-classification)
#   C bias 1      D bias 0      E --group-gap 0 (no hull merging)      F --seg-threshold 0.5
#   G the lock fix: only named brands locked, unknown branding re-classified every frame, locks re-checked
# Plus the shipped pipeline (target/release/brandmask.exe, defaults) for reference.
# Usage: scripts/diag_overmask.sh VIDEO   -> data/runs/diag/<variant>/, data/runs/diag/summary.md
# Detached under the claudash relay (in_job_window). GPU via with_gpu_lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window diag-overmask "$@"
video=$1
bin=data/bin/brandmask-e2e.exe
out=$BM_ROOT/data/runs/diag
mkdir -p "$out"
fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$video")
fps=$(python -c "a,b='$fps'.split('/'); print(round(int(a)/int(b), 4))")
for b in 1 0; do
    m=data/models/stage2_closed_hr_b$b
    if [[ ! -d $m ]]; then
        cp -r data/models/stage2_closed_hr "$m"
        python - "$m/head.json" "$b" <<'EOF'
import json, sys
p, b = sys.argv[1], float(sys.argv[2])
h = json.load(open(p))
h["not_branding_bias"] = b
json.dump(h, open(p, "w"), indent=1)
EOF
    fi
done
base=(--seg-threshold 0.3 --max-classify 64 --top-segments 8)
run() {  # NAME BIN ARGS...
    local name=$1 b=$2; shift 2
    [[ -f $out/$name/DONE ]] && return 0
    log "run2 $name ($b $*): waiting for the GPU lock"
    with_gpu_lock "$b" run2 --input "$(w "$video")" --out "$out/$name" --masks-only --fps "$fps" --force "$@" 2>&1 \
        | tr -d '\r' | grep -E "ms/frame|decision|deskew|rror" || true
}
run A_base "$bin" "${base[@]}" --model data/models/stage2_closed_hr
run B_no_lock "$bin" "${base[@]}" --model data/models/stage2_closed_hr --track block
run C_bias1 "$bin" "${base[@]}" --model data/models/stage2_closed_hr_b1
run D_bias0 "$bin" "${base[@]}" --model data/models/stage2_closed_hr_b0
run E_no_merge "$bin" "${base[@]}" --model data/models/stage2_closed_hr --group-gap 0
run F_thr05 "$bin" --seg-threshold 0.5 --max-classify 64 --top-segments 8 --model data/models/stage2_closed_hr
run S_shipped target/release/brandmask.exe
# after the lock fix (named brands only, unknown branding re-classified every frame, locks re-checked)
run G_lockfix "$bin" "${base[@]}" --model data/models/stage2_closed_hr --lock-recheck 5 --lock-unlock-strikes 2 --unknown-reclassify 1
specs=()
for d in "$out"/*/; do specs+=("$(basename "$d")=$d"); done
"$PY" ml/run2_mask_stats.py "${specs[@]}" --md "$out/summary.md"
log "done"
