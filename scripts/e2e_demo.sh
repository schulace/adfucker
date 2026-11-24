#!/usr/bin/env bash
# End-to-end demo of the closed-loop pipeline (data/runs/closed_hr: segmenter + classifier,
# not-branding bias 2) against the shipped one, on real ads:
#   1. scripts/build_seg_variant.sh: data/bin/brandmask-e2e.exe with the closed-loop segmenter
#      compiled in, then target/release/brandmask.exe rebuilt with the shipped segmenter;
#   2. cargo test --release -p brandmask-classify (shipped export, then the closed-loop export);
#   3. scripts/side_by_side.sh per video (left: shipped binary, defaults; right: e2e binary,
#      evaluation settings), plus 4 stills (20/40/60/80%) and a 2x2 contact sheet each.
# Usage: scripts/e2e_demo.sh [--skip-build] NAME=VIDEO...
#   e.g. scripts/e2e_demo.sh tide=data/demo_inputs/tide__Sx-zwF0A4pc.mp4 coke=~/Desktop/test_video.webm
# Prerequisites: data/models/seg_closed_hr/segmenter.onnx (ml/seg_export.py) and
# data/models/stage2_closed_hr (ml/cls_export_burn.py --not-branding-bias 2).
# Output: reports/demo/side_by_side_e2e_NAME.mp4, reports/demo/e2e_NAME_pXX.png, e2e_NAME_sheet.png
# (local only: trademark logos). Window brandmask:e2e-demo, log logs/e2e-demo.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
source scripts/_windows.sh
in_job_window e2e-demo "$@"
build=1
if [[ ${1:-} == --skip-build ]]; then build=0; shift; fi
E2E_BIN=data/bin/brandmask-e2e.exe
CLS=data/models/stage2_closed_hr
# The closed-loop evaluation's probability threshold 0.3. Its "top 8 regions per frame" has no run2
# equivalent: --max-classify caps crops classified per frame and defers the rest to later frames,
# which decision 4.5 rules out (with 8, the Tide ad deferred in 1052 of 1806 frames), so the cap is
# set high enough never to bind (CAP, default 64). RIGHT_ARGS overrides the whole set; SUFFIX names
# the outputs (e.g. SUFFIX=_cap8).
CAP=${CAP:-64}
RIGHT_ARGS=${RIGHT_ARGS:-"--seg-threshold 0.3 --model $CLS --max-classify $CAP"}
SUFFIX=${SUFFIX:-}

if [[ $build == 1 ]]; then
    bash scripts/build_seg_variant.sh data/models/seg_closed_hr/segmenter.onnx "$E2E_BIN" 2>&1 | tee -a "$LOG"
    win_init
    log "tests: brandmask-classify (shipped export data/models/stage2_c4)"
    with_gpu_lock win_cargo test --release -p brandmask-classify 2>&1 | tr -d '\r' | tee -a "$LOG.tests" | grep -E "^test |test result|panicked" | tee -a "$LOG"
    log "tests: brandmask-classify reference tests on $CLS"
    export BRANDMASK_STAGE2_MODEL
    BRANDMASK_STAGE2_MODEL=$(w "$BM_ROOT/$CLS")
    with_gpu_lock win_cargo test --release -p brandmask-classify --test reference -- --nocapture 2>&1 | tr -d '\r' | tee -a "$LOG.tests" | grep -E "^test |test result|panicked|not-branding bias|embedding|brand prob" | tee -a "$LOG"
    unset BRANDMASK_STAGE2_MODEL
fi

stills() {
    local name=$1 video=$2 dur p t list=()
    dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$video")
    for p in 20 40 60 80; do
        t=$(python -c "print(round($dur * $p / 100, 3))")
        ffmpeg -v error -y -ss "$t" -i "$video" -frames:v 1 "reports/demo/e2e_${name}_p$p.png"
        list+=(-i "reports/demo/e2e_${name}_p$p.png")
    done
    ffmpeg -v error -y "${list[@]}" -filter_complex "[0:v][1:v][2:v][3:v]vstack=inputs=4,scale=1280:-2[v]" -map "[v]" "reports/demo/e2e_${name}_sheet.png"
    log "stills: reports/demo/e2e_${name}_p{20,40,60,80}.png, sheet reports/demo/e2e_${name}_sheet.png"
}

for spec in "$@"; do
    name=${spec%%=*}$SUFFIX; video=${spec#*=}
    log "side by side: $name ($video)"
    BIN_RIGHT=$E2E_BIN bash scripts/side_by_side.sh "e2e_$name" "$video" \
        "shipped pipeline" "" "closed loop, bias 2" "$RIGHT_ARGS" 2>&1 | tee -a "$LOG"
    stills "$name" "reports/demo/side_by_side_e2e_$name.mp4"
done
log "done"
