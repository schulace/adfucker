#!/usr/bin/env bash
# Side-by-side demo of two run2 configurations on one real video: run2 --video for each (real
# GPU, under the GPU lock), then the two outputs next to each other (each scaled to 960 wide,
# labelled) with the input's audio.
# Usage: scripts/side_by_side.sh NAME INPUT_VIDEO "LEFT TITLE" "LEFT ARGS" "RIGHT TITLE" "RIGHT ARGS"
#   e.g. scripts/side_by_side.sh flow ~/Desktop/test_video.webm "before: block carry" "--track block" \
#        "after: flow lock" "--track region-kp"
#   -> $BM_ROOT/reports/demo/side_by_side_NAME.mp4 (local only: trademark logos),
#      window brandmask:sbs-NAME, log logs/sbs-NAME.log
# BIN_LEFT / BIN_RIGHT: another brandmask binary per side (default target/release/brandmask.exe),
# e.g. a build with another segmenter compiled in.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window "sbs-$1" "$@"
name="$1"; input="$2"; lt="$3"; la="$4"; rt="$5"; ra="$6"
fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$input")
fps=$(python -c "a,b='$fps'.split('/'); print(round(int(a)/int(b), 4))")
runs=$BM_ROOT/data/runs/sbs-$name
for side in left right; do
    if [[ $side == left ]]; then args=$la; bin=${BIN_LEFT:-target/release/brandmask.exe}; else args=$ra; bin=${BIN_RIGHT:-target/release/brandmask.exe}; fi
    log "run2 $side ($bin $args): waiting for the GPU lock"
    # shellcheck disable=SC2086
    with_gpu_lock "$bin" run2 --input "$(w "$input")" --out "$runs/$side" --video --fps "$fps" --force $args 2>&1 | tr -d '\r' | grep -E "warm-up|two-stage:|ms/frame|stage busy|rror" | tee -a "$LOG"
done
out=$BM_ROOT/reports/demo/side_by_side_$name.mp4
mkdir -p "$(dirname "$out")"
font='C\:/Windows/Fonts/segoeuib.ttf'
# drawtext reads each label from a file (no filter-graph escaping of the text)
label() {
    local f="$runs/label-$2.txt" p
    printf '%s' "$1" > "$f"
    # relative to the working directory: no drive colon to escape in the filter graph
    p=$(realpath --relative-to="$PWD" "$f")
    echo "scale=960:-2,drawtext=fontfile='$font':textfile='$p':x=16:y=16:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8"
}
ffmpeg -v error -y -i "$runs/left/masked.mp4" -i "$runs/right/masked.mp4" -i "$input" \
    -filter_complex "[0:v]$(label "$lt" left)[l];[1:v]$(label "$rt" right)[r];[l][r]hstack[v]" \
    -map "[v]" -map 2:a? -c:v libx264 -crf 20 -preset medium -c:a aac -b:a 128k -shortest "$out"
log "video: $out"
log "done"
