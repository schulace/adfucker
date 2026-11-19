#!/usr/bin/env bash
# Side-by-side comparison video of two brandmask runs on synth clips:
#   top-left: input frame          top-right: input + ground truth (visible logo pixels, red)
#   bottom-left: run A output      bottom-right: run B output
# Each panel 1280x720 (frames are scaled down), clips concatenated, H.264 MP4.
# Usage: scripts/demo_compare.sh SYNTH_ROOT RUN_A RUN_B OUT.mp4 [LABEL_A] [LABEL_B]
#   SYNTH_ROOT: dir of clip_* with frames/ and gt_sil/; RUN_A/RUN_B: dirs of clip_* with frames/
set -euo pipefail
synth="$1"; run_a="$2"; run_b="$3"; out="$4"; label_a="${5:-before}"; label_b="${6:-after}"
# Windows font; in a filter graph the drive colon must be escaped (C\:/...).
font='C\:/Windows/Fonts/segoeuib.ttf'
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# Labels: ':' separates drawtext options, so colons in the text are escaped.
label() { local t="${1//:/\\:}"; echo "drawtext=fontfile='$font':text='$t':x=24:y=20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"; }
parts=()
for clip in "$synth"/clip_*; do
    c="$(basename "$clip")"
    for d in "$run_a/$c/frames" "$run_b/$c/frames"; do
        [[ -d "$d" ]] || { echo "missing $d" >&2; exit 1; }
    done
    part="$tmp/$c.mp4"
    ffmpeg -v error -y \
        -framerate 30 -i "$clip/frames/%06d.png" \
        -framerate 30 -i "$clip/gt_sil/%06d.png" \
        -framerate 30 -i "$run_a/$c/frames/%06d.png" \
        -framerate 30 -i "$run_b/$c/frames/%06d.png" \
        -filter_complex "
            [0:v]scale=1280:720,format=rgba,split[o1][o2];
            [1:v]scale=1280:720,format=gray[m];
            color=c=red:s=1280x720,format=rgba[red];
            [red][m]alphamerge,colorchannelmixer=aa=0.55[rm];
            [o2][rm]overlay=shortest=1[gt];
            [o1]$(label "input $c")[p0];
            [gt]$(label 'ground truth')[p1];
            [2:v]scale=1280:720,$(label "$label_a")[p2];
            [3:v]scale=1280:720,$(label "$label_b")[p3];
            [p0][p1][p2][p3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,format=yuv420p[v]" \
        -map "[v]" -c:v libx264 -preset veryfast -crf 20 "$part"
    parts+=("$part")
    echo "composed $c"
done
# paths inside the list are read by the native ffmpeg: Windows form (C:/...)
for p in "${parts[@]}"; do printf "file '%s'\n" "$(cygpath -m "$p")"; done > "$tmp/list.txt"
ffmpeg -v error -y -f concat -safe 0 -i "$tmp/list.txt" -c copy "$out"
echo "wrote $out"
