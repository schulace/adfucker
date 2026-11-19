#!/usr/bin/env bash
# Demo video on movie-background clips (synth --movies overlay sets, default
# data/synth/demo_movie: 8 clips x 60 frames on held-out movies), natively on Windows (DX12):
# the clips' frames are composed (CPU; movie frames streamed from M:, the NAS share) into a
# temporary synth root data/runs/compose-NAME, the "before" build (git revision BEFORE_REV) and
# the current build run run2 on it (frames written), scripts/demo_compare.sh renders
# input | ground truth / before | after, a chat-sized copy (*_mobile.mp4) is made, and the
# composed and filled frames are deleted again.
# Usage: scripts/movie_demo.sh NAME "AFTER TITLE" BEFORE_REV "BEFORE TITLE" [SET] [-- RUN2 ARGS FOR AFTER]
#   -> reports/demo/before_after_NAME.mp4 (+ _mobile.mp4)
# Builds: current code in place, BEFORE_REV in %USERPROFILE%randmask-rev-<short sha> (built
# once). Job window mdemo-NAME, log logs/mdemo-NAME.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window "mdemo-$1" "$@"
source scripts/_windows.sh
name="$1"; title="$2"; before_rev="$3"; before_title="$4"; shift 4
set_name=demo_movie
if [[ $# -gt 0 && "$1" != "--" ]]; then set_name="$1"; shift; fi
[[ "${1:-}" == "--" ]] && shift
after_args=("$@")
src=data/synth/$set_name
out=$BM_ROOT/reports/demo/before_after_$name.mp4
data_paths=(data/models data/brands.csv data/brand_groups.toml)

# builds: before (once per revision) and current
short=$(git rev-parse --short "$before_rev")
win_init "$WIN_HOME/brandmask-rev-$short"
before_dest=$WIN_DEST
[[ -f "$before_dest/target/release/brandmask.exe" ]] || win_build "$before_rev"
win_sync_data "${data_paths[@]}"
win_init
after_dest=$WIN_DEST
win_build

tmp=$BM_ROOT/data/runs/compose-$name
runs=$BM_ROOT/data/runs
cleanup() { rm -rf "$tmp" "$runs/movie-demo-$name-before"/clip_*/frames "$runs/movie-demo-$name-after"/clip_*/frames; }
trap cleanup EXIT

movie_mount
log "compose $src -> $tmp"
for c in "$src"/clip_*; do
    d="$tmp/$(basename "$c")"
    mkdir -p "$d/frames"
    # the (small) ground truth next to the composed frames
    cp -r "$c/gt_sil" "$c/gt_inst" "$c/gt_rule" "$c/gt_dist" "$c/labels.jsonl" "$c/clip.json" "$c/DONE" "$d/"
    target/release/brandmask compose --clip "$c" 2>/dev/null | ffmpeg -v error -y -f yuv4mpegpipe -i - -start_number 0 "$d/frames/%06d.png"
done
run2() {
    local dest=$1 o=$2; shift 2
    log "run2 ($dest) -> $o $*: waiting for the GPU lock"
    gpu_lock_acquire
    WIN_DEST=$dest win_bm run2 --input "$(cygpath -w "$tmp")" --out "$(cygpath -w "$o")" --force "$@" 2>&1 | tr -d '\r' | grep -E "ms/frame in the frame loop|Error|error" | tee -a "$LOG"
    gpu_lock_release
}
run2 "$before_dest" "$runs/movie-demo-$name-before"
run2 "$after_dest" "$runs/movie-demo-$name-after" "${after_args[@]}"
scripts/demo_compare.sh "$tmp" "$runs/movie-demo-$name-before" "$runs/movie-demo-$name-after" "$out" "$before_title" "$title" 2>&1 | tail -n 2 | tee -a "$LOG"
ffmpeg -v error -y -i "$out" -vf scale=1920:-2 -c:v libx264 -preset slow -crf 26 -pix_fmt yuv420p -movflags +faststart "${out%.mp4}_mobile.mp4"
log "video: $out ($(du -h "$out" | cut -f1)), chat copy ${out%.mp4}_mobile.mp4 ($(du -h "${out%.mp4}_mobile.mp4" | cut -f1))"
log "done"
