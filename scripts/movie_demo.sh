#!/usr/bin/env bash
# Demo video on movie-background clips (synth --movies overlay sets, default
# data/synth/demo_movie: 8 clips x 60 frames on held-out movies). The clips' frames are composed
# into a temporary synth root (brandmask compose, movie frames streamed from the sshfs mount), both
# binaries run run2 on it (frames written, real GPU, under logs/gpu.lock), scripts/demo_compare.sh
# renders input | ground truth / before | after, a chat-sized copy (*_mobile.mp4) is made, and
# the composed and filled frames are deleted again.
# Usage: scripts/movie_demo.sh NAME "AFTER TITLE" BEFORE_BINARY "BEFORE TITLE" [SET] [-- RUN2 ARGS FOR AFTER]
#   -> /home/schulace/prog/adfucker/reports/demo/before_after_NAME.mp4 (+ _mobile.mp4)
# A before run already in data/runs/movie-demo-NAME-before is reused. Window brandmask:mdemo-NAME.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window "mdemo-$1" "$@"
name="$1"; title="$2"; before_bin="$3"; before_title="$4"; shift 4
set_name=demo_movie
if [[ $# -gt 0 && "$1" != "--" ]]; then set_name="$1"; shift; fi
[[ "${1:-}" == "--" ]] && shift
after_args=("$@")
lock=/home/schulace/prog/adfucker/logs/gpu.lock
gpu_env=(env WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA)
runs=/home/schulace/prog/adfucker/data/runs
src=data/synth/$set_name
tmp=/home/schulace/prog/adfucker/data/synth/.compose-$name
out=/home/schulace/prog/adfucker/reports/demo/before_after_$name.mp4
mnt=$HOME/mnt/plex
if ! mountpoint -q "$mnt"; then
    log "mount $mnt"
    mkdir -p "$mnt"
    sshfs shoeless@192.168.1.14:/media/Plex/Movies "$mnt" -o ro,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,max_conns=8,BatchMode=yes
fi
cleanup() { rm -rf "$tmp" "$runs/movie-demo-$name-before"/clip_*/frames "$runs/movie-demo-$name-after"/clip_*/frames; }
trap cleanup EXIT
log "compose $src -> $tmp"
for c in "$src"/clip_*; do
    d="$tmp/$(basename "$c")"
    mkdir -p "$d/frames"
    for f in gt_sil gt_inst gt_rule gt_dist labels.jsonl clip.json DONE; do ln -sfn "$(realpath "$c/$f")" "$d/$f"; done
    target/release/brandmask compose --clip "$c" 2>/dev/null | ffmpeg -v error -y -f yuv4mpegpipe -i - -start_number 0 "$d/frames/%06d.png"
done
run2() {
    local bin=$1 o=$2; shift 2
    log "run2 $bin -> $o $*: waiting for the GPU lock"
    flock "$lock" "${gpu_env[@]}" "$bin" run2 --input "$tmp" --out "$o" --force "$@" 2>&1 | grep -E "ms/frame in the frame loop" | tee -a "$LOG"
}
run2 "$before_bin" "$runs/movie-demo-$name-before"
run2 "$PWD/target/release/brandmask" "$runs/movie-demo-$name-after" "${after_args[@]}"
scripts/demo_compare.sh "$tmp" "$runs/movie-demo-$name-before" "$runs/movie-demo-$name-after" "$out" "$before_title" "$title" 2>&1 | tail -n 2 | tee -a "$LOG"
ffmpeg -v error -y -i "$out" -vf scale=1920:-2 -c:v libx264 -preset slow -crf 26 -pix_fmt yuv420p -movflags +faststart "${out%.mp4}_mobile.mp4"
log "video: $out ($(du -h "$out" | cut -f1)), chat copy ${out%.mp4}_mobile.mp4 ($(du -h "${out%.mp4}_mobile.mp4" | cut -f1))"
log "done"
