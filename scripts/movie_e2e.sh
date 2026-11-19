#!/usr/bin/env bash
# End to end on an overlay set (synth --movies): each clip is composed in memory
# (brandmask compose, movie frames streamed) and piped into run2 (masks only), then
# brandmask eval + the demo breakdown. Nothing but masks and logs is written.
# Usage: scripts/movie_e2e.sh NAME RUN2_BINARY [SET (default s1m_val_fg)] [RUN2 ARGS...]
#   -> /home/schulace/prog/adfucker/data/runs/mv-NAME/<set>/ (+ <set>-eval/); log logs/movie-e2e.log
#   BM_SOFT=1 runs on the software adapter (accuracy only).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window movie-e2e "$@"
name="$1"; run2bin="$2"; set="${3:-s1m_val_fg}"; shift 2; [[ $# -gt 0 ]] && shift
compose=$PWD/target/release/brandmask
runs=/home/schulace/prog/adfucker/data/runs/mv-$name
lock=${BM_GPU_LOCK:-/home/schulace/prog/adfucker/logs/gpu.lock}
gpu_env=(env WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA)
# BM_SOFT=1: WSL's software adapter (llvmpipe; slow, no GPU lock) instead of the real GPU
[[ "${BM_SOFT:-0}" == 1 ]] && gpu_env=(env) && lock=/dev/null
log "movie e2e $name on $set with $run2bin $*: waiting for the GPU lock"
exec 9>"$lock"; flock 9
for c in data/synth/$set/clip_*; do
    o="$runs/$set/$(basename "$c")"
    [[ -f "$o/DONE" ]] && continue
    "$compose" compose --clip "$c" 2>/dev/null | "${gpu_env[@]}" "$run2bin" run2 --input - --out "$o" --masks-only "$@" 2>&1 | grep -E "ms/frame in the frame loop" | sed 's/^/  /' | tee -a "$LOG"
done
flock -u 9
"$compose" eval --gt "data/synth/$set" --pred "$runs/$set" --out "$runs/$set-eval" --previews 0 2>&1 | sed -n '/### Rows/,/### By size/p' | tee -a "$LOG"
python3 /home/schulace/prog/adfucker/logs/demo_breakdown.py "$runs/$set" "data/synth/$set" 2>&1 | tee -a "$LOG"
log "done"
