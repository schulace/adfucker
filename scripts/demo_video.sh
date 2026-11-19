#!/usr/bin/env bash
# Demo video of a run2 configuration on data/synth/demo_long against an earlier run:
# run2 (frames written, real GPU, under logs/gpu.lock) -> data/runs/demo-NAME, then
# scripts/demo_compare.sh (input | ground truth / before | after).
# Output /home/schulace/prog/adfucker/reports/demo/before_after_NAME.mp4 (local only: trademark logos).
# Usage: scripts/demo_video.sh NAME "AFTER TITLE" BEFORE_RUN_DIR "BEFORE TITLE" [RUN2 ARGS...]
#   e.g. scripts/demo_video.sh v3 "after: solid hulls + carry" data/runs/demo-v2 "before: v2"
# A BEFORE_RUN_DIR that does not exist yet is made with run2 and BEFORE_ARGS from the env var
# BEFORE_ARGS (e.g. BEFORE_ARGS="--group-gap 0 --hull-fill 0").
# Window brandmask:demo-NAME, log logs/demo-NAME.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window "demo-$1" "$@"
name="$1"; title="$2"; before="$3"; before_title="$4"; shift 4
lock=/home/schulace/prog/adfucker/logs/gpu.lock
gpu_env=(env WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA)
runs=/home/schulace/prog/adfucker/data/runs
[[ "$before" = /* ]] || before=$runs/${before#data/runs/}
run2() {
    local out=$1; shift
    log "run2 demo_long -> $out $*: waiting for the GPU lock"
    flock "$lock" "${gpu_env[@]}" target/release/brandmask run2 --input data/synth/demo_long --out "$out" "$@" 2>&1 | grep -E "ms/frame in the frame loop" | tee -a "$LOG"
}
if [[ ! -d "$before" ]]; then
    # shellcheck disable=SC2086
    run2 "$before" ${BEFORE_ARGS:-}
fi
run2 "$runs/demo-$name" --force "$@"
out=/home/schulace/prog/adfucker/reports/demo/before_after_$name.mp4
scripts/demo_compare.sh data/synth/demo_long "$before" "$runs/demo-$name" "$out" "$before_title" "$title" 2>&1 | tail -n 3 | tee -a "$LOG"
log "video: $out"
log "done"
