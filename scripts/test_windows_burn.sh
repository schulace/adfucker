#!/usr/bin/env bash
# Burn model tests (segmenter + stage-2 classifier) natively on Windows DX12, once per DX12
# shader compiler (DXC, FXC): checks the fused Burn kernels against the PyTorch references on
# the backend the timings come from. Holds logs/gpu.lock. Log: logs/test-windows-burn.log.
# Env BRANDMASK_SUBGROUPS=1: keep subgroup features on DX12 (see crates/gpu/src/context.rs).
# Usage: scripts/test_windows_burn.sh [--dest /mnt/c/Users/schulace/brandmask-video] [--gpu geforce] [--compilers "dxc fxc"]
set -euo pipefail
cd "$(dirname "$0")/.."
dest=/mnt/c/Users/schulace/brandmask-video; gpu=geforce; compilers="dxc fxc"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) dest="$2"; shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --compilers) compilers="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
LOG=logs/test-windows-burn.log
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
source scripts/_windows.sh
win_init "$dest"
log "sync sources + data -> $dest"
win_sync_sources
win_sync_data data/models data/brands.csv data/brand_groups.toml
win_wait_msvc
win_dxc release
log "build tests"
win_cargo test --release -p brandmask-segment -p brandmask-classify --no-run 2>&1 | tr -d '\r' | tail -n 3 | tee -a "$LOG"
for c in $compilers; do
    log "$c${BRANDMASK_SUBGROUPS:+ (BRANDMASK_SUBGROUPS=$BRANDMASK_SUBGROUPS)}: waiting for gpu.lock"
    flock /home/schulace/prog/adfucker/logs/gpu.lock bash -c "
        source scripts/_windows.sh; LOG='$LOG'; log() { :; }; win_init '$dest'
        WGPU_DX12_COMPILER='$c' WGPU_ADAPTER_NAME='$gpu' win_cargo test --release --no-fail-fast -p brandmask-segment -p brandmask-classify" 2>&1 | tr -d '\r' \
        | grep -A2 -E "^(test |test result|failures|---- |thread |error)|max diff|max error" | grep -v "^--$" | tee -a "$LOG" || true
done
log "done"
