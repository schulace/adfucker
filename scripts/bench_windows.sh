#!/usr/bin/env bash
# Runs the GPU tests and criterion benches natively on Windows (DX12), once per GPU, from WSL.
#
#   1. syncs sources + bench fixtures to a Windows-local folder (see scripts/_windows.sh)
#   2. waits until the MSVC build tools are installed
#   3. per GPU: brandmask-gpu tests on that adapter, then `cargo bench` with --save-baseline <gpu>
#   4. copies criterion's results back to reports/criterion-windows/
#
# Resumable: a GPU whose run finished is skipped (logs/bench-windows-<gpu>.done); delete the
# marker to re-run it. Runs in job window "bench-windows".
#
# Usage: scripts/bench_windows.sh [--dest WSLPATH] [--gpus "nvidia=geforce amd=radeon"] [--only REGEX] [--tag NAME]
#            [--test-pkg PKG] [--bench-pkg PKG] [--bench NAME] [--features LIST]
#   --gpus  space-separated label=adapter-name-substring pairs (WGPU_ADAPTER_NAME)
#   --only  criterion filter for every GPU (default: all groups on the first GPU, only the
#           keyframe bench after; its per-stage breakdown covers the k-NN and shape kernels)
#   --tag   suffix for per-GPU logs, done markers and baselines (default: none)
#   --test-pkg / --bench-pkg / --bench   crate tested, crate + bench target benched
#           (default: brandmask-gpu; brandmask-cli pipeline); --features: cargo features of both
# Env BENCH_WINDOW: job window / log name (default bench-windows).
# Log: logs/bench-windows.log (per-GPU output: logs/bench-windows-<gpu>[-<tag>].log)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
source scripts/_windows.sh
in_job_window "${BENCH_WINDOW:-bench-windows}" "$@"

dest=""
gpus="nvidia=geforce amd=radeon"
only=""; tag=""
test_pkg=brandmask-gpu; bench_pkg=brandmask-cli; bench=pipeline; feat=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) dest="$2"; shift 2 ;;
        --gpus) gpus="$2"; shift 2 ;;
        --only) only="$2"; shift 2 ;;
        --tag) tag="-$2"; shift 2 ;;
        --test-pkg) test_pkg="$2"; shift 2 ;;
        --bench-pkg) bench_pkg="$2"; shift 2 ;;
        --bench) bench="$2"; shift 2 ;;
        --features) feat=(--features "$2"); shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
# Second and later adapters: keyframe only, to keep each run under ~90 s on an iGPU.
gpu_groups='detect_keyframe'

win_init "$dest"
log "windows bench: dest=$WIN_DEST gpus=[$gpus] only=${only:-default} tag=${tag:-none}"
log "sync sources + fixtures"
win_sync_sources
win_sync_data data/library_bench data/synth/bench/clip_0000
[[ -d data/models ]] && win_sync_data data/models
for f in data/brand_groups.toml data/brands.csv; do if [[ -e "$f" ]]; then win_sync_data "$f"; fi; done
win_wait_msvc
win_dxc debug
win_dxc release
log "MSVC build tools ready"

log "build tests + benches (release)"
win_cargo test -p "$test_pkg" "${feat[@]}" --no-run 2>&1 | tail -n 3 | tee -a "$LOG"
win_cargo bench -p "$bench_pkg" --bench "$bench" "${feat[@]}" --no-run 2>&1 | tail -n 3 | tee -a "$LOG"

first=1
for pair in $gpus; do
    gpu="${pair%%=*}$tag"; name="${pair#*=}"
    out="logs/bench-windows-$gpu.log"
    if [[ -e "logs/bench-windows-$gpu.done" ]]; then
        log "$gpu: already done, skipping"; first=0; continue
    fi
    log "$gpu: $test_pkg tests on adapter '$name'"
    : > "$out"
    WGPU_ADAPTER_NAME="$name" win_cargo test -p "$test_pkg" "${feat[@]}" 2>&1 | tee -a "$out" | grep -E '^(test result|failures)' | tee -a "$LOG" \
        || log "$gpu: gpu tests FAILED (see $out); benching anyway"
    filter=()
    if [[ -n "$only" ]]; then filter=("$only"); elif [[ $first -eq 0 ]]; then filter=("$gpu_groups"); fi
    log "$gpu: criterion ${filter[*]:-(all groups)} -> baseline $gpu"
    WGPU_ADAPTER_NAME="$name" win_cargo bench -p "$bench_pkg" --bench "$bench" "${feat[@]}" -- "${filter[@]}" --save-baseline "$gpu" 2>&1 | tee -a "$out" \
        || { log "$gpu: bench FAILED (see $out)"; continue; }
    mkdir -p reports/criterion-windows && cp -r "$WIN_DEST/target/criterion/." reports/criterion-windows/
    touch "logs/bench-windows-$gpu.done"
    log "$gpu: done ($out)"
    first=0
done
log "all done. results: reports/criterion-windows/ and logs/bench-windows-*.log"
