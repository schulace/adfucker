#!/usr/bin/env bash
# Stage-1 segmenter evaluation (WSL, real GPU through Mesa's d3d12 GL driver; accuracy only,
# timing is scripts/seg_bench_windows.sh). Per held-out set: `brandmask segment` (holding
# logs/gpu.lock), then `brandmask seg-eval` (class-agnostic pixel / instance metrics) and
# `brandmask eval` (the pipeline's mask metrics: leakage, over-coverage, IoU vs gt_rule). Logo-free
# footage (data/footage/frames_test, clips 0-19): false-positive segments per frame. With
# --pipeline, the same seg-eval metrics for the current pipeline's runs on the same sets.
#
# Usage: scripts/seg_eval.sh --name NAME [--sets "eval2_fg eval2_proc eval_curved_fg cls_test_fg"]
#            [--threshold T] [--min-area PX] [--merge-px N] [--no-footage] [--pipeline] [--llvmpipe]
#   --llvmpipe  run the segmenter on WSL's software adapter (no GPU lock; ~0.2 s/frame)
# Outputs: data/seg1_cache/runs/NAME/<set>/ (predictions), data/seg1_cache/reports/NAME/<set>/.
# Runs in tmux window s1-eval; log logs/s1-eval.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window s1-eval "$@"

name=""; sets="eval2_fg eval2_proc eval_curved_fg cls_test_fg"; seg_args=(); footage=1; pipeline=0; soft=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) name="$2"; shift 2 ;;
        --sets) sets="$2"; shift 2 ;;
        --threshold) seg_args+=(--threshold "$2"); shift 2 ;;
        --min-area) seg_args+=(--min-area "$2"); shift 2 ;;
        --merge-px) seg_args+=(--merge-px "$2"); shift 2 ;;
        --no-footage) footage=0; shift ;;
        --pipeline) pipeline=1; shift ;;
        --llvmpipe) soft=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -n "$name" ]] || { echo "--name required" >&2; exit 2; }
[[ $soft == 1 ]] || export WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
log "build brandmask (release)"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask
runs=data/seg1_cache/runs/$name
reps=data/seg1_cache/reports/$name
lock=/home/schulace/prog/adfucker/logs/gpu.lock
segment() {
    local wrap=(flock "$lock")
    [[ $soft == 1 ]] && wrap=()
    log "segment $1 -> $2 ${wrap[*]:+(waiting for the GPU lock)}"
    "${wrap[@]}" "$bm" segment --input "$1" --out "$2" "${seg_args[@]}" 2>&1 | grep --line-buffered -vE "^\[[0-9]+\] clip_[0-9]+:" | tee -a "$LOG"
}
for s in $sets; do
    segment "data/synth/$s" "$runs/$s"
    "$bm" seg-eval --gt "data/synth/$s" --pred "$runs/$s" --out "$reps/$s" --title "$name on $s" 2>&1 | tee -a "$LOG"
    "$bm" eval --gt "data/synth/$s" --pred "$runs/$s" --out "$reps/$s/eval" --previews 4 2>&1 | sed -n '/### Rows/,/### By size/p' | tee -a "$LOG"
done
if [[ $footage == 1 ]]; then
    segment data/footage/frames_test "$runs/footage_test"
    "$bm" seg-eval --footage --pred "$runs/footage_test" --out "$reps/footage_test" --title "$name on logo-free footage (clips 0-19)" 2>&1 | tee -a "$LOG"
fi
if [[ $pipeline == 1 ]]; then
    pruns=/mnt/c/Users/schulace/brandmask-bench/data/runs
    for pair in eval2_fg=e2fg-v3-c30 eval2_proc=e2proc-v3 eval_curved_fg=curv-v3; do
        s=${pair%%=*}; r=${pair#*=}
        "$bm" seg-eval --gt "data/synth/$s" --pred "$pruns/$r" --out "data/seg1_cache/reports/pipeline/$s" --title "pipeline $r on $s" 2>&1 | tee -a "$LOG"
    done
fi
log "done"
