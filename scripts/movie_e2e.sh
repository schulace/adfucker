#!/usr/bin/env bash
# End to end on an overlay set (synth --movies): each clip is composed in memory
# (brandmask compose, movie frames streamed) and piped into run2 (masks only), then
# brandmask eval + the demo breakdown. Nothing but masks and logs is written.
# Usage: scripts/movie_e2e.sh NAME RUN2_BINARY [SET (default s1m_val_fg)] [RUN2 ARGS...]
#   -> $BM_ROOT/data/runs/mv-NAME/<set>/ (+ <set>-eval/); log logs/movie-e2e.log
#   BM_SOFT=1 runs on WARP, the DX12 software adapter (accuracy only).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window movie-e2e "$@"
name="$1"; run2bin="$2"; set="${3:-s1m_val_fg}"; shift 2; [[ $# -gt 0 ]] && shift
compose=$PWD/target/release/brandmask
runs=$BM_ROOT/data/runs/mv-$name
log "movie e2e $name on $set with $run2bin $*: waiting for the GPU lock"
gpu_lock_acquire
for c in data/synth/$set/clip_*; do
    o="$runs/$set/$(basename "$c")"
    [[ -f "$o/DONE" ]] && continue
    "$compose" compose --clip "$c" 2>/dev/null | "$run2bin" run2 --input - --out "$o" --masks-only "$@" 2>&1 | grep -E "ms/frame in the frame loop" | sed 's/^/  /' | tee -a "$LOG"
done
gpu_lock_release
"$compose" eval --gt "data/synth/$set" --pred "$runs/$set" --out "$runs/$set-eval" --previews 0 2>&1 | sed -n '/### Rows/,/### By size/p' | tee -a "$LOG"
"$PY" $BM_ROOT/logs/demo_breakdown.py "$runs/$set" "data/synth/$set" 2>&1 | tee -a "$LOG"
log "done"
