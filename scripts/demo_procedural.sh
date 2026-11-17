#!/usr/bin/env bash
# End-to-end smoke test that needs no real logos: procedural stand-in logos ->
# build-library -> eval_all (small clips). Runs in tmux window "demo".
# Usage: scripts/demo_procedural.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window demo "$@"
cargo build --release 2>&1 | tail -n 2 | tee -a "$LOG"
bm=target/release/brandmask
lib=data/library_procedural
log "procedural logos -> data/test_brands"
"$bm" synth-logos --out data/test_brands --n 12 2>&1 | tee -a "$LOG"
log "build library -> $lib"
"$bm" build-library --src data/test_brands --out "$lib" 2>&1 | tee -a "$LOG"
BM_IN_TMUX=1 LOG="$LOG" scripts/eval_all.sh procedural --library "$lib" --clips 6 --frames 30 --size 1280x720 2>&1 | tee -a "$LOG"
