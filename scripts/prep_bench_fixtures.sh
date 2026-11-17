#!/usr/bin/env bash
# Builds the inputs for `cargo bench` (no timing here — benchmarks live in crates/cli/benches):
#   data/library_bench       library built from the real fetched logos
#   data/synth/bench         1440p synthetic clips composited from the real fetched logos
# Runs in tmux window "bench-fixtures"; library builds and synth clips resume where they stopped.
#
# Usage: scripts/prep_bench_fixtures.sh [--src DIR] [--clips N] [--frames N] [--size WxH] [--seed N]
#   --src DIR   logo sources (default data/brands_bench, a checksum-verified snapshot of data/brands)
# Log: logs/bench-fixtures.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window bench-fixtures "$@"

src=data/brands_bench; clips=4; frames=30; size=2560x1440; seed=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --src) src="$2"; shift 2 ;;
        --clips) clips="$2"; shift 2 ;;
        --frames) frames="$2"; shift 2 ;;
        --size) size="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
w="${size%x*}"; h="${size#*x}"

log "bench fixtures: src=$src clips=$clips frames=$frames size=${w}x${h} seed=$seed"
cargo build --release 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask

log "library -> data/library_bench"
"$bm" build-library --src "$src" --out data/library_bench 2>&1 | tail -n 3 | tee -a "$LOG"
log "synth -> data/synth/bench"
"$bm" synth --library data/library_bench --out data/synth/bench --seed "$seed" --clips "$clips" --frames "$frames" --width "$w" --height "$h" 2>&1 | tail -n 2 | tee -a "$LOG"
log "done. now: cargo bench -p brandmask-cli"
