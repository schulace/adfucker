#!/usr/bin/env bash
# Curved-surface eval set: only cylinder and cloth logos, at least 80 px, 2560x1440.
#   data/synth/eval_curved_fg    on real footage   data/synth/eval_curved_proc  procedural
# Resumable. Runs in tmux window "eval-curved". Log: logs/eval-curved.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window eval-curved "$@"
log "eval-curved: 16 fg + 8 proc clips x 8 frames, p_flat 0, min_px 80"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask
"$bm" synth --library data/library_bench --out data/synth/eval_curved_fg --backgrounds data/footage/frames --clips 16 --frames 8 --seed 808 --p-flat 0 --min-px 80 2>&1 | tail -n 1 | tee -a "$LOG"
"$bm" synth --library data/library_bench --out data/synth/eval_curved_proc --clips 8 --frames 8 --seed 909 --p-flat 0 --min-px 80 2>&1 | tail -n 1 | tee -a "$LOG"
log "done"
