#!/usr/bin/env bash
# Builds the broader eval set (more clips, brands and surfaces than data/synth/bench):
#   data/synth/eval2_fg    2560x1440, library logos on real footage (data/footage/frames)
#   data/synth/eval2_proc  2560x1440, library logos on procedural backgrounds
# Seeds differ from bench (1), calibration (404/505) and proposal training (101/202/303).
# Resumable (finished clips are skipped). Runs in tmux window "eval2".
# Usage: scripts/prep_eval2.sh [--clips-fg N] [--clips-proc N] [--frames N]
# Log: logs/eval2.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window eval2 "$@"

clips_fg=20; clips_proc=8; frames=10
while [[ $# -gt 0 ]]; do
    case "$1" in
        --clips-fg) clips_fg="$2"; shift 2 ;;
        --clips-proc) clips_proc="$2"; shift 2 ;;
        --frames) frames="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
log "eval2: fg $clips_fg + proc $clips_proc clips x $frames frames at 2560x1440"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask
"$bm" synth --library data/library_bench --out data/synth/eval2_fg --backgrounds data/footage/frames --clips "$clips_fg" --frames "$frames" --seed 606 2>&1 | tail -n 1 | tee -a "$LOG"
"$bm" synth --library data/library_bench --out data/synth/eval2_proc --clips "$clips_proc" --frames "$frames" --seed 707 2>&1 | tail -n 1 | tee -a "$LOG"
log "done"
