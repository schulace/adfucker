#!/usr/bin/env bash
# Finds hub descriptors (library index entries that keep matching plain background) on the
# Windows GPU and writes a hub mask (brandmask prune-index). Uses footage clips after the
# first SKIP (those backgrounds are used by the calibration / eval2 synth clips).
# The mask is NOT installed: copy <out>/hub_mask.bin into the library directory to use it.
# Runs in tmux window "prune". Usage: scripts/prune_windows.sh [--library DIR] [--skip N]
#   [--frames-per-clip N] [--max-hits N] [--max-frac F] [--out DIR]
# Log: logs/prune.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window prune "$@"

library=data/library_bench; skip=20; per_clip=8; max_hits=4; max_frac=0.5; out=data/models/hub_mask_bench
while [[ $# -gt 0 ]]; do
    case "$1" in
        --library) library="$2"; shift 2 ;;
        --skip) skip="$2"; shift 2 ;;
        --frames-per-clip) per_clip="$2"; shift 2 ;;
        --max-hits) max_hits="$2"; shift 2 ;;
        --max-frac) max_frac="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
log "prune: library=$library skip=$skip per_clip=$per_clip max_hits=$max_hits max_frac=$max_frac out=$out"
win_init
win_sync_sources
win_sync_data "$library"
mapfile -t clips < <(ls -d data/footage/frames/*/ | sort | tail -n +$((skip + 1)))
mkdir -p "$WIN_DEST/data/footage/frames"
for c in "${clips[@]}"; do rsync -a "${c%/}" "$WIN_DEST/data/footage/frames/"; done
log "synced ${#clips[@]} background clips"
win_wait_msvc
WGPU_ADAPTER_NAME=geforce win_cargo run --release -q -p brandmask-cli -- prune-index --library "$library" --backgrounds data/footage/frames --skip-clips 0 --frames-per-clip "$per_clip" --max-hits "$max_hits" --max-frac "$max_frac" --out "$out" 2>&1 | tr -d '\r' | tee -a "$LOG"
mkdir -p "$out"
cp "$WIN_DEST/$out/hub_mask.bin" "$out/hub_mask.bin"
log "done: $out/hub_mask.bin"
