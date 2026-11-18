#!/usr/bin/env bash
# Stage-1 segmenter training data: synth sets with distractor silhouettes (gt_dist), more
# distractor templates (400) and up to 4 distractors per clip, 4 frames per clip at 2560x1440.
# Foreground sets use the training footage (data/footage/frames_train, clips 20-47); held-out
# footage (frames_test, clips 0-19) stays out of training.
#
# Usage: scripts/seg_synth.sh [--set NAME:CLIPS:SEED[:fg]] ...
#   default: s1_train_fg:1600:1101:fg s1_train_proc:400:1202 s1_val_fg:60:1303:fg
# Resumable (finished clips are skipped). Runs in tmux window s1-synth, log logs/s1-synth.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window s1-synth "$@"

sets=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --set) sets+=("$2"); shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ ${#sets[@]} -gt 0 ]] || sets=(s1_train_fg:1600:1101:fg s1_train_proc:400:1202 s1_val_fg:60:1303:fg)

log "build brandmask (release)"
cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
bm=target/release/brandmask
for s in "${sets[@]}"; do
    IFS=: read -r name clips seed kind <<<"$s"
    out=data/synth/$name
    mkdir -p "$out"
    have=$(find "$out" -maxdepth 2 -name DONE -path "*/clip_*" 2>/dev/null | wc -l || true)
    if [[ "$have" -ge "$clips" ]]; then log "$name: all $clips clips done"; continue; fi
    bg=()
    [[ "$kind" == fg ]] && bg=(--backgrounds data/footage/frames_train)
    log "$name: $clips clips, seed $seed ${bg[*]:-(procedural backgrounds)}"
    "$bm" synth --library data/library_bench --out "$out" --clips "$clips" --frames 4 --seed "$seed" \
        --distractors 400 --distractors-max 4 "${bg[@]}" 2>&1 | tee -a "$LOG"
    have=$(find "$out" -maxdepth 2 -name DONE -path "*/clip_*" 2>/dev/null | wc -l || true)
    [[ "$have" -ge "$clips" ]] || { log "$name: only $have of $clips clips FAILED"; exit 1; }
done
log "done"
