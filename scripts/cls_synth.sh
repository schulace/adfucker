#!/usr/bin/env bash
# Stage-2 classifier experiment: synthesises the training / validation clips (2560x1440,
# 4 frames per clip, default 8-logo distractor pool), ONE synth process at a time (each holds
# ~2 GB of decoded templates; several at once thrash the 15 GB WSL VM).
# Runs in tmux window brandmask:cls-synth, log logs/cls-synth.log. Resumable: synth skips
# clips whose DONE exists.
#   data/synth/cls_train_fg_a  150 clips seed 9101  footage backgrounds (data/footage/frames_train)
#   data/synth/cls_train_fg_b  150 clips seed 9102  footage backgrounds
#   data/synth/cls_train_proc  100 clips seed 9202  procedural backgrounds
#   data/synth/cls_val_fg       40 clips seed 9303  footage backgrounds
#   stage-2 distillation round (run with --set):
#   data/synth/cls_test_fg     800 clips seed 9401  held-out footage (data/footage/frames_test =
#                                                    sorted clips 0-19; frames_train = 20-47)
#   data/synth/cls_train_fg_d 1200 clips seed 9104  footage backgrounds (frames_train)
#   data/synth/cls_train_proc_b 300 clips seed 9204 procedural backgrounds
# Usage: scripts/cls_synth.sh [--bin PATH] [--set NAME:CLIPS:SEED[:fg|:test]]...
#   --set replaces the default list (fg = training footage backgrounds, test = held-out footage
#   backgrounds data/footage/frames_test, else procedural).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window cls-synth "$@"

bin=/home/schulace/prog/adfucker/target/release/brandmask
cpu_lock=/home/schulace/prog/adfucker/logs/cpu.lock
sets=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --bin) bin="$2"; shift 2 ;;
        --set) sets+=("$2"); shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -x "$bin" ]] || { log "no brandmask binary at $bin"; exit 1; }
[[ -d data/footage/frames_train ]] || { log "no data/footage/frames_train"; exit 1; }

synth() {
    local set="$1" clips="$2" seed="$3"; shift 3
    local have; have=$(ls data/synth/"$set"/clip_*/DONE 2>/dev/null | wc -l || true)
    if [[ "$have" -ge "$clips" ]]; then log "$set: all $clips clips done"; return; fi
    log "synth $set: $clips clips seed $seed ($have done); waiting for the CPU lock"
    # heavy local job: exclusive CPU lock shared by all agents (one heavy job at a time)
    flock "$cpu_lock" "$bin" synth --library data/library_bench --out "data/synth/$set" --width 2560 --height 1440 \
        --clips "$clips" --frames 4 --seed "$seed" "$@" 2>&1 | tee -a "$LOG"
}

if [[ ${#sets[@]} -gt 0 ]]; then
    for s in "${sets[@]}"; do
        IFS=: read -r name clips seed bg <<<"$s"
        case "$bg" in
            fg) synth "$name" "$clips" "$seed" --backgrounds data/footage/frames_train ;;
            test)
                [[ -d data/footage/frames_test ]] || { log "no data/footage/frames_test"; exit 1; }
                synth "$name" "$clips" "$seed" --backgrounds data/footage/frames_test ;;
            *) synth "$name" "$clips" "$seed" ;;
        esac
    done
    log "done"
    exit 0
fi
synth cls_train_fg_a 150 9101 --backgrounds data/footage/frames_train
synth cls_train_fg_b 150 9102 --backgrounds data/footage/frames_train
synth cls_train_proc 100 9202
synth cls_val_fg 40 9303 --backgrounds data/footage/frames_train
log "done"
