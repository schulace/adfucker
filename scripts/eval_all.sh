#!/usr/bin/env bash
# synth -> run -> eval on synthetic clips, in tmux window "eval-<name>", resumable.
# Each stage skips clips already finished (DONE markers), so re-running the same command
# after an interruption continues where it stopped.
#
# Usage: scripts/eval_all.sh [name] [options]
#   --library DIR     built library            (default data/library_built)
#   --seed N          synth seed               (default 1)
#   --clips N         number of clips          (default 50)
#   --frames N        frames per clip          (default 60)
#   --size WxH        resolution               (default 2560x1440)
#   --backgrounds DIR background clip dirs     (default: procedural)
#   --profile FILE    policy profile           (default: mask everything)
# Outputs: data/synth/<name>/, data/runs/<name>/, reports/<name>/{metrics.md,previews/}
# Log: logs/eval-<name>.log
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:-default}"
[[ $# -gt 0 ]] && shift
source scripts/_tmux.sh
in_tmux_window "eval-$name" "$name" "$@"

library=data/library_built; seed=1; clips=50; frames=60; size=2560x1440; backgrounds=""; profile=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --library) library="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        --clips) clips="$2"; shift 2 ;;
        --frames) frames="$2"; shift 2 ;;
        --size) size="$2"; shift 2 ;;
        --backgrounds) backgrounds="$2"; shift 2 ;;
        --profile) profile="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
w="${size%x*}"; h="${size#*x}"
synth="data/synth/$name"; run="data/runs/$name"; report="reports/$name"

log "eval_all '$name': library=$library seed=$seed clips=$clips frames=$frames size=${w}x${h}"
cargo build --release 2>&1 | tail -n 3 | tee -a "$LOG"
bm=target/release/brandmask
[[ -f "$library/library.json" ]] || { log "no library at $library — run build-library first (or scripts/demo_procedural.sh)"; exit 1; }

log "stage 1/3: synth -> $synth"
extra=(); [[ -n "$backgrounds" ]] && extra+=(--backgrounds "$backgrounds")
"$bm" synth --library "$library" --out "$synth" --seed "$seed" --clips "$clips" --frames "$frames" --width "$w" --height "$h" "${extra[@]}" 2>&1 | tee -a "$LOG"

log "stage 2/3: run -> $run"
extra=(); [[ -n "$profile" ]] && extra+=(--profile "$profile")
"$bm" run --library "$library" --input "$synth" --out "$run" --masks-only "${extra[@]}" 2>&1 | tee -a "$LOG"

log "stage 3/3: eval -> $report"
"$bm" eval --gt "$synth" --pred "$run" --out "$report" 2>&1 | tee -a "$LOG"
log "done. metrics: $report/metrics.md  previews: $report/previews/"
