#!/usr/bin/env bash
# Tracking comparison for run2: each variant runs run2 (masks only, real GPU, under the GPU lock)
# on the long synth sets, then brandmask eval; scripts/track_compare.py tabulates the variants.
# Usage: scripts/track_e2e.sh NAME VARIANT... where VARIANT is LABEL=BINARY[:RUN2 ARGS] with
# the args comma-separated, e.g.
#   scripts/track_e2e.sh flow1 base=target/release/brandmask-base.exe \
#       block=target/release/brandmask.exe:--track,block kp=target/release/brandmask.exe:--track,region-kp
#   -> $BM_ROOT/data/runs/track-NAME/<label>/<set>(-eval)/, window brandmask:track-NAME,
#      log logs/track-NAME.log. Resumable: run2 skips finished clips (DONE), eval reruns.
# SETS overrides the sets (default "demo_long eval_long_fg").
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window "track-$1" "$@"
name="$1"; shift
runs=$BM_ROOT/data/runs/track-$name
sets=${SETS:-demo_long eval_long_fg}
for v in "$@"; do
    label=${v%%=*}; rest=${v#*=}
    bin=${rest%%:*}; args=()
    [[ $rest == *:* ]] && IFS=, read -r -a args <<< "${rest#*:}"
    for set in $sets; do
        out="$runs/$label/$set"
        log "$label on $set ($bin ${args[*]:-}): waiting for the GPU lock"
        # A failed run (e.g. a GPU device loss) is logged and its eval skipped; the others go on.
        if ! with_gpu_lock "$bin" run2 --input "data/synth/$set" --out "$out" --masks-only "${args[@]}" 2>&1 | tr -d '\r' | grep -E "ms/frame|rror" | tee -a "$LOG"; then
            log "FAILED: $label on $set"
            continue
        fi
        target/release/brandmask.exe eval --gt "data/synth/$set" --pred "$out" --out "$out-eval" --previews 0 2>&1 | tr -d '\r' | tail -n 2 | tee -a "$LOG"
    done
done
"$PY" scripts/track_compare.py "$runs" 2>&1 | tee -a "$LOG"
log "done"
