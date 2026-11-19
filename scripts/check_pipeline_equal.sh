#!/usr/bin/env bash
# Runs `brandmask run` serial (--serial) and pipelined (default) on the same input and checks
# that the outputs are byte-identical: masks/*.png, frames/*.png (unless --masks-only),
# masked.mp4 (--video), detections.jsonl; timing.json is ignored. Both runs must also end the
# same way: a failing input must fail in both (not hang: each run gets a timeout).
#
# Usage: scripts/check_pipeline_equal.sh [--name N] [--out DIR] [--timeout S] [--bin PATH] INPUT [run args...]
#   --name    job / job window name (default pipe-check-<basename INPUT>)
#   --out     output root (default data/runs/<name>; serial/ and pipelined/ in it)
#   --timeout seconds per run before it counts as hung (default 3600)
#   --bin     brandmask binary (default target/release/brandmask, built / brought up to date)
#   INPUT     synth root (clip_* dirs), PNG frame dir or video file
#   run args  passed to both runs, e.g. --library data/library_bench --proposal M.json
#             --scores C.json --keyframe-every 5 --masks-only --work-side 1280
# Options, not environment variables: the job-window relaunch does not inherit the caller's
# environment. Runs in job window <name> (BM_NO_WINDOW=1: foreground). Log: logs/<name>.log,
# last line "PASS ..." or "FAIL ...". Exit status 0 only on PASS.
set -euo pipefail
cd "$(dirname "$0")/.."
all=("$@")
name=""; out=""; limit=3600; bin=target/release/brandmask
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) name="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --timeout) limit="$2"; shift 2 ;;
        --bin) bin="$2"; shift 2 ;;
        *) break ;;
    esac
done
input="${1:?usage: scripts/check_pipeline_equal.sh [--name N] [--out DIR] [--timeout S] [--bin PATH] INPUT [run args...]}"
shift
name="${name:-pipe-check-$(basename "$input")}"
source scripts/_job.sh
in_job_window "$name" "${all[@]}"

out="${out:-data/runs/$name}"
[[ -n "$out" && "$out" != "/" ]] || { log "bad output root '$out'"; exit 2; }
if [[ "$bin" == target/release/brandmask ]]; then
    log "building $bin"
    cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
fi
[[ -x "$bin" ]] || { log "no brandmask binary at $bin"; exit 2; }
log "check_pipeline_equal '$name': bin=$bin input=$input out=$out args: $*"

# run_mode MODE [flags...]: fresh run into $out/MODE; sets status_MODE (124 = timed out).
run_mode() {
    local mode="$1"; shift
    rm -rf "${out:?}/$mode"
    mkdir -p "$out/$mode"
    log "run $mode"
    local st=0
    # --foreground: stays in the window's process group, so killing the window stops the run.
    timeout --foreground "$limit" "$bin" run --input "$input" --out "$out/$mode" --force "$@" >"$out/$mode.log" 2>&1 || st=$?
    tail -n 3 "$out/$mode.log" | sed 's/^/    /' | tee -a "$LOG"
    log "$mode exit status $st"
    printf -v "status_$mode" '%s' "$st"
}

run_mode serial --serial "$@"
run_mode pipelined "$@"

fail=()
if [[ "$status_serial" == 124 || "$status_pipelined" == 124 ]]; then
    fail+=("timed out after ${limit}s (hang?): serial $status_serial, pipelined $status_pipelined")
fi
if [[ "$status_serial" != "$status_pipelined" ]]; then
    fail+=("exit status differs: serial $status_serial, pipelined $status_pipelined")
fi
files=$(cd "$out/serial" && find . -type f ! -name timing.json | wc -l)
if ! diff -rq -x timing.json "$out/serial" "$out/pipelined" | tee -a "$LOG"; then
    fail+=("outputs differ (see the diff lines above)")
fi
masks=$(find "$out/serial" -path '*/masks/*.png' | wc -l)
frames=$(find "$out/serial" -path '*/frames/*.png' | wc -l)
if [[ ${#fail[@]} -eq 0 ]]; then
    log "PASS $name: $files files identical ($masks masks, $frames frames), exit status $status_serial in both"
else
    for f in "${fail[@]}"; do log "  $f"; done
    log "FAIL $name"
    exit 1
fi
