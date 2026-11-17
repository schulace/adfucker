#!/usr/bin/env bash
# Stage-2 classifier: renders rendered training views of every library variant (ml/cls_refs.py,
# Windows venv, CPU only) into %USERPROFILE%\brandmask-ml\cls_cache\<NAME> (directory form:
# crops.npy + variant.npy). Skips if the output exists.
# Runs in tmux window brandmask:cls-views, log logs/cls-views.log.
# Usage: scripts/cls_views.sh --views N --seed S --name NAME [--workers 8]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_cpus.sh
in_tmux_window cls-views "$@"

views=""; seed=""; name=""; workers=8
while [[ $# -gt 0 ]]; do
    case "$1" in
        --views) views="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        --name) name="$2"; shift 2 ;;
        --workers) workers="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -n "$views" && -n "$seed" && -n "$name" ]] || { log "need --views, --seed and --name"; exit 2; }
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
out="$WIN_HOME/brandmask-ml/cls_cache/$name"
w() { wslpath -w "$1"; }
if [[ -d "$out" ]]; then log "have $out"; exit 0; fi
workers=$(cap "$workers")
log "render $views views per variant, seed $seed -> $out ($workers workers${BM_CPUS:+, CPUs $BM_CPUS})"
pinned "$py" $(winpin) "$(w ml/cls_refs.py)" --library "$(w data/library_bench)" --footage "$(w data/footage/frames)" \
    --frames-train "$(w data/footage/frames_train)" --out "$(w "$out")" --views "$views" --seed "$seed" \
    --workers "$workers" 2>&1 | sed -u 's/\r$//' | tee -a "$LOG"
[[ -d "$out" ]] || { log "rendering failed (no $out)"; exit 1; }
log "done"
