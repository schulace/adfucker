#!/usr/bin/env bash
# Builds the parity fixture of the Rust stage-2 classifier (ml/cls_parity_fixture.py, Windows
# venv, CPU only): clean brand crops of cls_test_fg with frame boxes and the Python
# evaluation's 48 px model inputs, into %USERPROFILE%\brandmask-ml\cls_cache\parity.
# Used by `brandmask classify-eval` and the ignored parity test of brandmask-classify.
#
# Usage: scripts/cls_parity_fixture.sh [--n N]      (default: every clean brand crop)
# Runs in tmux window s2b-fixture; log: logs/s2b-fixture.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window s2b-fixture "$@"

n=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --n) n="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
[[ -x "$py" ]] || { log "no venv at $py"; exit 1; }
# Windows cannot follow the worktree's data/ symlinks: pass their targets.
w() { wslpath -w "$(readlink -f "$1")"; }
rc=0
log "parity fixture (n=$n) -> $WIN_HOME/brandmask-ml/cls_cache/parity"
"$py" "$(w ml/cls_parity_fixture.py)" --cache "$(w "$WIN_HOME/brandmask-ml/cls_cache/cls_test_fg")" \
    --synth "$(w data/synth/cls_test_fg)" --library "$(w data/library_bench)" \
    --out "$(wslpath -w "$WIN_HOME/brandmask-ml/cls_cache")\\parity" --n "$n" 2>&1 | sed -u 's/\r$//' | tee -a "$LOG" || rc=$?
log "done (exit $rc)"
