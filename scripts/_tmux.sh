#!/usr/bin/env bash
# Shared helper: re-launch the calling script inside a named tmux window (session
# "brandmask") unless already running inside it. Logs go to logs/<name>.log.
# Usage (from a script):  source "$(dirname "$0")/_tmux.sh"; in_tmux_window "<name>" "$@"

in_tmux_window() {
    local name="$1"; shift
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "$root/logs"
    LOG="$root/logs/$name.log"
    if [[ -n "${BM_IN_TMUX:-}" || -n "${BM_NO_TMUX:-}" ]]; then
        return 0
    fi
    if ! command -v tmux >/dev/null; then
        echo "tmux not found; running in the foreground (log: $LOG)"
        return 0
    fi
    tmux has-session -t brandmask 2>/dev/null || tmux new-session -d -s brandmask -n main -c "$root"
    # logs/<name>.running exists while the job runs; a window without it is a finished job
    # waiting for enter, and is replaced.
    local running="$root/logs/$name.running"
    if tmux list-windows -t brandmask -F '#W' | grep -qx "$name"; then
        if [[ -e "$running" ]]; then
            echo "tmux window brandmask:$name is still running (logs/$name.running). Attach: tmux attach -t brandmask" >&2
            exit 1
        fi
        echo "replacing finished tmux window brandmask:$name"
        tmux kill-window -t "brandmask:$name"
    fi
    local cmd
    # Marker first, from the launcher: it exists as soon as this returns (no race with
    # callers that wait on it).
    touch "$running"
    cmd="BM_IN_TMUX=1 $(printf '%q ' "$0" "$@"); rm -f $(printf '%q' "$running"); echo; echo '[finished — press enter to close]'; read -r _"
    # optional CPU pinning / thread caps (scripts/_cpus.sh) and the window prefix carry over into the window
    local v
    for v in BM_CPUS BM_THREADS BM_WIN_PREFIX BM_GPU_LOCK BM_SOFT CL_PREFIX CL_MOVIE_TRAIN CL_MOVIE_TEST BATCH MIN_FREE_GB; do
        [[ -z "${!v:-}" ]] || cmd="$v=$(printf '%q' "${!v}") $cmd"
    done
    tmux new-window -d -t brandmask -n "$name" -c "$root" "bash -lc $(printf '%q' "$cmd")"
    echo "started in tmux window brandmask:$name"
    echo "  follow:  tail -f $LOG"
    echo "  attach:  tmux attach -t brandmask \; select-window -t $name"
    exit 0
}

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"
}
