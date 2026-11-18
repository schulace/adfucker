# Sourced by benchmark scripts. quiet_begin pauses (SIGSTOP) the WSL processes of every other
# tmux window in session brandmask, so a benchmark measures an otherwise idle machine (CPU and,
# above all, disk: synthesis writes made decode 25x slower). Call it only while holding
# logs/gpu.lock, so no paused job holds the GPU. quiet_end resumes them; quiet_begin installs it
# as an EXIT trap, and the lock watchdog (logs/lockwatch.sh) resumes anything left paused when no
# benchmark holds the GPU. Windows processes started through interop keep running (only their
# WSL side pauses). Paused pids: logs/bench-paused.pids.
QUIET_PIDS=/home/schulace/prog/adfucker/logs/bench-paused.pids
_quiet_tree() { pstree -p "$1" 2>/dev/null | grep -o '([0-9]*)' | tr -d '()'; }
quiet_begin() {
    local own="" root p
    [[ -n ${TMUX_PANE:-} ]] && own=$(tmux display -p -t "$TMUX_PANE" '#{pane_pid}' 2>/dev/null)
    : > "$QUIET_PIDS"
    for root in $(tmux list-windows -t brandmask -F '#{pane_pid}' 2>/dev/null); do
        [[ $root == "$own" ]] && continue
        # Never pause the tree we run in (e.g. when started outside tmux by a window's job).
        _quiet_tree "$root" | grep -qx "$$" && continue
        for p in $(_quiet_tree "$root"); do
            [[ $p == "$root" ]] && continue
            kill -STOP "$p" 2>/dev/null && echo "$p" >> "$QUIET_PIDS"
        done
    done
    trap quiet_end EXIT
    echo "bench quiet: paused $(grep -c . "$QUIET_PIDS") processes of other windows"
}
quiet_end() {
    [[ -f $QUIET_PIDS ]] || return 0
    local p
    while read -r p; do kill -CONT "$p" 2>/dev/null; done < "$QUIET_PIDS"
    rm -f "$QUIET_PIDS"
}
