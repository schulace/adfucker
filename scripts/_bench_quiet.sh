#!/usr/bin/env bash
# Sourced by benchmark scripts. In WSL, quiet_begin paused every other tmux job so a benchmark
# measured an otherwise idle machine. On Windows the jobs are native processes that bash cannot
# suspend, so quiet_begin only reports what else is running (other jobs with logs/*.running);
# benchmark while they are idle, or stop them first. Call it while holding the GPU lock.
quiet_begin() {
    local f others=()
    for f in "$BM_ROOT"/logs/*.running; do
        [[ -e $f ]] || continue
        local n; n=$(basename "$f" .running)
        [[ "$BM_ROOT/logs/$n.log" == "${LOG:-}" ]] && continue
        job_running "$n" && others+=("$n")
    done
    if [[ ${#others[@]} -gt 0 ]]; then
        echo "bench quiet: other jobs still running (timings may be disturbed): ${others[*]}"
    else
        echo "bench quiet: no other jobs running"
    fi
}
quiet_end() { :; }
