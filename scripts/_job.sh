#!/usr/bin/env bash
# Shared helpers for jobs on Windows (Git Bash). Source from a script:
#   source "$(dirname "$0")/_job.sh"; in_job_window "<name>" "$@"
#
# Job windows: in_job_window re-launches the calling script in a tab named <name> of the Windows
# Terminal window "brandmask" (the tmux replacement: the tab is owned by Windows Terminal, so the
# job survives the shell or Claude session that started it). Log: logs/<name>.log; while the job
# runs, logs/<name>.running holds its bash pid. BM_NO_WINDOW=1 (or BM_NO_TMUX=1): run in the
# foreground instead. Without Windows Terminal: nohup in the background.
#
# Also: BM_ROOT, WIN_HOME, PY (training venv python), w PATH (Windows form), log, job_running,
# wait_job, c_free_gb, the GPU lock (gpu_lock_acquire / gpu_lock_release / with_gpu_lock) and
# gpu_env (DX12 environment for brandmask.exe).

BM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_HOME="$(cygpath -u "$USERPROFILE")"
PY="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
export PYTHONUNBUFFERED=1
# Python warnings are plain-text lines; jobs report through the claudash relay in logfmt only.
export PYTHONWARNINGS=ignore
w() { cygpath -w "$1"; }

# Variables carried into the job's tab (the tab does not inherit this shell's environment).
BM_CARRY_VARS=(BM_CPUS BM_THREADS BM_WIN_PREFIX BM_GPU_LOCK BM_SOFT CL_PREFIX CL_MOVIE_TRAIN CL_MOVIE_TEST BATCH MIN_FREE_GB
    GT_PACK PACK RUN OLD OLD_RESULTS BEFORE_ARGS BENCH_WINDOW WGPU_ADAPTER_NAME WGPU_DX12_COMPILER RUST_LOG RUST_BACKTRACE
    CLAUDASH_OWNER CLAUDASH_URL CLAUDASH_GPU)

job_running() {
    local f="$BM_ROOT/logs/$1.running" pid
    [[ -f $f ]] || return 1
    pid=$(cat "$f" 2>/dev/null || true)
    [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null
}

wait_job() {
    # give a just-launched tab a moment to write its pid
    local i
    for ((i = 0; i < 30; i++)); do [[ -s "$BM_ROOT/logs/$1.running" ]] && break; sleep 1; done
    while job_running "$1"; do sleep 30; done
}

in_job_window() {
    local name="$1"; shift
    mkdir -p "$BM_ROOT/logs"
    LOG="$BM_ROOT/logs/$name.log"
    local running="$BM_ROOT/logs/$name.running"
    if [[ -n "${BM_IN_WINDOW:-}" ]]; then
        echo $$ > "$running"
        trap 'rm -f "'"$running"'"' EXIT
        return 0
    fi
    [[ -n "${BM_NO_WINDOW:-}${BM_NO_TMUX:-}" ]] && return 0
    if job_running "$name"; then
        echo "job $name is still running (pid $(cat "$running")); log: logs/$name.log" >&2
        exit 1
    fi
    # The launcher is a script file: wt.exe splits its command line at every ';'.
    local launcher="$BM_ROOT/logs/.launch-$name.sh" v
    {
        echo "cd $(printf '%q' "$BM_ROOT")"
        for v in "${BM_CARRY_VARS[@]}"; do
            [[ -z "${!v:-}" ]] || echo "export $v=$(printf '%q' "${!v}")"
        done
        echo "export BM_IN_WINDOW=1"
        echo "printf '\\033]0;%s\\007' $(printf '%q' "$name")"
        echo "$(printf '%q ' "$(cd "$(dirname "$0")" && pwd)/$(basename "$0")" "$@")"
        echo "rc=\$?"
        echo "echo; echo \"[finished, exit \$rc - press enter to close]\"; read -r _"
    } > "$launcher"
    rm -f "$running"
    if command -v wt.exe >/dev/null; then
        wt.exe -w brandmask new-tab --title "$name" --suppressApplicationTitle "$(cygpath -w /usr/bin/bash)" -l "$(w "$launcher")"
        echo "started in Windows Terminal window 'brandmask', tab $name"
    else
        nohup bash -l "$launcher" < /dev/null > /dev/null 2>&1 &
        echo "started in the background (no Windows Terminal)"
    fi
    echo "  follow:  tail -f logs/$name.log"
    exit 0
}

# log MSG...: one logfmt record (ts, level, msg), the form the claudash relay parses (ml/dash.py).
log() {
    local m="$*"
    m=${m//\"/\'}
    printf 'ts=%s level=info msg="%s"\n' "$(date '+%FT%T')" "$m" | tee -a "$LOG"
}

c_free_gb() { df -BG --output=avail /c | tail -n 1 | tr -dc '0-9'; }

# ---- GPU lock: one GPU job at a time (replaces flock logs/gpu.lock) ----------------------------
# A directory lock, logs/gpu.lock.d, with the holder's pid and job in logs/gpu.lock.d/owner; a
# holder whose pid is gone is stale and taken over. BM_GPU_LOCK: another lock path (accuracy-only
# runs next to a long GPU job); BM_GPU_LOCK=none or BM_SOFT=1: no lock.
gpu_lock_dir() {
    local l=${BM_GPU_LOCK:-$BM_ROOT/logs/gpu.lock}
    [[ $l == none || $l == /dev/null || ${BM_SOFT:-0} == 1 ]] && return 1
    echo "$l.d"
}
gpu_lock_acquire() {
    local d owner pid said=0
    d=$(gpu_lock_dir) || return 0
    # Written for callers under `set -e`: no bare failing command substitutions or && chains.
    local age
    until mkdir "$d" 2>/dev/null; do
        owner=$(cat "$d/owner" 2>/dev/null || true)
        pid=${owner%% *}
        if [[ -n $pid ]] && ! kill -0 "$pid" 2>/dev/null; then
            echo "GPU lock: taking over the stale lock of '$owner'" >&2
            rm -rf "$d"
            continue
        fi
        if [[ -z $owner ]]; then
            # owner not written yet (just created), or a crash between mkdir and the write:
            # stale once the directory is older than 10 s and still has no owner
            sleep 2
            owner=$(cat "$d/owner" 2>/dev/null || true)
            age=$(( $(date +%s) - $(stat -c %Y "$d" 2>/dev/null || date +%s) ))
            if [[ -z $owner && $age -gt 10 ]]; then
                rm -rf "$d"
            fi
            continue
        fi
        if [[ $said != 1 ]]; then
            echo "GPU lock held by '$owner'; waiting" >&2
            said=1
        fi
        sleep 5
    done
    echo "$$ ${LOG:+$(basename "$LOG" .log)} $(date '+%F %T')" > "$d/owner"
}
gpu_lock_release() {
    local d owner
    d=$(gpu_lock_dir) || return 0
    owner=$(cat "$d/owner" 2>/dev/null || true)
    if [[ ${owner%% *} == "$$" ]]; then rm -rf "$d"; fi
    return 0
}
# with_gpu_lock CMD...: run CMD holding the GPU lock; returns CMD's status.
#
# With the claudash dashboard up (claudash health), the lock is an exclusive claudash lease on resource
# $CLAUDASH_GPU (gpu0), visible and queued in its UI: acquired (waiting up to 48 h), renewed every
# minute while this shell lives (if the job dies, the lease expires 5 min later), released after CMD.
# When CMD is a program (not a shell function), it also runs through `claudash relay run` as run
# brandmask/<job>-<MMDD-HHMM>: its output passes through unchanged, its key=value lines (ml/dash.py: epoch /
# epoch_total, step / step_total, losses, validation metrics) become metric series and progress bars, and
# the relay samples its process metrics (GPU, memory, CPU). The lease is held by that run.
# Without claudash, the directory lock above.
CLAUDASH_GPU=${CLAUDASH_GPU:-gpu0}
with_gpu_lock() {
    local rc=0 lease="" renewer holder note
    if ! gpu_lock_dir >/dev/null; then "$@"; return; fi  # BM_SOFT=1 / BM_GPU_LOCK=none: no lock
    if command -v claudash >/dev/null 2>&1 && claudash health >/dev/null 2>&1; then
        local run cmd=("$@")
        run="$(basename "${LOG:-shell-$$}" .log)-$(date +%m%d-%H%M)"
        holder="brandmask/$run"
        note="${*:1}"; note=${note:0:160}
        if [[ -n ${CLAUDASH_RUN:-} ]]; then
            # already inside a relay run (the whole job runs under `claudash relay run`): its lines
            # reach the relay through it; hold the lease as that run, don't nest another
            holder=$CLAUDASH_RUN
        elif [[ $(type -t "$1") == file ]]; then
            cmd=(claudash relay run --source brandmask --run "$run" --expect 2m -- "$@")
        fi
        # The server can be slow to answer (the acquire call then fails with "can't reach the claudash
        # server ... timed out"): retry until the lease is granted, never fall back to another lock while
        # the server is up (other jobs hold only the lease). Fall back only once health fails.
        local err tries=0
        while :; do
            err=$(mktemp)
            lease=$(claudash relay acquire --exclusive --timeout 48h --ttl 5m --note "$note" --holder "$holder" "$CLAUDASH_GPU" 2>"$err") || lease=""
            if [[ $lease =~ ^[0-9]+$ ]]; then rm -f "$err"; break; fi
            tries=$((tries + 1))
            printf 'level=warn msg="claudash lease on %s not granted, retrying" try=%d error="%s"\n' "$CLAUDASH_GPU" "$tries" \
                "$(tr -d '"\r' < "$err" | tr '\n' ' ' | cut -c1-200)" >&2
            rm -f "$err"
            if ! claudash health >/dev/null 2>&1 && ! { sleep 10; claudash health >/dev/null 2>&1; }; then
                lease=""
                break
            fi
            sleep 10
        done
        if [[ $lease =~ ^[0-9]+$ ]]; then
            ( while sleep 60 && kill -0 $$ 2>/dev/null; do claudash relay renew "$lease" >/dev/null 2>&1 || true; done ) &
            renewer=$!
            # the directory lock too: a job that had to fall back (server down) still excludes this one
            gpu_lock_acquire
            "${cmd[@]}" || rc=$?
            gpu_lock_release
            kill "$renewer" 2>/dev/null || true
            wait "$renewer" 2>/dev/null || true
            claudash relay release "$lease" >/dev/null 2>&1 || true
            return $rc
        fi
        printf 'level=warn msg="claudash server down; using the directory lock only"\n' >&2
    fi
    gpu_lock_acquire
    "$@" || rc=$?
    gpu_lock_release
    return $rc
}

# ---- GPU environment --------------------------------------------------------------------------
# Native DX12 with the Windows SDK's DXC (scripts/_windows.sh win_dxc puts it next to the binary).
# BM_SOFT=1: WARP, the DX12 software adapter (accuracy only, slow).
export WGPU_BACKEND=dx12
export WGPU_DX12_COMPILER="${WGPU_DX12_COMPILER:-dxc}"
if [[ ${BM_SOFT:-0} == 1 ]]; then
    export WGPU_ADAPTER_NAME="Microsoft Basic Render Driver"
fi
gpu_env=(env)

# ---- NAS movie share --------------------------------------------------------------------------
# Movie backgrounds (synth --movies) stream from the NAS share mounted as M: by SSHFS-Win
# (read-only use; key login as shoeless with %USERPROFILE%\.ssh\id_rsa). Movie lists and clip.json
# sources are M:/... paths. movie_mount: mounts M: if it is not there.
MOVIES_DRIVE=M:
MOVIES_UNC='\\sshfs.kr\shoeless@192.168.1.14\media\Plex\Movies'
movie_mount() {
    [[ -d /m && -n "$(ls /m 2>/dev/null | head -n 1)" ]] && return 0
    log "mount $MOVIES_DRIVE ($MOVIES_UNC)"
    MSYS_NO_PATHCONV=1 net use "$MOVIES_DRIVE" "$MOVIES_UNC" > /dev/null 2>&1 \
        || MSYS_NO_PATHCONV=1 "/c/Program Files (x86)/WinFsp/bin/launchctl-x64.exe" start sshfs.kr movies "${MOVIES_UNC#\\}" "$MOVIES_DRIVE" > /dev/null 2>&1 || true
    sleep 2
    [[ -d /m && -n "$(ls /m 2>/dev/null | head -n 1)" ]] || { log "movie share not mounted at $MOVIES_DRIVE"; return 1; }
}
