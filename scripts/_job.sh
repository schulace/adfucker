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
# Also: BM_ROOT, WIN_HOME, ML_HOME (venv and training caches), PY (python through uv: scripts/py), w PATH (Windows form), log, job_running,
# wait_job, c_free_gb, the GPU lock (gpu_lock_acquire / gpu_lock_release / with_gpu_lock) and
# gpu_env (DX12 environment for brandmask.exe).

BM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIN_HOME="$(cygpath -u "$USERPROFILE")"
# The ML side (gitignored): uv environment brandmask-ml/venv and the training caches.
ML_HOME="${BM_ML_HOME:-$BM_ROOT/brandmask-ml}"  # BM_ML_HOME: another cache root (smoke tests)
PY="$BM_ROOT/scripts/py"
export PYTHONUNBUFFERED=1
w() { cygpath -w "$1"; }

# Variables carried into the job's tab (the tab does not inherit this shell's environment).
BM_CARRY_VARS=(BM_CPUS BM_GPU_SHARED BM_GPU_PRIORITY BM_THREADS BM_WIN_PREFIX BM_GPU_LOCK BM_SOFT CL_PREFIX CL_MOVIE_TRAIN CL_MOVIE_TEST BATCH MIN_FREE_GB
    GT_PACK PACK RUN OLD OLD_RESULTS BEFORE_ARGS BENCH_WINDOW WGPU_ADAPTER_NAME WGPU_DX12_COMPILER RUST_LOG RUST_BACKTRACE
    CLAUDASH_OWNER CLAUDASH_URL CLAUDASH_GPU CLAUDE_CODE_SESSION_ID RIGHT_ARGS SUFFIX CAP BM_GOAL BIN_LEFT BIN_RIGHT
    BM_BIN CLS_CACHE CL_TRAIN_CLIPS CL_VAL_CLIPS CL_TEST_FG CL_FOOT_TRAIN CL_FOOT_TEST)

job_running() {
    local f="$BM_ROOT/logs/$1.running" pid
    [[ -f $f ]] || return 1
    pid=$(cat "$f" 2>/dev/null || true)
    [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null
}

# stop_job NAME: stops a running job cleanly. Its processes are killed leaves first, but never the
# claudash relay processes (`relay run` / `relay lock`): they see their command end, then release their
# GPU lease and close their run, so no lease is left to expire. Works from the job's pid file, never by
# matching command lines (which can match the caller's own shell).
stop_job() {
    local f="$BM_ROOT/logs/$1.running" pid wpid
    pid=$(cat "$f" 2>/dev/null || true)
    if [[ -z $pid ]] || ! kill -0 "$pid" 2>/dev/null; then echo "job $1 is not running"; return 0; fi
    wpid=$(cat "/proc/$pid/winpid" 2>/dev/null || true)
    [[ -n $wpid ]] || { echo "no Windows pid for job $1 (msys pid $pid)" >&2; return 1; }
    powershell.exe -NoProfile -Command "
        \$all = Get-CimInstance Win32_Process
        function Kill-Tree([int]\$p) {
            foreach (\$c in (\$all | Where-Object { \$_.ParentProcessId -eq \$p })) { Kill-Tree \$c.ProcessId }
            \$proc = \$all | Where-Object { \$_.ProcessId -eq \$p }
            if (\$proc -and \$proc.Name -ne 'claudash.exe') { Stop-Process -Id \$p -Force -ErrorAction SilentlyContinue; 'stopped ' + \$proc.Name + ' ' + \$p }
        }
        Kill-Tree $wpid" | tr -d '\r'
    rm -f "$f"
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
    # Detached and hidden, outside this session: a one-shot scheduled task (its process belongs to the
    # Task Scheduler, not to this shell, so the job survives the session ending; it works over SSH too)
    # runs a .vbs that starts a .cmd with no window. The .cmd sets the claudash session variables and runs
    # the job under `claudash relay run` (brandmask/<name>-<MMDD-HHMM> on the dashboard, nested under the
    # session that started it; status, logs, progress, process stats). Output also goes to logs/<name>.out.
    local launcher="$BM_ROOT/logs/.launch-$name.sh" v
    {
        echo "cd $(printf '%q' "$BM_ROOT")"
        for v in "${BM_CARRY_VARS[@]}"; do
            [[ -z "${!v:-}" ]] || echo "export $v=$(printf '%q' "${!v}")"
        done
        echo "export BM_IN_WINDOW=1"
        echo "$(printf '%q ' "$(cd "$(dirname "$0")" && pwd)/$(basename "$0")" "$@")"
    } > "$launcher"
    rm -f "$running"
    local cmdf="$BM_ROOT/logs/.launch-$name.cmd" vbs="$BM_ROOT/logs/.launch-$name.vbs" task="bm-job-$name"
    local run="$name-$(date +%m%d-%H%M)" bash_w relay=""
    bash_w=$(cygpath -aw /usr/bin/bash)
    if command -v claudash >/dev/null 2>&1; then
        # dashboard title = the job name; goal from BM_GOAL (one sentence) when set
        relay="\"$(cygpath -aw "$(command -v claudash)")\" relay run --awaited --source brandmask --run $run --title \"$name\"${BM_GOAL:+ --goal \"${BM_GOAL//\"/\'}\"} -- "
    fi
    {
        printf '@echo off\r\n'
        for v in CLAUDASH_OWNER CLAUDE_CODE_SESSION_ID CLAUDASH_URL; do
            [[ -z "${!v:-}" ]] || printf 'set "%s=%s"\r\n' "$v" "${!v}"
        done
        printf '%s"%s" -l "%s" > "%s" 2>&1\r\n' "$relay" "$bash_w" "$(cygpath -aw "$launcher")" "$(cygpath -aw "$BM_ROOT/logs/$name.out")"
    } > "$cmdf"
    printf 'CreateObject("WScript.Shell").Run """%s""", 0, False\r\n' "$(cygpath -aw "$cmdf")" > "$vbs"
    MSYS_NO_PATHCONV=1 schtasks /create /f /tn "$task" /sc once /st 23:59 /it /tr "wscript.exe \"$(cygpath -aw "$vbs")\"" > /dev/null
    MSYS_NO_PATHCONV=1 schtasks /run /tn "$task" > /dev/null
    sleep 3
    MSYS_NO_PATHCONV=1 schtasks /delete /f /tn "$task" > /dev/null
    echo "started detached (scheduled task $task)${relay:+, on the claudash dashboard as brandmask/$run}"
    echo "  follow:  tail -f logs/$name.log"
    exit 0
}

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"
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
    # The parent (logs/) is gitignored and missing in a fresh worktree: without it mkdir fails forever
    # and the loop below would wait silently while the caller holds the claudash GPU lease.
    if ! mkdir -p "$(dirname "$d")"; then
        echo "GPU lock: cannot create $(dirname "$d")" >&2
        return 1
    fi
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
# With the claudash dashboard up, the lock is `claudash relay lock --exclusive gpu0`: an exclusive lease
# held by the lock's own relay run brandmask/<job>-<MMDD-HHMM> (visible and queued in the dashboard;
# renewed by claudash while CMD runs; released, and any queued request cancelled, when the run ends).
# That run also passes CMD's output through and parses its key=value lines (ml/dash.py: epoch /
# epoch_total, step / step_total, losses, metrics) and samples its process metrics. Inside an outer relay
# run the lock run becomes its child run (claudash handles the nesting).
# CMD runs in a child bash that first loads this shell's functions and variables, so shell functions
# (win_cargo, run_py) work too; it also takes the directory lock, so a job that had to fall back to the
# directory lock alone (dashboard down) still excludes it. If the lock fails before CMD starts (the server
# was slow to answer), it is retried every 10 s while the dashboard is up.
# claudash unreachable (not installed, server down, starting after a reboot): no silent fallback. It waits
# for the server up to BM_CLAUDASH_WAIT_S (default 1800 s), logging a warning every minute, then fails with
# status 75. The directory lock alone is used only with BM_ALLOW_DIR_LOCK=1, which is set only after the
# user has confirmed it (decisions.md 6.9).
CLAUDASH_GPU=${CLAUDASH_GPU:-gpu0}
# claudash_wait: 0 once the claudash server answers; 1 if it did not within BM_CLAUDASH_WAIT_S.
claudash_wait() {
    local waited=0 limit=${BM_CLAUDASH_WAIT_S:-1800}
    until command -v claudash >/dev/null 2>&1 && claudash health >/dev/null 2>&1; do
        if (( waited >= limit )); then return 1; fi
        if (( waited % 60 == 0 )); then
            printf 'level=warn msg="claudash server not reachable; waiting for it before taking the GPU (no directory-lock fallback without the user OK)" waited_s=%d limit_s=%d\n' "$waited" "$limit" >&2
        fi
        sleep 10
        waited=$((waited + 10))
    done
}
# dir_lock_fallback CMD...: the directory lock alone, only with BM_ALLOW_DIR_LOCK=1; otherwise status 75.
dir_lock_fallback() {
    local rc=0
    if [[ ${BM_ALLOW_DIR_LOCK:-0} != 1 ]]; then
        printf 'level=error msg="no GPU lock: claudash unreachable, and the directory-lock fallback needs the user OK (BM_ALLOW_DIR_LOCK=1)"\n' >&2
        return 75
    fi
    printf 'level=warn msg="claudash unreachable; directory lock only (BM_ALLOW_DIR_LOCK=1)"\n' >&2
    gpu_lock_acquire
    "$@" || rc=$?
    gpu_lock_release
    return $rc
}
# with_gpu_lock CMD...: env BM_GPU_SHARED=1 takes a shared lease (other shared holders run alongside; an
# exclusive request waits for all of them), BM_GPU_PRIORITY=N queues ahead of lower priorities (default 0).
with_gpu_lock() {
    local rc=0
    if ! gpu_lock_dir >/dev/null; then "$@"; return; fi  # BM_SOFT=1 / BM_GPU_LOCK=none: no lock
    if [[ ${BM_ALLOW_DIR_LOCK:-0} != 1 ]] && ! claudash_wait; then
        dir_lock_fallback "$@"
        return
    fi
    if command -v claudash >/dev/null 2>&1 && claudash health >/dev/null 2>&1; then
        local run env marker note tries=0
        run="$(basename "${LOG:-shell}" .log)-gpu-$(date +%m%d-%H%M%S)"  # never the job's own run name
        note="${*:1}"; note=${note:0:160}
        env=$(mktemp); marker=$(mktemp -u)
        { declare -p 2>/dev/null | grep -vE '^declare -[a-zA-Z]*r'; declare -f; } > "$env"
        while :; do
            rm -f "$marker"
            rc=0
            claudash relay lock $( [[ ${BM_GPU_SHARED:-0} == 1 ]] || echo --exclusive ) --priority "${BM_GPU_PRIORITY:-0}" --timeout 48h --note "$note" --source brandmask --run "$run" --expect 2m \
                "$CLAUDASH_GPU" -- "$(cygpath -m /usr/bin/bash)" -c 'source "$1" 2>/dev/null; : > "$2"; shift 2; gpu_lock_acquire; rc=0; "$@" || rc=$?; gpu_lock_release; exit $rc' \
                _ "$(cygpath -m "$env")" "$(cygpath -m "$marker")" "$@" || rc=$?
            [[ -e $marker ]] && break  # CMD ran: rc is its status
            tries=$((tries + 1))
            printf 'level=warn msg="GPU lock on %s not granted (exit %d), retrying" try=%d\n' "$CLAUDASH_GPU" "$rc" "$tries" >&2
            sleep 10
            if ! claudash_wait; then
                rm -f "$env" "$marker"
                dir_lock_fallback "$@"
                return
            fi
        done
        rm -f "$env" "$marker"
        return $rc
    fi
    dir_lock_fallback "$@"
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
