#!/usr/bin/env bash
# Closed-loop stage-2 data: crops of the stage-1 segmenter's actual output (brandmask seg-crops).
# Disk: the WSL disk image lives on C: too, so raw synth frames are never allowed to pile up: the
# training clips are synthesised in batches of BATCH clips, and each batch's segment crops are
# extracted (seg-crops prunes every clip's image dirs as soon as its shard is verified) before
# the next batch is synthesised. Shards go straight to the Windows cls_cache (deleting them after
# packing frees C:, unlike files inside the WSL image). Stops when C: has less than MIN_FREE_GB.
#   scripts/cl_data.sh train   cl_train_fg: 2000 clips seed 9501 on training footage
#                              (frames_train = clips 20-47), 64-logo procedural distractor pool,
#                              up to 4 distractors per clip; + cl_train_foot (logo-free frames_train)
#   scripts/cl_data.sh eval    cl_val_fg: 200 clips seed 9502 (threshold fit / validation; pruned),
#                              cl_test_fg (= data/synth/cls_test_fg, held-out footage, frames kept),
#                              cl_test_foot (logo-free frames_test)
# CL_MOVIE_TRAIN=DIR / CL_MOVIE_TEST=DIR add movie-background overlay sets (synth --movies) as
# ${P}_train_mv (pruned) / ${P}_test_mv (kept).
# CL_PREFIX=c4 renames every set (c4_train_fg, ...; synth dirs too) for a new stage-1 round.
# seg-crops holds the GPU lock per call (real GPU). Window brandmask:cl-data, log logs/cl-data.log.
# Every step is resumable (synth skips DONE clips, seg-crops skips existing shards).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
cmd="${1:-}"
case "$cmd" in
    train|eval) ;;
    *) echo "usage: $0 train|eval" >&2; exit 2 ;;
esac
in_tmux_window cl-data "$@"

# P: set-name prefix (CL_PREFIX; default cl), e.g. c4 for a round on a newer segmenter.
P=${CL_PREFIX:-cl}
BATCH=${BATCH:-250}
MIN_FREE_GB=${MIN_FREE_GB:-22}
bin="$PWD/target/release/brandmask"
[[ -x "$bin" ]] || { log "no brandmask binary at $bin"; exit 1; }
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
cache="$WIN_HOME/brandmask-ml/cls_cache"
lock=/home/schulace/prog/adfucker/logs/gpu.lock
gpu_env=(env WGPU_BACKEND=gl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA)

c_free() { powershell.exe -NoProfile "[math]::Floor((Get-PSDrive C).Free/1GB)" | tr -d '\r'; }
check_disk() {
    local f; f=$(c_free)
    log "C: ${f} GB free"
    if [[ "$f" -lt "$MIN_FREE_GB" ]]; then log "C: below ${MIN_FREE_GB} GB, stopping"; exit 1; fi
}

synth() {
    local set="$1" clips="$2" seed="$3"
    local have; have=$(ls data/synth/"$set"/clip_*/DONE 2>/dev/null | wc -l || true)
    if [[ "$have" -ge "$clips" ]]; then log "$set: $clips clips done"; return; fi
    log "synth $set: clips 0-$((clips - 1)) seed $seed ($have done)"
    "$bin" synth --library data/library_bench --out "data/synth/$set" --width 2560 --height 1440 --clips "$clips" \
        --frames 4 --seed "$seed" --backgrounds data/footage/frames_train --distractors 64 --distractors-max 4 2>&1 \
        | grep --line-buffered -v " done: " | tee -a "$LOG"
}

seg_crops() {
    log "seg-crops $*: waiting for the GPU lock"
    flock "$lock" "${gpu_env[@]}" "$bin" seg-crops --out "$cache" "$@" 2>&1 | tee -a "$LOG"
    log "GPU lock released"
}

# The NAS movie share (sshfs, read-only) that overlay clips' backgrounds stream from.
movie_mount() {
    local mnt=$HOME/mnt/plex
    mountpoint -q "$mnt" && return
    log "mount $mnt (sshfs shoeless@192.168.1.14:/media/Plex/Movies, read-only)"
    mkdir -p "$mnt"
    sshfs shoeless@192.168.1.14:/media/Plex/Movies "$mnt" -o ro,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,max_conns=8,BatchMode=yes
}

case "$cmd" in
train)
    for ((n = BATCH; n <= 2000; n += BATCH)); do
        check_disk
        synth ${P}_train_fg "$n" 9501
        seg_crops --sets ${P}_train_fg=data/synth/${P}_train_fg --prune
    done
    seg_crops --footage ${P}_train_foot=data/footage/frames_train
    # movie-background overlay clips (synth --movies), composed while cropping
    if [[ -n "${CL_MOVIE_TRAIN:-}" ]]; then
        movie_mount
        seg_crops --sets ${P}_train_mv=$CL_MOVIE_TRAIN --prune
    fi
    ;;
eval)
    check_disk
    synth ${P}_val_fg 200 9502
    seg_crops --sets ${P}_val_fg=data/synth/${P}_val_fg ${P}_test_fg=data/synth/cls_test_fg:test \
        --footage ${P}_test_foot=data/footage/frames_test --prune
    if [[ -n "${CL_MOVIE_TEST:-}" ]]; then
        movie_mount
        seg_crops --sets ${P}_test_mv=$CL_MOVIE_TEST:test
    fi
    ;;
esac
check_disk
log "done"
