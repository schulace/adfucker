#!/usr/bin/env bash
# Closed-loop stage-2 data: crops of the stage-1 segmenter's actual output (brandmask seg-crops).
# Disk: C: is small, so raw synth frames are never allowed to pile up: the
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
source scripts/_job.sh
cmd="${1:-}"
case "$cmd" in
    train|eval) ;;
    *) echo "usage: $0 train|eval" >&2; exit 2 ;;
esac
in_job_window cl-data "$@"

# P: set-name prefix (CL_PREFIX; default cl), e.g. c4 for a round on a newer segmenter.
P=${CL_PREFIX:-cl}
BATCH=${BATCH:-250}
MIN_FREE_GB=${MIN_FREE_GB:-22}
bin="${BM_BIN:-$PWD/target/release/brandmask}"  # BM_BIN: e.g. a segmenter-variant binary
[[ -x "$bin" ]] || { log "no brandmask binary at $bin"; exit 1; }
cache="${CLS_CACHE:-$ML_HOME/cls_cache}"
# Clip counts and sources: the defaults are the recipe (smaller values for a smoke test).
TRAIN_CLIPS=${CL_TRAIN_CLIPS:-2000}; VAL_CLIPS=${CL_VAL_CLIPS:-200}
TEST_FG=${CL_TEST_FG:-data/synth/cls_test_fg}
FOOT_TRAIN=${CL_FOOT_TRAIN:-data/footage/frames_train}; FOOT_TEST=${CL_FOOT_TEST:-data/footage/frames_test}

c_free() { c_free_gb; }
check_disk() {
    local f; f=$(c_free)
    log "C: ${f} GB free"
    if [[ "$f" -lt "$MIN_FREE_GB" ]]; then log "C: below ${MIN_FREE_GB} GB, stopping"; exit 1; fi
}

synth() {
    local set="$1" clips="$2" seed="$3"
    local have; have=$(ls data/synth/"$set"/clip_*/DONE 2>/dev/null | wc -l || true)
    if [[ "$have" -ge "$clips" ]]; then log "$set: $clips clips done"; return; fi
    log "synth $set: clips 0-$((clips - 1)) seed $seed ($have done); waiting for the GPU lock"
    # synth renders on the GPU (synth.rule_gpu), so it holds the lease too
    with_gpu_lock "$bin" synth --library data/library_bench --out "data/synth/$set" --width 2560 --height 1440 --clips "$clips" \
        --frames 4 --seed "$seed" --backgrounds data/footage/frames_train --distractors 64 --distractors-max 4 2>&1 \
        | grep --line-buffered -v " done: " | tee -a "$LOG"
}

seg_crops() {
    log "seg-crops $*: waiting for the GPU lock"
    with_gpu_lock "$bin" seg-crops --out "$cache" "$@" 2>&1 | tee -a "$LOG"
    log "GPU lock released"
}

# movie_mount (scripts/_job.sh): the NAS movie share that overlay clips' backgrounds stream from.

case "$cmd" in
train)
    for ((n = BATCH; n < TRAIN_CLIPS + BATCH; n += BATCH)); do
        ((n <= TRAIN_CLIPS)) || n=$TRAIN_CLIPS
        check_disk
        synth ${P}_train_fg "$n" 9501
        seg_crops --sets ${P}_train_fg=data/synth/${P}_train_fg --prune
    done
    seg_crops --footage ${P}_train_foot=$FOOT_TRAIN
    # movie-background overlay clips (synth --movies), composed while cropping
    if [[ -n "${CL_MOVIE_TRAIN:-}" ]]; then
        movie_mount
        seg_crops --sets ${P}_train_mv=$CL_MOVIE_TRAIN --prune
    fi
    ;;
eval)
    check_disk
    synth ${P}_val_fg "$VAL_CLIPS" 9502
    seg_crops --sets ${P}_val_fg=data/synth/${P}_val_fg ${P}_test_fg=$TEST_FG:test \
        --footage ${P}_test_foot=$FOOT_TEST --prune
    if [[ -n "${CL_MOVIE_TEST:-}" ]]; then
        movie_mount
        seg_crops --sets ${P}_test_mv=$CL_MOVIE_TEST:test
    fi
    ;;
esac
check_disk
log "done"
