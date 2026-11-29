#!/usr/bin/env bash
# Rebuilds the closed-loop classifier pack r4s and the c4 eval shards (c4_val_fg, c4_test_fg,
# c4_test_foot) after the ML cache was lost, by the original recipe (decisions: round c4):
#   1. build   brandmask with the stage-1 segmenter seg_s1_c compiled in -> data/bin/brandmask-seg_s1_c.exe
#              (from a clean `git archive HEAD` copy in target/variant-seg_s1_c, so crates/ and
#              target/release are never touched; reused as is once built, for a consistent binary)
#   2. train   CL_PREFIX=c4 scripts/cl_data.sh train  (c4_train_fg 2000 clips seed 9501, c4_train_foot)
#   3. eval    CL_PREFIX=c4 scripts/cl_data.sh eval   (c4_val_fg 200 clips seed 9502, c4_test_fg, c4_test_foot)
#   4. check   every DONE clip has a shard; ml/seg_crops_check.py summary per set
#   5. pack    scripts/cls_distill.sh pack --name r4s --sets "c4_train_fg c4_train_foot"
#              (deletes the consumed train shards; the eval shards stay)
# Usage: scripts/rebuild_r4s.sh [all|build|train|eval|check|pack]   (default all)
# Resumable: rerun the same command. Synth skips DONE clips, seg-crops skips existing shards, the
# build and the pack are skipped once there. A clip pruned by an earlier run whose shard is gone
# (the lost cache) gets its DONE/PRUNED markers removed so synth regenerates it (seeded per clip).
# Every step runs in the foreground (BM_NO_WINDOW=1); seg-crops holds the claudash gpu0 lease
# (with_gpu_lock); no claudash -> stop (never a directory-lock fallback).
# Run it under the dashboard:  claudash relay run --title "rebuild r4s" -- scripts/rebuild_r4s.sh
# Overrides (smoke tests): CLS_CACHE (default brandmask-ml/cls_cache), CL_PREFIX (c4), PACK (r4s),
# BM_BIN, and cl_data.sh's CL_TRAIN_CLIPS / CL_VAL_CLIPS / CL_TEST_FG / CL_FOOT_TRAIN / CL_FOOT_TEST / BATCH.
# Log: logs/rebuild-r4s.log (the steps also log to logs/cl-data.log and logs/cl-pack.log).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
source scripts/_windows.sh
LOG=${REBUILD_LOG:-$BM_ROOT/logs/rebuild-r4s.log}
mkdir -p "$(dirname "$LOG")"
what=${1:-all}
case "$what" in all|build|train|eval|check|pack) ;; *) echo "usage: $0 [all|build|train|eval|check|pack]" >&2; exit 2 ;; esac

export BM_NO_WINDOW=1
# Real GPU, real lease: none of the lock / adapter escape hatches.
unset BM_ALLOW_DIR_LOCK BM_GPU_LOCK BM_SOFT WGPU_ADAPTER_NAME
export CL_PREFIX=${CL_PREFIX:-c4}
export CLS_CACHE=${CLS_CACHE:-$ML_HOME/cls_cache}
export BM_BIN=${BM_BIN:-$BM_ROOT/data/bin/brandmask-seg_s1_c.exe}
PACK=${PACK:-r4s}
P=$CL_PREFIX
ONNX=data/models/seg_s1_c/segmenter.onnx
ONNX_SHA=6905cd95cbb8391f236c518139e5dcba8b999ab4dd41c6a28a41ce521b56a932  # = crates/segment/model at adbb51e (c4's segmenter)
mkdir -p "$CLS_CACHE"
log "rebuild $PACK ($what): prefix $P, cache $CLS_CACHE, binary $BM_BIN"

need_claudash() {
    # same server as `relay lock` (health alone ignores CLAUDASH_URL)
    if ! command -v claudash >/dev/null 2>&1 || ! claudash health --url "${CLAUDASH_URL:-http://127.0.0.1:7700}" >/dev/null 2>&1; then
        log "claudash is not reachable: no GPU lease for seg-crops. Stopping (no directory-lock fallback)."
        exit 75
    fi
}

step_build() {
    if [[ -f $BM_BIN ]]; then log "build: have $BM_BIN ($(cat "$BM_BIN.txt" 2>/dev/null || echo 'no stamp'))"; return; fi
    local sha; sha=$(sha256sum "$ONNX" | cut -d' ' -f1)
    [[ $sha == "$ONNX_SHA" ]] || { log "build: $ONNX is not seg_s1_c (sha $sha)"; exit 1; }
    local rev; rev=$(git rev-parse --short HEAD)
    win_init "$BM_ROOT/target/variant-seg_s1_c"
    log "build: brandmask at $rev with $ONNX compiled in, in $WIN_DEST"
    rm -rf "$WIN_DEST/crates"
    git archive HEAD Cargo.toml Cargo.lock crates extension/models/config.json | tar -x -C "$WIN_DEST"
    cp "$ONNX" "$WIN_DEST/crates/segment/model/segmenter.onnx"
    win_cargo build --release -q -p brandmask-cli 2>&1 | tr -d '\r' | { grep -v '^ *Compiling' || true; } | tee -a "$LOG"
    win_dxc release
    [[ -f $WIN_DEST/target/release/brandmask.exe ]] || { log "build FAILED"; exit 1; }
    mkdir -p "$(dirname "$BM_BIN")"
    for dll in dxcompiler.dll dxil.dll; do
        [[ -f "$(dirname "$BM_BIN")/$dll" || ! -f "$WIN_DEST/target/release/$dll" ]] || cp "$WIN_DEST/target/release/$dll" "$(dirname "$BM_BIN")/"
    done
    cp "$WIN_DEST/target/release/brandmask.exe" "$BM_BIN.tmp"
    echo "rev $rev, segmenter seg_s1_c ${ONNX_SHA:0:12}, built $(date '+%F %T')" > "$BM_BIN.txt"
    mv -f "$BM_BIN.tmp" "$BM_BIN"
    log "build: $BM_BIN ($(sha256sum "$BM_BIN" | cut -c1-12))"
}

# unstale SET: clips pruned by an earlier run whose shard is missing get resynthesised.
unstale() {
    local set=$1 c n=0
    [[ -d data/synth/$set ]] || return 0
    for c in data/synth/"$set"/clip_*; do
        if [[ -f $c/PRUNED && ! -f $CLS_CACHE/$set/$(basename "$c").npz ]]; then
            rm -f "$c/DONE" "$c/PRUNED"
            n=$((n + 1))
        fi
    done
    [[ $n -eq 0 ]] || log "$set: $n pruned clips without a shard, marked for resynthesis"
}

have_pack() { [[ -f $CLS_CACHE/packs/$PACK/meta.npz ]]; }

step_train() {
    if have_pack; then log "train: pack $PACK exists, its train shards were consumed; skipping"; return; fi
    [[ -x $BM_BIN ]] || { log "train: no $BM_BIN (run the build step)"; exit 1; }
    need_claudash
    unstale "${P}_train_fg"
    log "train: cl_data.sh train (log logs/cl-data.log)"
    scripts/cl_data.sh train
}

step_eval() {
    [[ -x $BM_BIN ]] || { log "eval: no $BM_BIN (run the build step)"; exit 1; }
    need_claudash
    unstale "${P}_val_fg"
    log "eval: cl_data.sh eval (log logs/cl-data.log)"
    scripts/cl_data.sh eval
}

# check_set SET SRC: every finished clip (or footage dir) of SRC has a shard; summary of the shards.
check_set() {
    local set=$1 src=$2 want have
    if [[ $set == *_foot ]]; then want=$(find "$src" -mindepth 1 -maxdepth 1 -type d | wc -l)
    else want=$(ls "$src"/clip_*/DONE 2>/dev/null | wc -l); fi
    have=$(ls "$CLS_CACHE/$set"/clip_*.npz 2>/dev/null | wc -l)
    log "check $set: $have shards for $want clips"
    [[ $want -gt 0 && $have -eq $want ]] || { log "check $set: shard count mismatch"; return 1; }
    "$PY" "$(w ml/seg_crops_check.py)" --shards "$(w "$CLS_CACHE/$set")" 2>&1 | tr -d '\r' | tee -a "$LOG" | grep -E '"(shards|rows)"'
}

step_check() {
    local bad=0
    if have_pack; then log "check: pack $PACK exists; train sets not checked"
    else
        check_set "${P}_train_fg" "data/synth/${P}_train_fg" || bad=1
        check_set "${P}_train_foot" "${CL_FOOT_TRAIN:-data/footage/frames_train}" || bad=1
    fi
    check_set "${P}_val_fg" "data/synth/${P}_val_fg" || bad=1
    check_set "${P}_test_fg" "${CL_TEST_FG:-data/synth/cls_test_fg}" || bad=1
    check_set "${P}_test_foot" "${CL_FOOT_TEST:-data/footage/frames_test}" || bad=1
    [[ $bad -eq 0 ]] || { log "check FAILED"; exit 1; }
}

step_pack() {
    if have_pack; then log "pack: have $CLS_CACHE/packs/$PACK"; return; fi
    log "pack: cls_distill.sh pack --name $PACK (log logs/cl-pack.log)"
    BM_WIN_PREFIX=cl scripts/cls_distill.sh pack --name "$PACK" --sets "${P}_train_fg ${P}_train_foot"
    have_pack || { log "pack FAILED"; exit 1; }
    log "pack: $(grep -a ' crops (' logs/cl-pack.log | tail -n 1 | sed 's/^\[[^]]*\] //') (r4s originally: 49547 crops, 2.44 GB)"
}

t0=$(date +%s)
case "$what" in
all) step_build; step_train; step_eval; step_check; step_pack ;;
*) "step_$what" ;;
esac
log "rebuild $PACK ($what) done in $(( ($(date +%s) - t0) / 60 )) min"
