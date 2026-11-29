#!/usr/bin/env bash
# Crop router sweep (reports/moe_plan.md "a second router", reports/moe_format.md "Crop router";
# ml/train_crop_router.py): sizes x N, compared with the segmenter router (data/runs/router_sweep/table.md).
#   1. OUT/regions.npz: the shipped segmenter's regions on the held-out ads, cropped as at run time (once)
#   2. per SIZE:LOSS of MODELS: one process training that size for every N of NS on the same batches
#      (resumable: OUT/resume_<spec>.pt; finished models OUT/models/<size>_<loss>_n<N>.pt are skipped)
#   3. after each: evaluation of every finished model + the oracle (OUT/eval/*.json) and the table OUT/table.md
#   4. export of every finished model, reports/moe_format.md classifier/router/ + reference fixture -> OUT/export/<tag>/router
# Every GPU step holds the gpu0 lease (with_gpu_lock: claudash relay lock --exclusive; waits out claudash outages and
# queues behind other GPU jobs). Rerun the same command to resume.
# Settings as KEY=VALUE arguments (the detached job does not inherit this shell's environment):
#   OUT (data/runs/crop_router), MODELS ("r12:kd r16:kd r24:kd s32:kd r24:ce"), NS ("2 4 8 16 32"), EPOCHS (20),
#   MAX_STEPS (smoke tests: partial models, evaluated with --partial), PACKS (default r2 in the cache; "none"),
#   VIEWS (extra view sets, e.g. the cache's refs_train_v160s), GROUPS_DIR (data/moe/standin), EXTRA (more
#   train_crop_router.py flags), NAME (job name, default crop-router-sweep)
# Usage: scripts/crop_router_sweep.sh [KEY=VALUE ...]     detached under the claudash relay (BM_NO_WINDOW=1: foreground)
#   e.g. scripts/crop_router_sweep.sh OUT=data/runs/crop_router EPOCHS=20
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
for kv in "$@"; do [[ $kv == [A-Z_]*=* ]] && export "$kv"; done
cfg=()
for v in OUT MODELS NS EPOCHS MAX_STEPS PACKS VIEWS GROUPS_DIR EXTRA NAME; do
    [[ -n ${!v+x} ]] && cfg+=("$v=${!v}")
done
BM_GOAL=${BM_GOAL:-"Crop router (48 px crop -> expert) over sizes x N, compared with the segmenter router"}
in_job_window "${NAME:-crop-router-sweep}" "${cfg[@]}"
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1  # Intel Fortran runtime (numpy / scipy): ignore console close events
OUT=${OUT:-data/runs/crop_router}
MODELS=${MODELS:-"r12:kd r16:kd r24:kd s32:kd r24:ce"}
NS=${NS:-"2 4 8 16 32"}
EPOCHS=${EPOCHS:-20}
GD=${GROUPS_DIR:-data/moe/standin}
cache=$ML_HOME/cls_cache
PACKS=${PACKS:-"$cache/packs/r2"}
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]|Warning|warnings.warn" | tee -a "$LOG"; }
opt=(--out-dir "$OUT" --groups-dir "$GD" --ns $NS)
packs=(); if [[ $PACKS == none ]]; then packs=(none); else for p in $PACKS; do packs+=("$(w "$p")"); done; fi
views=(); for v in ${VIEWS:-}; do views+=("$(w "$v")"); done
train_opt=(--pack "${packs[@]}" --epochs "$EPOCHS")
((${#views[@]})) && train_opt+=(--extra-views "${views[@]}")
[[ -n ${MAX_STEPS:-} ]] && train_opt+=(--max-steps "$MAX_STEPS")
partial=(); [[ -n ${MAX_STEPS:-} ]] && partial=(--partial)
mkdir -p "$OUT"
log "crop router sweep: OUT=$OUT MODELS=$MODELS NS=$NS EPOCHS=$EPOCHS packs ${packs[*]} views ${views[*]:-none} groups $GD"

if [[ ! -f $OUT/regions.npz ]]; then
    log "held-out region crops of the shipped segmenter: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_crop_router.py "${opt[@]}" --build-regions
    [[ -f $OUT/regions.npz ]] || { log "regions.npz missing"; exit 1; }
fi

table() {
    log "evaluation: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_crop_router.py "${opt[@]}" --eval "${partial[@]}"
    run_py "$PY" ml/train_crop_router.py "${opt[@]}" --table "$OUT/table.md"
}

for spec in $MODELS; do
    size=${spec%%:*} loss=${spec##*:}
    missing=0
    for n in $NS; do [[ -f $OUT/models/${size}_${loss}_n$n.pt ]] || missing=1; done
    if [[ -n ${MAX_STEPS:-} ]]; then
        missing=1
        for n in $NS; do [[ -f $OUT/models/${size}_${loss}_n$n.partial.pt ]] || continue; missing=0; done
        # smoke: train only once (a partial model per N); delete OUT to rerun
    fi
    ((missing)) || { log "$spec: all N done"; continue; }
    log "$spec x N = $NS: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_crop_router.py "${opt[@]}" --models "$spec" "${train_opt[@]}" ${EXTRA:-}
    table
done
[[ -f $OUT/table.md ]] || table

for m in "$OUT"/models/*.pt; do
    [[ -e $m ]] || continue
    t=$(basename "$m" .pt)
    [[ $t == *.partial && -z ${MAX_STEPS:-} ]] && continue
    [[ -f $OUT/export/$t/router/reference.safetensors ]] || run_py "$PY" ml/train_crop_router.py "${opt[@]}" --export "$m" --export-out "$OUT/export/$t/router"
done
log "done: $OUT/table.md"
