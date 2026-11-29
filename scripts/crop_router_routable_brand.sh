#!/usr/bin/env bash
# Routable groups from a brand-level crop router (replaces scripts/crop_router_routable.sh, whose partition from the
# stand-in-group routers only reproduced the stand-in groups: a group router's confusion is constant within its groups).
#   1. data/moe/brands/groups_133.json (one group per brand) and the brand-level router r16 kd on it
#      -> data/runs/crop_router_brand/models/r16_kd_n133.pt (ml/train_crop_router.py; a 48 px brand classifier at router capacity)
#   2. partition data/moe/routable/groups_N.json from its brand confusion + embedding cosine (ml/moe_partition_routable.py,
#      same crops and balance as the stand-in partition; never the held-out ads)
#   3. MODELS on the routable groups -> data/runs/crop_router_routable, evaluated as data/runs/crop_router (+ the oracle)
#   4. data/runs/crop_router/routable_table.md (stand-in vs routable rows)
# Every GPU step holds the gpu0 lease (with_gpu_lock). Resumable: rerun the same command (finished steps are skipped).
# Settings as KEY=VALUE arguments: MODELS ("r16:kd r12:kd"), NS ("2 4 8 16 32"), EPOCHS (20), BRAND_EPOCHS (20), NAME.
# Usage: scripts/crop_router_routable_brand.sh [KEY=VALUE ...]   detached under the claudash relay (BM_NO_WINDOW=1: foreground)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
for kv in "$@"; do [[ $kv == [A-Z_]*=* ]] && export "$kv"; done
cfg=()
for v in MODELS NS EPOCHS BRAND_EPOCHS NAME; do [[ -n ${!v+x} ]] && cfg+=("$v=${!v}"); done
BM_GOAL=${BM_GOAL:-"Crop router on brand groups partitioned by a brand-level router's confusion (routable groups), vs the stand-in groups"}
in_job_window "${NAME:-crop-router-routable-brand}" "${cfg[@]}"
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1  # Intel Fortran runtime (numpy / scipy): ignore console close events
MODELS=${MODELS:-"r16:kd r12:kd"}
NS=${NS:-"2 4 8 16 32"}
EPOCHS=${EPOCHS:-20}
BRAND_EPOCHS=${BRAND_EPOCHS:-20}
main=data/runs/crop_router brand=data/runs/crop_router_brand gd=data/moe/routable run=data/runs/crop_router_routable
pack=$(w "$ML_HOME/cls_cache/packs/r2")
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]|Warning|warnings.warn" | tee -a "$LOG"; }
log "routable groups (brand-level router): MODELS=$MODELS NS=$NS EPOCHS=$EPOCHS BRAND_EPOCHS=$BRAND_EPOCHS"
mkdir -p "$brand" "$run"

nb=133
[[ -f data/moe/brands/groups_$nb.json ]] || run_py "$PY" ml/moe_partition_routable.py --identity data/moe/brands
if [[ ! -f $brand/models/r16_kd_n$nb.pt ]]; then
    log "brand-level router r16 kd (N = $nb): waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_crop_router.py --out-dir "$brand" --groups-dir data/moe/brands --ns $nb --models r16:kd \
        --pack "$pack" --epochs "$BRAND_EPOCHS"
    [[ -f $brand/models/r16_kd_n$nb.pt ]] || { log "brand-level router missing"; exit 1; }
fi
missing=0; for n in $NS; do [[ -f $gd/groups_$n.json ]] || missing=1; done
if ((missing)); then
    log "partition from the brand-level router -> $gd: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/moe_partition_routable.py --runs-dir "$brand" --source data/moe/brands --router-n $nb \
        --compare data/moe/standin --out-dir "$gd" --n $NS
    for n in $NS; do [[ -f $gd/groups_$n.json ]] || { log "$gd/groups_$n.json missing"; exit 1; }; done
fi
[[ -f $run/regions.npz ]] || cp "$main/regions.npz" "$run/regions.npz"
for spec in $MODELS; do
    size=${spec%%:*} loss=${spec##*:}
    missing=0; for n in $NS; do [[ -f $run/models/${size}_${loss}_n$n.pt ]] || missing=1; done
    ((missing)) || continue
    log "$spec on $gd: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_crop_router.py --out-dir "$run" --groups-dir "$gd" --ns $NS --models "$spec" --pack "$pack" --epochs "$EPOCHS"
    log "evaluation: waiting for the GPU lock"
    with_gpu_lock run_py "$PY" ml/train_crop_router.py --out-dir "$run" --groups-dir "$gd" --ns $NS --eval
    run_py "$PY" ml/moe_partition_routable.py --table $main/routable_table.md --runs "stand-in=$main=data/moe/standin" "routable=$run=$gd"
done
[[ -f $main/routable_table.md ]] || run_py "$PY" ml/moe_partition_routable.py --table $main/routable_table.md --runs "stand-in=$main=data/moe/standin" "routable=$run=$gd"
log "done: $main/routable_table.md"
