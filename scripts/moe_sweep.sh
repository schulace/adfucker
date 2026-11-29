#!/usr/bin/env bash
# Expert-count sweep of the mixture-of-experts classifier (reports/moe_plan.md P1 + P2a), N in NS (default
# 1 2 4 8 16 32; N = 1 = the dense control: the same recipe continued from INIT with one group of all brands).
# Compute per N stays about constant: every expert runs EPOCHS epochs over its own group's positives plus
# 1/N of the shared negatives (ml/train_expert.py --neg-frac default, floor 2048 per class).
#   1. partition data/moe/groups_N.json for every N (ml/moe_partition.py), unless they exist
#   2. per N: experts 0..N-1 in one process on one crop store (ml/train_expert.py --experts all: the packs are
#      read once per N; each expert checkpoints and resumes on its own), oracle-routing evaluation (ml/moe_eval.py)
#      -> $RUN/n$N/oracle.json, export (ml/moe_export.py) -> $RUN/n$N/classifier
#   3. the table $RUN/sweep.md (ml/moe_sweep_table.py): N, total params, brand top-1 with oracle routing,
#      other-group false reject, per-expert stats
# Env: TEACHER (DINOv2 teacher, required), INIT (P0 student, required), DENSE (compared with; default INIT),
#      NS, PACKS (default r2 r4s in the cache; "none" for none), VIEWS (extra view sets), VAL_VIEWS, EPOCHS (20),
#      MAX_STEPS (smoke tests), AUG ("--aug-strong"), STORE_GB (GPU store cap), RUN (default data/runs/moe_sweep),
#      PART_ARGS (moe_partition.py sources; default the cache's cls_val_fg + real train crops), EXTRA (more
#      train_expert.py flags), NAME (job name, default moe-sweep), GROUPS_DIR (partitions; default data/moe, where
#      missing ones are made; data/moe/standin holds the stand-in teacher's).
# Usage: TEACHER=... INIT=... scripts/moe_sweep.sh   (or scripts/moe_sweep.sh TEACHER=... INIT=...)   Detached under the claudash relay (in_job_window); every GPU
# step holds the gpu0 lease (with_gpu_lock). Rerun the same command to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
# The detached job tab does not inherit this shell's environment (only _job.sh's BM_CARRY_VARS), so the
# settings travel as KEY=VALUE arguments: env vars given here are appended, arguments of that form exported.
for kv in "$@"; do [[ $kv == [A-Z_]*=* ]] && export "$kv"; done
cfg=()
for v in NAME TEACHER INIT DENSE NS PACKS VIEWS VAL_VIEWS EPOCHS MAX_STEPS AUG STORE_GB RUN PART_ARGS EXTRA GROUPS_DIR; do
    [[ -n ${!v+x} ]] && cfg+=("$v=${!v}")
done
in_job_window "${NAME:-moe-sweep}" "${cfg[@]}"
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1  # Intel Fortran runtime (numpy / scipy): ignore console close events
: "${TEACHER:?TEACHER= the DINOv2 teacher}" "${INIT:?INIT= the P0 student}"
DENSE=${DENSE:-$INIT}
NS=${NS:-"1 2 4 8 16 32"}
cache=$ML_HOME/cls_cache
PACKS=${PACKS:-"$cache/packs/r2 $cache/packs/r4s"}
[[ $PACKS == none ]] && PACKS=""
EPOCHS=${EPOCHS:-20}
RUN=${RUN:-data/runs/moe_sweep}
GD=${GROUPS_DIR:-data/moe}
lib=(--library data/library_bench --spend ml/brand_spend.tsv)
real=data/real_ads/cls_export_flow
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|store [0-9]|Warning" | tee -a "$LOG"; }
packs=(); for p in $PACKS; do packs+=("$(w "$p")"); done
views=(); for v in ${VIEWS:-}; do views+=("$(w "$v")"); done
opt=()
((${#packs[@]})) && opt+=(--pack "${packs[@]}")
((${#views[@]})) && opt+=(--extra-views "${views[@]}")
[[ -n ${VAL_VIEWS:-} ]] && opt+=(--val-views "$(w "$VAL_VIEWS")")
[[ -n ${STORE_GB:-} ]] && opt+=(--store-gpu-gb "$STORE_GB")
[[ -n ${MAX_STEPS:-} ]] && opt+=(--max-steps "$MAX_STEPS")
mkdir -p "$RUN" "$GD"

todo=()
for n in $NS; do [[ -f $GD/groups_$n.json ]] || todo+=("$n"); done
if ((${#todo[@]})); then
    log "partition N = ${todo[*]}"
    part=(${PART_ARGS:---cache "$(w "$cache")" --val-set cls_val_fg --real $real --real-splits 0})
    ((${#packs[@]})) && part+=(--count-pack "${packs[@]}")
    with_gpu_lock run_py "$PY" ml/moe_partition.py --teacher "$(w "$TEACHER")" "${lib[@]}" --n "${todo[@]}" "${part[@]}" --out-dir "$GD"
fi

tables=()
for n in $NS; do
    d=$RUN/n$n
    mkdir -p "$d"
    experts=(); missing=0
    for ((k = 0; k < n; k++)); do
        experts+=("$d/expert_$k.pt")
        [[ -f $d/expert_$k.pt && ! -f $d/expert_$k.pt.resume.pt ]] || missing=1
    done
    if ((missing)); then
        log "N=$n: $n experts in one process (one store build); waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/train_expert.py --groups $GD/groups_$n.json --experts all --init "$(w "$INIT")" \
            --teacher "$(w "$TEACHER")" "${lib[@]}" --real $real "${opt[@]}" --epochs "$EPOCHS" --rot deskew --teacher-view same \
            ${AUG:-} ${EXTRA:-} --seed 1 --out-dir "$d"
        for e in "${experts[@]}"; do [[ -f $e ]] || { log "N=$n: $e missing"; exit 1; }; done
    fi
    if [[ ! -f $d/oracle.json ]]; then
        log "N=$n oracle-routing evaluation: waiting for the GPU lock"
        with_gpu_lock run_py "$PY" ml/moe_eval.py --groups $GD/groups_$n.json --dense "$(w "$DENSE")" --experts "${experts[@]}" \
            --real $real "${lib[@]}" --out "$d/oracle.json"
    fi
    [[ -f $d/classifier/experts.json ]] || run_py "$PY" ml/moe_export.py --groups $GD/groups_$n.json --experts "${experts[@]}" \
        "${lib[@]}" --real $real --out "$d/classifier"
    tables+=("$n=$d/oracle.json")
done
run_py "$PY" ml/moe_sweep_table.py --out "$RUN/sweep.md" "${tables[@]}"
log "done: $RUN/sweep.md"
