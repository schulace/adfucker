#!/usr/bin/env bash
# Router segmenter sweep over the expert count (reports/moe_plan.md P2b: pick N): one router per N, each a child
# step `scripts/router_train.sh N GROUPS OUT/nN EPOCHS STEPS` (its own claudash relay run, gpu0 lock per stage,
# resumable: finished stages are skipped on a rerun), then the table OUT/table.md (ml/train_router.py --table:
# N, solo@4 / solo@8 / solo@4 < 80 px next to the shipped segmenter, routing top-1 / top-2 overall and < 80 px),
# rewritten after every N.
# Groups: data/moe/groups_N.json (ml/moe_partition.py) when it exists, else a random partition balanced by real-ad
# training logos, OUT/groups_N_random.json (a placeholder: the table names the file each run used). A run started on
# a placeholder keeps it on a rerun; delete OUT/nN to retrain it on the real partition.
# Usage: scripts/router_sweep.sh [OUT [EPOCHS [STEPS [train_router.py args...]]]]   N list: NS="2 4 8 16 32" (default)
#   e.g. scripts/router_sweep.sh data/runs/router_sweep 20 400
# Detached under the claudash relay (in_job_window; BM_NO_WINDOW=1 runs in the foreground).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
out=${1:-data/runs/router_sweep} epochs=${2:-20} steps=${3:-400}
shift $(( $# < 3 ? $# : 3 ))
BM_CARRY_VARS+=(NS)
in_job_window "router-sweep-$(basename "$out")" "$out" "$epochs" "$steps" "$@"
ns=${NS:-2 4 8 16 32}
mkdir -p "$out"
# GROUPS_DIR: where groups_N.json are (default data/moe).
gdir=${GROUPS_DIR:-data/moe}
runs=()
for n in $ns; do
    d=$out/n$n
    if [[ -f $d/init/eval.json ]]; then
        groups=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['args']['groups'])" "$d/init/eval.json" | tr -d '\r')
        # The file moved since the run started: the same name under GROUPS_DIR.
        [[ -f $groups || ! -f $gdir/$(basename "$groups") ]] || groups=$gdir/$(basename "$groups")
    elif [[ -f $gdir/groups_$n.json ]]; then
        groups=$gdir/groups_$n.json
    else
        groups=$out/groups_${n}_random.json
        [[ -f $groups ]] || "$PY" ml/train_router.py --random-groups "$groups" --experts "$n" --seed "$n" 2>&1 | tee -a "$LOG"
    fi
    log "N=$n: groups $groups -> $d"
    runs+=("$d")
    rc=0
    if command -v claudash >/dev/null 2>&1; then
        claudash relay run --source brandmask --run "router-n$n-$(date +%m%d-%H%M)" --title "router N=$n" \
            --goal "Router segmenter with $n experts ($epochs x $steps steps)" -- \
            "$(cygpath -m /usr/bin/bash)" scripts/router_train.sh "$n" "$groups" "$d" "$epochs" "$steps" "$@" || rc=$?
    else
        bash scripts/router_train.sh "$n" "$groups" "$d" "$epochs" "$steps" "$@" || rc=$?
    fi
    [[ $rc == 0 ]] || log "N=$n failed (exit $rc); continuing with the next N"
    "$PY" ml/train_router.py --table "$out/table.md" "${runs[@]}" 2>&1 | tee -a "$LOG"
done
log "done; table $out/table.md"
