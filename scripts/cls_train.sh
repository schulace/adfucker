#!/usr/bin/env bash
# Stage-2 classifier experiment: trains and evaluates classifier runs on the Windows GPU.
#   1. waits until the crop extractor has written every shard (scripts/cls_extract.sh)
#   2. renders the reference views once (ml/cls_refs.py -> cls_cache/refs_v20.npz)
#   3. trains each run ARCH:INPUT:ALPHA (ml/train_classifier.py), skipping finished checkpoints
#      checkpoints: %USERPROFILE%\brandmask-ml\cls_cache\ckpt\<arch>_i<input>_a<alpha>.pt
#   4. evaluates them (ml/eval_classifier.py) -> cls_cache\results\<ckpt>.json
# Runs in tmux window brandmask:cls-train, log logs/cls-train.log.
# Usage: scripts/cls_train.sh --runs "dino:112:0.5 mnv3:64:0.5" [--epochs 30] [--batch 512] [--views 20]
#            [--tag T] [--train-sets "cls_train_fg_a ..."] [--train-views N]
#   --tag T          checkpoint name suffix (<arch>_i<input>_a<alpha><T>.pt)
#   --train-sets     training shard sets (default: cls_train_fg_a cls_train_fg_b cls_train_proc)
#   --train-views N  also train on N rendered views per variant (cls_refs.py, seed 777;
#                    a different render from the evaluation references)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_cpus.sh
in_tmux_window cls-train "$@"

runs=""; epochs=30; batch=512; views=20; tag=""; train_sets="cls_train_fg_a cls_train_fg_b cls_train_proc"; train_views=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --runs) runs="$2"; shift 2 ;;
        --epochs) epochs="$2"; shift 2 ;;
        --batch) batch="$2"; shift 2 ;;
        --views) views="$2"; shift 2 ;;
        --tag) tag="$2"; shift 2 ;;
        --train-sets) train_sets="$2"; shift 2 ;;
        --train-views) train_views="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -n "$runs" ]] || { log "no --runs"; exit 2; }
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
cache="$WIN_HOME/brandmask-ml/cls_cache"
w() { wslpath -w "$1"; }
run_py() { pinned "$py" $(winpin) "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -v "xFormers" | tee -a "$LOG"; }

declare -A expect=([cls_train_fg_a]=150 [cls_train_fg_b]=150 [cls_train_proc]=100 [cls_train_fg_c]=1200 [cls_val_fg]=40 [eval2_fg]=20 [eval2_proc]=8 [eval_curved_fg]=16)
need=(cls_val_fg eval2_fg eval2_proc eval_curved_fg $train_sets)
for s in "${need[@]}"; do
    until [[ $(ls "$cache/$s"/clip_*.npz 2>/dev/null | wc -l) -ge ${expect[$s]} ]]; do
        if ! tmux list-windows -t brandmask -F '#W' | grep -qx cls-extract; then
            log "shards of $s incomplete and no cls-extract window"; exit 1
        fi
        log "waiting for shards of $s"; sleep 30
    done
done

refs="$cache/refs_v$views.npz"
if [[ ! -f "$refs" ]]; then
    log "render reference views ($views per variant)"
    run_py "$(w ml/cls_refs.py)" --library "$(w data/library_bench)" --footage "$(w data/footage/frames)" \
        --frames-train "$(w data/footage/frames_train)" --out "$(w "$refs")" --views "$views" --workers 3
fi

extra=()
if [[ $train_views -gt 0 ]]; then
    trefs="$cache/refs_train_v$train_views.npz"
    if [[ ! -f "$trefs" ]]; then
        log "render training views ($train_views per variant, seed 777)"
        run_py "$(w ml/cls_refs.py)" --library "$(w data/library_bench)" --footage "$(w data/footage/frames)" \
            --frames-train "$(w data/footage/frames_train)" --out "$(w "$trefs")" --views "$train_views" --workers 3 --seed 777
    fi
    extra=(--extra-refs "$(w "$trefs")")
fi

ckpts=()
for r in $runs; do
    IFS=: read -r arch input alpha <<<"$r"
    ck="$cache/ckpt/${arch}_i${input}_a${alpha}$tag.pt"
    ckpts+=("$(w "$ck")")
    if [[ -f "$ck" ]]; then log "have $ck"; continue; fi
    log "train $arch input $input alpha $alpha ($epochs epochs, batch $batch)"
    run_py "$(w ml/train_classifier.py)" --cache "$(w "$cache")" --library "$(w data/library_bench)" \
        --spend "$(w ml/brand_spend.tsv)" --arch "$arch" --input "$input" --alpha "$alpha" \
        --epochs "$epochs" --batch "$batch" --out "$(w "$ck")" --train-sets $train_sets "${extra[@]}"
    [[ -f "$ck" ]] || { log "training $arch failed"; exit 1; }
done
log "evaluate ${#ckpts[@]} checkpoints"
run_py "$(w ml/eval_classifier.py)" --cache "$(w "$cache")" --library "$(w data/library_bench)" \
    --spend "$(w ml/brand_spend.tsv)" --refs "$(w "$refs")" --out-dir "$(w "$cache/results")" "${ckpts[@]}"
log "done"
