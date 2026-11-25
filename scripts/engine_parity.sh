#!/usr/bin/env bash
# The engine parity gate (extension/DESIGN.md §3.1): native run2 at the extension's operating point on a few
# held-out clips, for comparing two binaries' detections.jsonl and mask PNGs byte for byte.
#   scripts/engine_parity.sh run LABEL BIN [EXTRA_RUN2_ARGS...]   -> target/parity/LABEL/<clip>/
#   scripts/engine_parity.sh compare LABEL_A LABEL_B              -> per clip: detections identical?, masks differing
# The clips are hardlinked from the main checkout's data/heldout_videos into target/parity/clips (data/ is
# not modified). GPU work runs under with_gpu_lock (claudash lease on gpu0).
# PARITY_CLIPS="a b c": other clip stems. PARITY_MODEL: classifier export under data/models (default stage2_closed_hr). BM_MAIN: the main checkout (default: three levels up from a
# worktree under .claude/worktrees, else the repo itself).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
MAIN=${BM_MAIN:-$BM_ROOT}
[[ -d $MAIN/data/heldout_videos ]] || MAIN=$(cd "$BM_ROOT/../../.." && pwd)
read -r -a CLIPS <<< "${PARITY_CLIPS:-stuttgart__OcgCY45LthE jordan__a_Rteh_bB6o clinique__sbpWbX3jlf4}"
P=$BM_ROOT/target/parity
cmd=$1
shift
case $cmd in
run)
    label=$1
    bin=$2
    shift 2
    mkdir -p "$P/clips"
    for c in "${CLIPS[@]}"; do
        [[ -f $P/clips/$c.mp4 ]] || ln "$MAIN/data/heldout_videos/$c.mp4" "$P/clips/$c.mp4"
    done
    rm -rf "${P:?}/$label"
    OP=(--seg-threshold 0.3 --max-classify 64 --top-segments 8 --lock-recheck 5 --lock-unlock-strikes 2 --unknown-reclassify 1
        --model "$(w "$MAIN/data/models/${PARITY_MODEL:-stage2_closed_hr}")" --masks-only --force)
    echo "label=$label bin=$bin clips=${#CLIPS[@]}"
    with_gpu_lock "$bin" run2 --input "$(w "$P/clips")" --out "$(w "$P/$label")" "${OP[@]}" "$@" 2>&1 | tr -d '\r'
    ;;
compare)
    a=$P/$1
    b=$P/$2
    bad=0
    for c in "${CLIPS[@]}"; do
        det=same
        cmp -s "$a/$c/detections.jsonl" "$b/$c/detections.jsonl" || { det=DIFFERENT; bad=1; }
        seg=same
        cmp -s "$a/$c/segments.jsonl" "$b/$c/segments.jsonl" || seg=DIFFERENT
        n=0
        diff=0
        for m in "$a/$c/masks/"*.png; do
            n=$((n + 1))
            cmp -s "$m" "$b/$c/masks/$(basename "$m")" || diff=$((diff + 1))
        done
        nb=$(ls "$b/$c/masks" | wc -l)
        [[ $diff == 0 && $n == "$nb" ]] || bad=1
        echo "clip=$c frames=$n/$nb detections=$det segments=$seg masks_differing=$diff detection_lines=$(wc -l < "$a/$c/detections.jsonl")"
    done
    if [[ $bad == 0 ]]; then echo "PARITY: byte-identical"; else echo "PARITY: FAILED"; fi
    exit $bad
    ;;
esac
