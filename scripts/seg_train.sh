#!/usr/bin/env bash
# Stage-1 segmenter: packing, training and export.
#
#   scripts/seg_train.sh pack [--inst] [--prune] NAME=SYNTHDIR ...
#       `brandmask seg-pack` in WSL (downscale kernels on the default adapter, llvmpipe)
#       -> data/seg1_cache/packs/NAME, then copied to the Windows ML cache
#       (%USERPROFILE%\brandmask-ml\seg1_cache\packs; ~0.4 MB per frame). --prune deletes
#       the packed (training) clips' frames and gt_* dirs once the pack is verified.  window s1-pack
#   scripts/seg_train.sh train --run NAME [--train "P ..."] [--val P] [ARGS for ml/train_segmenter.py]
#       Windows venv (scripts/setup_ml_windows.sh), holds logs/gpu.lock;
#       checkpoint seg1_cache\ckpt\NAME.pt                                         window s1-train
#   scripts/seg_train.sh export --run NAME [--ref-frames "PNG ..."]
#       ml/seg_export.py (CPU) -> seg1_cache\export\NAME (ONNX, safetensors, references) window s1-export
# Logs: logs/s1-<command>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
cmd="${1:-}"
case "$cmd" in
    pack|train|export) ;;
    *) echo "usage: $0 pack|train|export ..." >&2; exit 2 ;;
esac
in_tmux_window "s1-$cmd" "$@"
shift

WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
cache="$WIN_HOME/brandmask-ml/seg1_cache"
lock=/home/schulace/prog/adfucker/logs/gpu.lock
mkdir -p "$cache/packs" "$cache/ckpt" "$cache/export"
w() { wslpath -w "$(realpath "$1")"; }
run_py() { "$py" "$@" 2>&1 | sed -u 's/\r$//' | tee -a "$LOG"; }

case "$cmd" in
pack)
    inst=()
    sets=()
    for s in "$@"; do
        if [[ "$s" == --inst || "$s" == --prune ]]; then inst+=("$s"); continue; fi
        sets+=("$s")
    done
    log "build brandmask (release)"
    cargo build --release -p brandmask-cli 2>&1 | tail -n 1 | tee -a "$LOG"
    # default WSL adapter (llvmpipe, CPU): two small downscale kernels per frame, no GPU lock
    log "seg-pack ${sets[*]} ${inst[*]:-}"
    target/release/brandmask seg-pack --out data/seg1_cache/packs "${inst[@]}" --sets "${sets[@]}" 2>&1 | tee -a "$LOG"
    for s in "${sets[@]}"; do
        n=${s%%=*}
        [[ -f "data/seg1_cache/packs/$n/index.json" ]] || { log "pack $n FAILED"; exit 1; }
        if [[ -f "$cache/packs/$n/index.json" ]]; then log "$n: already on Windows"; continue; fi
        log "copy $n -> $cache/packs ($(du -sh "data/seg1_cache/packs/$n" | cut -f1))"
        rm -rf "$cache/packs/$n.part"
        cp -r "data/seg1_cache/packs/$n" "$cache/packs/$n.part"
        mv "$cache/packs/$n.part" "$cache/packs/$n"
    done
    ;;
train)
    run=""; train="s1_train_fg s1_train_proc"; val="s1_val_fg"; extra=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --run) run="$2"; shift 2 ;;
            --train) train="$2"; shift 2 ;;
            --val) val="$2"; shift 2 ;;
            *) extra+=("$1"); shift ;;
        esac
    done
    [[ -n "$run" ]] || { echo "--run NAME required" >&2; exit 2; }
    log "train $run on [$train], val $val, args ${extra[*]:-}; waiting for the GPU lock"
    # shellcheck disable=SC2086
    flock "$lock" "$py" "$(w ml/train_segmenter.py)" --packs "$(w "$cache/packs")" --train $train --val "$val" \
        --out "$(w "$cache/ckpt")\\$run.pt" "${extra[@]}" 2>&1 | sed -u 's/\r$//' | tee -a "$LOG"
    log "GPU lock released"
    [[ -f "$cache/ckpt/$run.pt" ]] || { log "train FAILED: no checkpoint"; exit 1; }
    ;;
export)
    run=""; refs=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --run) run="$2"; shift 2 ;;
            --ref-frames) refs="$2"; shift 2 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
    done
    rargs=()
    for r in $refs; do rargs+=("$(w "$r")"); done
    log "export $run"
    run_py "$(w ml/seg_export.py)" --ckpt "$(w "$cache/ckpt/$run.pt")" --out "$(w "$cache/export")\\$run" \
        ${rargs[@]+--ref-frames "${rargs[@]}"}
    [[ -f "$cache/export/$run/segmenter.onnx" ]] || { log "export FAILED"; exit 1; }
    ;;
esac
log "done"
