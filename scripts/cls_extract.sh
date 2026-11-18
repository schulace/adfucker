#!/usr/bin/env bash
# Stage-2 classifier experiment: crop extractor (ml/cls_data.py, Windows venv). Polls the synth
# sets and writes one npz shard per finished clip to %USERPROFILE%\brandmask-ml\cls_cache\<set>\.
# Exits when every expected clip of every set is processed. Test sets (existing eval sets) use
# the held-out look-alike fonts.
# Disk: training clips' raw frames are deleted once their shard is verified (the crops are what
# training uses; ~16 GB per 1200-clip set otherwise stays behind). Test sets keep their frames.
# --keep-frames disables that.
# Runs in tmux window brandmask:cls-extract, log logs/cls-extract.log.
# Usage: scripts/cls_extract.sh [--workers N] [--cache DIR] [--only NAME=DIR:N[:test]]... [--keep-frames]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
source scripts/_windows.sh
source scripts/_cpus.sh
in_tmux_window cls-extract "$@"

workers=8; cache=""; only=(); prune=(--prune-frames)
while [[ $# -gt 0 ]]; do
    case "$1" in
        --workers) workers="$2"; shift 2 ;;
        --cache) cache="$2"; shift 2 ;;
        --only) only+=("$2"); shift 2 ;;
        --keep-frames) prune=(); shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
venv_py="$WIN_HOME/brandmask-ml/venv/Scripts/python.exe"
[[ -x "$venv_py" ]] || { log "no venv at $venv_py"; exit 1; }
cache="${cache:-$WIN_HOME/brandmask-ml/cls_cache}"
mkdir -p "$cache"
w() { wslpath -w "$1"; }

sets=()
if [[ ${#only[@]} -gt 0 ]]; then
    for s in "${only[@]}"; do
        name="${s%%=*}"; rest="${s#*=}"; dir="${rest%%:*}"; tail="${rest#*:}"
        sets+=(--set "$name=$(w "$dir"):$tail")
    done
else
    add() { mkdir -p "data/synth/$2"; sets+=(--set "$1=$(w "data/synth/$2"):$3${4:+:$4}"); }
    add eval2_fg eval2_fg 20 test
    add eval2_proc eval2_proc 8 test
    add eval_curved_fg eval_curved_fg 16 test
    add cls_train_fg_a cls_train_fg_a 150
    add cls_train_fg_b cls_train_fg_b 150
    add cls_train_proc cls_train_proc 100
    add cls_val_fg cls_val_fg 40
fi
workers=$(cap "$workers")
log "extract -> $cache ($workers workers${BM_CPUS:+, CPUs $BM_CPUS})"
pinned "$venv_py" $(winpin) "$(w ml/cls_data.py)" --library "$(w data/library_bench)" --frames-train "$(w data/footage/frames_train)" \
    --linux-fonts "$(w /usr/share/fonts/truetype)" --cache "$(w "$cache")" --workers "$workers" "${prune[@]}" "${sets[@]}" 2>&1 | sed -u 's/\r$//' | tee -a "$LOG"
log "done"
