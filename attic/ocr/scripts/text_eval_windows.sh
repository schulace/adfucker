#!/usr/bin/env bash
# Measures the text branch (crates/cli/examples/text_eval.rs) natively on Windows (DX12) from
# WSL: per-surface text-region recall, brand top-1 from the read string, false brand matches.
# Uses its own Windows copy (default %USERPROFILE%\brandmask-text) so it never clobbers the
# main eval builds.
#
# Runs in tmux window "text-eval-<name>"; the report is logs/text-eval-<name>.log.
# Usage: scripts/text_eval_windows.sh NAME [--det M.json] [--rec M.json] [--lexicon L.json]
#            [--thresh P] [--scales 2,1] [--ctc-margin NATS] [--end-pad H] [--heights 0.85,1,1.2] [--show N] [--gpu SUBSTR] [--dest WSLPATH] [--dump] [CLIP_ROOT...]
#   --dump  also save recogniser crops of wordmark instances to data/text-eval/<name>/crops
#   clip roots default to data/synth/calib_fg data/synth/calib_proc
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?usage: scripts/text_eval_windows.sh NAME [options] [CLIP_ROOT...]}"
shift
source scripts/_tmux.sh
source scripts/_windows.sh
in_tmux_window "text-eval-$name" "$name" "$@"

det=data/models/text_det.json; rec=data/models/text_rec.json; lex=data/models/text_lexicon.json
gpu=geforce; dest=""; extra=(); roots=(); dump=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --det) det="$2"; shift 2 ;;
        --rec) rec="$2"; shift 2 ;;
        --lexicon) lex="$2"; shift 2 ;;
        --thresh) extra+=(--thresh "$2"); shift 2 ;;
        --scales) extra+=(--scales "$2"); shift 2 ;;
        --show) extra+=(--show "$2"); shift 2 ;;
        --ctc-margin) extra+=(--ctc-margin "$2"); shift 2 ;;
        --end-pad) extra+=(--end-pad "$2"); shift 2 ;;
        --heights) extra+=(--heights "$2"); shift 2 ;;
        --gpu) gpu="$2"; shift 2 ;;
        --dest) dest="$2"; shift 2 ;;
        --dump) dump=1; shift ;;
        --*) echo "unknown option $1" >&2; exit 2 ;;
        *) roots+=("$1"); shift ;;
    esac
done
[[ ${#roots[@]} -gt 0 ]] || roots=(data/synth/calib_fg data/synth/calib_proc)

if [[ -z "$dest" ]]; then
    dest="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")/brandmask-text"
fi
win_init "$dest"
log "text eval '$name': det=$det rec=$rec lexicon=$lex gpu=$gpu clips=${roots[*]} dest=$WIN_DEST"
win_sync_sources
win_sync_data "${roots[@]}"
# models under a per-run name (training may overwrite data/models while this runs)
mkdir -p "$WIN_DEST/data/text-eval/$name"
cp "$det" "$WIN_DEST/data/text-eval/$name/det.json"
cp "$rec" "$WIN_DEST/data/text-eval/$name/rec.json"
cp "$lex" "$WIN_DEST/data/text-eval/$name/lexicon.json"
if [[ $dump == 1 ]]; then
    rm -rf "$WIN_DEST/data/text-eval/$name/crops"
    extra+=(--dump "data/text-eval/$name/crops")
fi
win_wait_msvc
win_cargo build --release -p brandmask-cli --example text_eval 2>&1 | tail -n 1 | tee -a "$LOG"
WGPU_ADAPTER_NAME="$gpu" win_cargo run --release -q -p brandmask-cli --example text_eval -- \
    --det "data/text-eval/$name/det.json" --rec "data/text-eval/$name/rec.json" --lexicon "data/text-eval/$name/lexicon.json" \
    "${extra[@]}" "${roots[@]}" 2>&1 | sed -u 's/\r$//' | tee -a "$LOG"
if [[ $dump == 1 ]]; then
    mkdir -p "data/text-eval/$name"
    rsync -a --delete "$WIN_DEST/data/text-eval/$name/crops/" "data/text-eval/$name/crops/"
    log "crops: data/text-eval/$name/crops"
fi
log "done"
