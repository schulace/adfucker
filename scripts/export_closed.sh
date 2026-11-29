#!/usr/bin/env bash
# Export a closed-loop run (ml/train_joint.py output) as the extension's models, rebuild the app and check it, as
# scripts/kdreal.sh did for the shipped closed_hr_kd (decisions 7.6 follow-up: B seed 1 of scripts/cls_more_aug.sh).
#   1. segmenter: RUN/ckpt.pt -> RUN/seg_only.pt -> ml/seg_export.py -> data/models/seg_NAME
#   2. classifier: ml/cls_export_burn.py (not-branding bias 2, deskew) -> data/models/stage2_NAME
#   3. copy both into extension/models/ (config.json's _native note names them)
#   4. rebuild native run2 (the parity reference) and the extension: wasm engine + zip (scripts/package_extension.sh)
#   5. browser parity with native run2 on the parity frames (scripts/ext_test.sh parity)
#   6. the per-commit Chrome bench (scripts/bench.sh) -> logs/export-closed.bench
# Usage: scripts/export_closed.sh RUN=data/runs/closed_more_aug_b NAME=closed_aug_b   (rerun to resume)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
for kv in "$@"; do [[ $kv == [A-Z_]*=* ]] && export "$kv"; done
in_job_window export-closed "$@"
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1
: "${RUN:?RUN= a closed-loop run dir}" "${NAME:?NAME= the export name}"
cache=$ML_HOME/cls_cache
seg_dir=data/models/seg_$NAME
cls_dir=data/models/stage2_$NAME
run_py() { "$@" 2>&1 | sed -u 's/\r$//' | grep --line-buffered -vE "xFormers|Warning" | tee -a "$LOG"; }

if [[ ! -f $seg_dir/segmenter.safetensors ]]; then
    log "export segmenter $RUN -> $seg_dir"
    # seg_export.py reads a segmenter checkpoint ({arch, model}); the joint checkpoint keeps it under "seg"
    "$PY" -c "
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
torch.save({'arch': c['arch'], 'model': c['seg'], 'source': '../' + sys.argv[1], 'finetuned_from': '../' + c['args']['seg']}, sys.argv[2])
" "$RUN/ckpt.pt" "$RUN/seg_only.pt"
    (cd ml && run_py "$PY" seg_export.py --ckpt "../$RUN/seg_only.pt" --out "../$seg_dir")
    [[ -f $seg_dir/segmenter.safetensors ]] || { log "segmenter export failed"; exit 1; }
fi
if [[ ! -f $cls_dir/student.safetensors ]]; then
    log "export classifier $RUN -> $cls_dir (not-branding bias 2, deskew)"
    with_gpu_lock run_py "$PY" ml/cls_export_burn.py --cache "$(w "$cache")" --library "$(w data/library_bench)" --spend "$(w ml/brand_spend.tsv)" \
        --ckpt "$(w "$RUN/ckpt.pt")" --out "$(w "$cls_dir")" --not-branding-bias 2 --deskew
    [[ -f $cls_dir/student.safetensors ]] || { log "classifier export failed"; exit 1; }
fi

log "copy into extension/models"
cp "$seg_dir/segmenter.safetensors" "$seg_dir/segmenter.json" extension/models/
cp "$cls_dir/student_arch.json" "$cls_dir/student.safetensors" "$cls_dir/head.json" "$cls_dir/head.safetensors" extension/models/classifier/

log "rebuild native run2 (parity reference) and the extension (wasm engine + package)"
run_py cargo build --release -p brandmask-cli
run_py bash scripts/package_extension.sh

log "browser parity with native run2"
BM_IN_WINDOW=1 run_py bash scripts/ext_test.sh parity
log "Chrome bench"
BM_IN_WINDOW=1 bash scripts/bench.sh 2>&1 | tee logs/export-closed.bench | tee -a "$LOG"
log "done: $seg_dir, $cls_dir in extension/models; parity and bench above (logs/export-closed.bench)"
