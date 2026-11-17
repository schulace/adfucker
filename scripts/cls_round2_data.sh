#!/usr/bin/env bash
# Stage-2 distillation round: all CPU-side data steps, one after another (each step holds the
# shared CPU lock logs/cpu.lock itself, so other agents' heavy jobs can run between steps):
#   1. synth cls_test_fg (800 clips, held-out footage)   2. extract its crops (test fonts)
#   3. pack r1 (first-round training data, for student tuning with the old teacher)
#   4. synth cls_train_fg_d (1200) + cls_train_proc_b (300)   5. extract them
#   6. render 160 training views per variant (seed 778)       7. pack r2 (all training data)
# Every step is resumable / skipped when complete. Runs in tmux window brandmask:cls-data,
# log logs/cls-data.log (each step also logs to its own logs/cls-<step>.log).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window cls-data "$@"
export BM_NO_TMUX=1
step() { log "step: $*"; "$@" || { log "step failed: $*"; exit 1; }; }
step scripts/cls_synth.sh --set cls_test_fg:800:9401:test
step scripts/cls_extract.sh --workers 8 --only cls_test_fg=data/synth/cls_test_fg:800:test
step scripts/cls_distill.sh pack --name r1 --sets "cls_train_fg_a cls_train_fg_b cls_train_proc cls_train_fg_c" --refs refs_train_v40.npz
step scripts/cls_synth.sh --set cls_train_fg_d:1200:9104:fg --set cls_train_proc_b:300:9204
mkdir -p data/synth/cls_train_fg_d data/synth/cls_train_proc_b
step scripts/cls_extract.sh --workers 8 --only cls_train_fg_d=data/synth/cls_train_fg_d:1200 \
    --only cls_train_proc_b=data/synth/cls_train_proc_b:300
step scripts/cls_views.sh --views 160 --seed 778 --name refs_train_v160 --workers 8
step scripts/cls_distill.sh pack --name r2 \
    --sets "cls_train_fg_a cls_train_fg_b cls_train_proc cls_train_fg_c cls_train_fg_d cls_train_proc_b" \
    --refs refs_train_v160
log "all data steps done"
