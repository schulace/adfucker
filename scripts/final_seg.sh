#!/bin/sh
# Final stage-1 segmenter from the loss grid + augmentation study (reports/loss_grid.md):
# L6 loss (BCE pos_weight 2 with size weights p=0.5, + per-logo focal Tversky, exponent 0.75)
# + copy-paste (adjacent placement) + occlusion + perspective, 30 epochs x 500 steps (5x the grid).
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/brandmask-ml/venv/bin/python}"
ck=data/real_ads/models/seg_l6_aug.pt
(cd ml && $PY train_segmenter.py --packs ../data/real_ads/packs --train real_train_abl --val real_val_abl \
    --out ../$ck --arch s1 --epochs 30 --steps-per-epoch 500 --batch 16 --select "iou*inst50" \
    --tversky instance --tversky-weight 1 --inst-gamma 0.75 --size-weight-ref 6400 --size-weight-max 8 --size-weight-exp 0.5 \
    --copy-paste 0.5 --cp-adjacent 0.7 --occlude 0.5 --persp 0.5 --persp-mag 0.12 --seed 1) > logs/seg_l6_aug.log 2>&1 \
  || { echo "FAILED seg_l6_aug"; exit 1; }
(cd ml && $PY eval_budget.py ../$ck --pack ../data/real_ads/packs/real_val_abl \
    --thresholds 0.01 0.02 0.05 0.1 0.2 0.3 0.5 --budgets 1 2 4 8 16 0 --out ../logs/grid_budget/seg_l6_aug.json) \
    > logs/grid_budget/seg_l6_aug.txt 2>&1
echo "done seg_l6_aug $(date +%H:%M)"
