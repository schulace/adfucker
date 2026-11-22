#!/bin/sh
# Loss grid for the stage-1 segmenter (cells chosen by the audit in reports/loss_grid.md).
# Same setup as scripts/loss_ablation.sh: s1 from scratch, 15 epochs x 200 steps, batch 16,
# packs real_train_abl / real_val_abl, best epoch by iou*inst50; 2 seeds per cell.
# Resumable: a run with a .history.json is skipped. Each checkpoint is then scored by
# ml/eval_budget.py (recall / solo recall / merged-segment share vs classifier budget) into
# logs/grid_budget/<name>.json. Size weights: ref 6400 px, cap 8, exponent p.
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/brandmask-ml/venv/bin/python}"
EP=${EP:-15}; ST=${ST:-200}
mkdir -p logs/grid_budget
run() {
  name=$1; shift
  ck=data/real_ads/models/grid_$name.pt
  if [ ! -f "${ck%.pt}.history.json" ]; then
    (cd ml && $PY train_segmenter.py --packs ../data/real_ads/packs --train real_train_abl --val real_val_abl \
        --out ../$ck --arch s1 --epochs $EP --steps-per-epoch $ST --batch 16 --select "iou*inst50" "$@") \
        > logs/grid_$name.log 2>&1 || { echo "FAILED $name"; return; }
  fi
  [ -f logs/grid_budget/$name.json ] || (cd ml && $PY eval_budget.py ../$ck --pack ../data/real_ads/packs/real_val_abl \
      --thresholds 0.01 0.02 0.05 0.1 0.2 0.3 0.5 --budgets 1 2 4 8 16 0 --out ../logs/grid_budget/$name.json) \
      > logs/grid_budget/$name.txt 2>&1
  echo "done $name $(date +%H:%M)"
}
SW="--size-weight-ref 6400 --size-weight-max 8 --size-weight-exp"
SEP="--sep-w0 10 --sep-sigma 5"
L1="--tversky none"
L4="--tversky global --tversky-weight 1"
L5="--tversky none --focal-gamma 2"
L6="--tversky instance --tversky-weight 1 --inst-gamma 0.75"
# L4 p=0.5 seed 1 is the earlier ablation run abl_size6400 (identical settings)
[ -f data/real_ads/models/grid_L4_p0.5_s1.history.json ] || {
  cp data/real_ads/models/abl_size6400.pt data/real_ads/models/grid_L4_p0.5_s1.pt
  cp data/real_ads/models/abl_size6400.history.json data/real_ads/models/grid_L4_p0.5_s1.history.json; }
for s in 1 2; do
  run L1_p0.5_s$s     $L1 $SW 0.5 --seed $s
  run L4_p0.5_s$s     $L4 $SW 0.5 --seed $s
  run L6_p0.5_s$s     $L6 $SW 0.5 --seed $s
  run L5_p0.5_s$s     $L5 $SW 0.5 --seed $s
  run L1_p0.5_sep_s$s $L1 $SW 0.5 $SEP --seed $s
  run L6_p0.5_sep_s$s $L6 $SW 0.5 $SEP --seed $s
  run L1_p0.75_s$s    $L1 $SW 0.75 --seed $s
  run L1_p1_s$s       $L1 $SW 1 --seed $s
  run L4_p1_s$s       $L4 $SW 1 --seed $s
  run L6_p0_s$s       $L6 --seed $s
done
echo "grid finished $(date)"
