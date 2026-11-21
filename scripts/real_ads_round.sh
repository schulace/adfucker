#!/bin/sh
# scripts/real_ads_round.sh ROUND [EPOCHS] [STEPS]
# One training round on the hand-masked real ads (ml/real_ads.py, data/real_ads):
#   pack real_train_r<ROUND> = every annotated video not in data/real_ads/val_videos.txt,
#   pack real_val once (the fixed held-out videos, same for every round),
#   train the stage-1 segmenter from scratch (--select iou*inst50), and
#   append the best epoch's validation numbers to data/real_ads/rounds.tsv.
set -e
cd "$(dirname "$0")/.."
R=$1; EP=${2:-25}; ST=${3:-150}; ARCH=${ARCH:-s1}
# ARCH=s1w (or s1n) picks the segmenter width; the round tag gets the arch suffix, the pack is shared
TAG=$R; [ "$ARCH" = s1 ] || TAG=${R}_$ARCH
PY="${PY:-$HOME/brandmask-ml/venv/bin/python}"
D=data/real_ads
VAL=$(cat $D/val_videos.txt)
TR=$(ls $D/ann | sed 's/\.json$//' | grep -vxF "$VAL")
[ -f $D/packs/real_val/index.json ] || $PY -I ml/real_ads.py pack real_val $VAL
if [ ! -f $D/packs/real_train_r$R/index.json ] || [ "$ARCH" = s1 ]; then
  rm -rf $D/packs/real_train_r$R
  $PY -I ml/real_ads.py pack real_train_r$R $TR | tee $D/packs/real_train_r$R.summary
fi
mkdir -p logs $D/models
CK=$D/models/s1_real_r$TAG.pt
(cd ml && $PY train_segmenter.py --packs ../$D/packs --train real_train_r$R --val real_val --out ../$CK \
    --arch $ARCH --epochs $EP --steps-per-epoch $ST --batch 16 --select "iou*inst50") > logs/seg-train-real-r$TAG.log 2>&1
$PY -I - "$CK" "$TAG" "$(cat $D/packs/real_train_r$R.summary)" "$(echo "$TR" | wc -l | tr -d ' ')" >> $D/rounds.tsv <<'EOF'
import json, sys
from pathlib import Path
ck, r, summary, nvid = sys.argv[1:]
h = json.loads(Path(ck).with_suffix(".history.json").read_text())
b = max(h, key=lambda e: e["val"]["iou"] * e["val"]["inst50"])
v = b["val"]
bs = " ".join(f"{k}:{a:.0%}" for k, (a, _, n) in v["by_size"].items())
print(f"r{r}\t{nvid} videos\t{summary.split(':', 1)[1].strip()}\tbest ep {b['epoch']}/{len(h)}\tP {v['p']:.1%}\tR {v['r']:.1%}\tIoU {v['iou']:.1%}\tinst50 {v['inst50']:.1%}\tinst90 {v['inst90']:.1%}\t{bs}")
EOF
tail -1 $D/rounds.tsv
