#!/bin/sh
# Loss ablation for the stage-1 segmenter on the hand-masked real ads.
# Packs: data/real_ads/packs/real_train_abl (1119 ads) and real_val_abl (147 held-out ads:
# val_videos.txt + crc32%10==0), built by hand before this script.
# Each run: s1 from scratch, 15 epochs x 200 steps, batch 16, best epoch by iou*inst50.
# Logs: logs/abl_<name>.log, checkpoints data/real_ads/models/abl_<name>.pt (+ .history.json),
# summary: logs/abl_summary.tsv
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/brandmask-ml/venv/bin/python}"
EP=${EP:-15}; ST=${ST:-200}
run() {
  name=$1; shift
  ck=data/real_ads/models/abl_$name.pt
  [ -f "${ck%.pt}.history.json" ] && { echo "skip $name"; return; }
  (cd ml && $PY train_segmenter.py --packs ../data/real_ads/packs --train real_train_abl --val real_val_abl \
      --out ../$ck --arch s1 --epochs $EP --steps-per-epoch $ST --batch 16 --select "iou*inst50" "$@") \
      > logs/abl_$name.log 2>&1
  echo "done $name $(date +%H:%M)"
}
run base
run base_seed2 --seed 2
run tw0.5 --tversky-weight 0.5
run tw2 --tversky-weight 2
run bce_only --tversky-weight 0
run dice --alpha 0.5 --beta 0.5
run size6400 --size-weight-ref 6400 --size-weight-max 8
$PY -I - > logs/abl_summary.tsv <<'EOF'
import json, glob
from pathlib import Path
print("run\tbest_ep\tP\tR\tIoU\tinst50\tinst90\t0-40\t40-80\t80-200\t>=200\tlast_IoU")
for f in sorted(glob.glob("data/real_ads/models/abl_*.history.json")):
    h = json.loads(Path(f).read_text())
    b = max(h, key=lambda e: e["val"]["iou"] * e["val"]["inst50"])
    v = b["val"]; s = v["by_size"]
    print("\t".join([Path(f).name[4:-13], str(b["epoch"]), *(f"{v[k]:.1%}" for k in ("p", "r", "iou", "inst50", "inst90")),
                     *(f"{s[k][0]:.0%}" for k in ("0-40", "40-80", "80-200", ">=200")), f"{h[-1]['val']['iou']:.1%}"]))
EOF
cat logs/abl_summary.tsv
