#!/bin/sh
# Augmentation runs (copy-paste, occlusion, perspective) on top of the loss chosen by the loss grid
# (scripts/loss_grid.sh). Each variant is a single change against the grid's winning cell.
# 1. Ranks grid cells by solo@4 (eval_budget: share of logos alone in one of the top-4 segments of
#    their frame, best threshold), averaged over both seeds -> logs/grid_ranking.tsv; the top cell's
#    loss flags are read back from its seed-2 checkpoint.
# 2. Trains that loss + each augmentation (ml/train_segmenter.py copy_paste / occlude / perspective),
#    2 seeds per variant; the grid's own two runs of the winning cell are the control. Same schedule.
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/brandmask-ml/venv/bin/python}"
EP=${EP:-15}; ST=${ST:-200}
LOSS=$($PY -I - <<'EOF'
import json, glob, re, torch
from collections import defaultdict
solo = defaultdict(list)
for f in glob.glob("logs/grid_budget/*.json"):
    name = f.split("/")[-1][:-5]
    if name.startswith("cp_"):
        continue
    rows = list(json.load(open(f)).values())[0]["rows"]
    s4 = max(r["solo"] for r in rows if r["budget"] == 4)
    s8 = max(r["solo"] for r in rows if r["budget"] == 8)
    solo[re.sub(r"_s\d+$", "", name)].append((s4, s8))
rank = sorted(((sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v), k, len(v)) for k, v in solo.items()), reverse=True)
with open("logs/grid_ranking.tsv", "w") as out:
    out.write("cell\tsolo@4\tsolo@8\tseeds\n")
    for s4, s8, k, n in rank:
        out.write(f"{k}\t{s4:.1%}\t{s8:.1%}\t{n}\n")
best = rank[0][2]
import os
ck = f"data/real_ads/models/grid_{best}_s2.pt"  # s1 of L4 p=0.5 is the older ablation run (fewer args)
ck = ck if os.path.exists(ck) else ck[:-6] + "_s1.pt"
a = torch.load(ck, map_location="cpu", weights_only=False)["args"]
keys = ["pos_weight", "tversky", "tversky_weight", "alpha", "beta", "inst_gamma", "focal_gamma",
        "size_weight_ref", "size_weight_exp", "size_weight_max", "sep_w0", "sep_sigma"]
print(best, " ".join(f"--{k.replace('_', '-')} {a[k]}" for k in keys))
EOF
)
set -- $LOSS; BEST=$1; shift; FLAGS="$*"
echo "best cell $BEST: $FLAGS"
mkdir -p logs/grid_budget
run() {
  name=$1; shift
  ck=data/real_ads/models/grid_$name.pt
  if [ ! -f "${ck%.pt}.history.json" ]; then
    (cd ml && $PY train_segmenter.py --packs ../data/real_ads/packs --train real_train_abl --val real_val_abl \
        --out ../$ck --arch s1 --epochs $EP --steps-per-epoch $ST --batch 16 --select "iou*inst50" $FLAGS "$@") \
        > logs/grid_$name.log 2>&1 || { echo "FAILED $name"; return; }
  fi
  [ -f logs/grid_budget/$name.json ] || (cd ml && $PY eval_budget.py ../$ck --pack ../data/real_ads/packs/real_val_abl \
      --thresholds 0.01 0.02 0.05 0.1 0.2 0.3 0.5 --budgets 1 2 4 8 16 0 --out ../logs/grid_budget/$name.json) \
      > logs/grid_budget/$name.txt 2>&1
  echo "done $name $(date +%H:%M)"
}
# all three together first (added 2026-11-22 at the user's request): if the combination matches or
# beats the best single augmentation, use it
run all_s1 --copy-paste 0.5 --cp-adjacent 0.7 --occlude 0.5 --persp 0.5 --persp-mag 0.12 --seed 1
run all_s2 --copy-paste 0.5 --cp-adjacent 0.7 --occlude 0.5 --persp 0.5 --persp-mag 0.12 --seed 2
for s in 1 2; do
  run cp_rand_s$s  --copy-paste 0.5 --cp-adjacent 0 --seed $s              # Ghiasi-style random placement
  run cp_adj_s$s   --copy-paste 0.5 --cp-adjacent 0.7 --seed $s            # mostly 0-8 px beside a logo
  run cp_small_s$s --copy-paste 0.5 --cp-adjacent 0.7 --cp-scale 0.3 1.0 --seed $s  # + shrunk pastes
  run occ_s$s       --occlude 0.5 --seed $s                                 # partial occluders over logos
  run persp_s$s     --persp 0.5 --persp-mag 0.12 --seed $s                  # camera-angle warp
  run occpersp_s$s  --occlude 0.5 --persp 0.5 --persp-mag 0.12 --seed $s
done
echo "augmentation runs finished $(date)"
