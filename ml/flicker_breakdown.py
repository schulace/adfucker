"""Where run2's mask flicker comes from, per ground-truth logo and pair of consecutive frames.

Coverage c_t = share of the logo's visible pixels (gt_inst) under the predicted mask. A pair
(t, t+1) is a "dropout" when one side has c >= 0.5 and the other c < 0.1; the low frame is then
attributed to
  - stage 1: no segment of that frame overlaps the logo's box (segments.jsonl),
  - decision: a segment overlaps but none of the overlapping ones is masked,
  - other: a masked segment overlaps but covers little (mask shape / position).
Pairs with both sides >= 0.5 count as "jitter" when their coverage differs by > 0.2.

Usage: python flicker_breakdown.py RUN_DIR SYNTH_ROOT  (RUN_DIR/clip_*/masks, segments.jsonl)
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def main():
    run, gt_root = Path(sys.argv[1]), Path(sys.argv[2])
    tot = collections.Counter()
    by_brand = collections.defaultdict(collections.Counter)
    for clip in sorted(run.glob("clip_*")):
        g = (gt_root / clip.name).resolve()
        labels = [json.loads(line) for line in open(g / "labels.jsonl")]
        segs = collections.defaultdict(list)
        for line in open(clip / "segments.jsonl"):
            s = json.loads(line)
            segs[s["frame"]].append(s)
        cov = collections.defaultdict(dict)  # inst -> frame -> (coverage, brand, bbox)
        for lab in labels:
            f = lab["frame"]
            gi = np.array(Image.open(g / "gt_inst" / f"{f:06d}.png"))
            m = np.array(Image.open(clip / "masks" / f"{f:06d}.png")) >= 128
            for o in lab["instances"]:
                px = gi == o["inst"]
                n = px.sum()
                if n >= 50:
                    cov[o["inst"]][f] = (float((m & px).sum() / n), o["brand"], o["bbox"])
        for inst, fr in cov.items():
            frames = sorted(fr)
            for a, b in zip(frames, frames[1:]):
                if b != a + 1:
                    continue
                (ca, brand, _), (cb, _, _) = fr[a], fr[b]
                tot["pairs"] += 1
                by_brand[brand]["pairs"] += 1
                if max(ca, cb) >= 0.5 and min(ca, cb) < 0.1:
                    low = a if ca < cb else b
                    box = fr[low][2]
                    over = [s for s in segs[low] if overlaps(s["bbox"], box)]
                    kind = "dropout: stage 1" if not over else "dropout: decision" if not any(s["masked"] for s in over) else "dropout: other"
                elif min(ca, cb) >= 0.5 and abs(ca - cb) > 0.2:
                    kind = "jitter"
                else:
                    continue
                tot[kind] += 1
                by_brand[brand][kind] += 1
    n = max(tot["pairs"], 1)
    print(f"{run}: {tot['pairs']} logo frame pairs")
    for k in ["dropout: stage 1", "dropout: decision", "dropout: other", "jitter"]:
        print(f"  {k:18} {tot[k]:5d} ({100 * tot[k] / n:.1f}% of pairs)")
    worst = sorted(by_brand.items(), key=lambda kv: -sum(v for k, v in kv[1].items() if k != "pairs"))[:6]
    for brand, c in worst:
        print(f"  {brand:16} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()) if k != "pairs") + f" (of {c['pairs']} pairs)")


if __name__ == "__main__":
    main()
