"""Exports the hand-masked real ads (data/real_ads) as stage-2 classifier crops.

Every "brand" shape with a "brand_names" slug becomes one 128x128 crop (ml/cls_data.py crop_square:
square of 1.2 x the shape's longest side, edge-replicated). Slugs are mapped onto the classifier's
brands (data/models/stage2/head.json, the 133 brands of ml/brand_spend.tsv) directly or via ALIASES;
every other slug is "other branding" (kind = KIND_UNK). Ignore shapes give hard-ambiguous crops
(kind = KIND_IGN) and random boxes away from every shape give "not branding" crops (KIND_FOOT).

Split by video (never by frame, so crops of one ad stay together): val = data/real_ads/val_videos.txt
(the segmenter's fixed val ads), test = a stable ~10% of the other videos (crc32 of the name), train =
the rest.

Output (default data/real_ads/cls_export/, not in git):
  crops.npy  uint8 [N,128,128,3] (memory-mappable)
  meta.npz   kind int8, brand int16 (index into brands, -1 = not a classifier brand), split int8
             (0 train, 1 val, 2 test), video int16 (index into videos), frame int16 (tNNNN),
             side float32 (crop side in 640x360 frame px), shape_px float32 (shape area in px),
             names (json: brands, videos, slugs, splits) and slug int16 (index into slugs, -1 none)
  summary.json  counts per kind / split / brand.

Usage: python -I ml/real_ads_cls_export.py [--root data/real_ads] [--out DIR] [--foot-per-frame 2]
"""
import argparse
import json
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = 128
KIND_POS, KIND_UNK, KIND_FOOT, KIND_IGN = 0, 1, 2, 4
SPLITS = ["train", "val", "test"]

# real-ads slug -> classifier brand slug (only where the classifier uses a different slug for the
# same mark; sub-brands with their own logotype stay "other branding")
ALIASES = {
    "samsung-galaxy": "galaxy",
    "gm": "general-motors",
    "google-pixel": "pixel",
    "sony-pictures-animation": "sony-pictures",
    "sony-pictures-core": "sony-pictures",
    "garnier-fructis": "garnier",
    "gillette-labs": "gillette",
    "gillette-mach3": "gillette",
    "gillette-atra": "gillette",
}


def shape_box(s):
    if isinstance(s[0], (int, float)):
        return [float(v) for v in s]
    xs = [p[0] for p in s]
    ys = [p[1] for p in s]
    return [min(xs), min(ys), max(xs), max(ys)]


def shape_area(s):
    if isinstance(s[0], (int, float)):
        return max(0.0, (s[2] - s[0]) * (s[3] - s[1]))
    a = 0.0
    for (x0, y0), (x1, y1) in zip(s, s[1:] + s[:1]):
        a += x0 * y1 - x1 * y0
    return abs(a) / 2


def crop_at(frame, cx, cy, side):
    H, W = frame.shape[:2]
    s = max(2, int(round(side)))
    ax, ay = int(round(cx - s / 2)), int(round(cy - s / 2))
    xs = np.clip(np.arange(ax, ax + s), 0, W - 1)
    ys = np.clip(np.arange(ay, ay + s), 0, H - 1)
    sub = frame[ys][:, xs]
    img = Image.fromarray(np.ascontiguousarray(sub))
    method = Image.BOX if img.width > OUT else Image.BILINEAR
    return np.asarray(img.resize((OUT, OUT), method))


def crop_square(frame, box):
    x0, y0, x1, y1 = box
    side = max(2.0, 1.2 * max(x1 - x0, y1 - y0))
    return crop_at(frame, (x0 + x1) / 2, (y0 + y1) / 2, side), side


def occupancy(shapes, W, H):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for s in shapes:
        if isinstance(s[0], (int, float)):
            d.rectangle([s[0] - 4, s[1] - 4, s[2] + 4, s[3] + 4], fill=255)
        else:
            x0, y0, x1, y1 = shape_box(s)
            d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], fill=255)
    return np.asarray(m) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--head", default="data/models/stage2/head.json")
    ap.add_argument("--out", default="data/real_ads/cls_export")
    ap.add_argument("--foot-per-frame", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    brands = json.load(open(a.head))["brands"]
    bidx = {b: i for i, b in enumerate(brands)}
    for k, v in ALIASES.items():
        assert v in bidx, f"alias target {v} is not a classifier brand"
    val = set((root / "val_videos.txt").read_text().split())
    rng = np.random.default_rng(a.seed)

    videos, slugs = [], []
    sidx = {}
    rows = {k: [] for k in ["kind", "brand", "split", "video", "frame", "side", "shape_px", "slug"]}
    n_est = 0
    anns = sorted((root / "ann").glob("*.json"))
    for f in anns:
        n_est += sum(len(fr.get("brand", [])) + len(fr.get("ignore", [])) + a.foot_per_frame
                     for fr in json.load(open(f)).values())
    crops = np.lib.format.open_memmap(out / "crops.tmp.npy", mode="w+", dtype=np.uint8, shape=(n_est, OUT, OUT, 3))
    n = 0
    skipped = Counter()

    def add(crop, **kw):
        nonlocal n
        crops[n] = crop
        for k, v in kw.items():
            rows[k].append(v)
        n += 1

    for f in anns:
        video = f.stem
        fdir = root / "frames" / video
        if not fdir.is_dir():
            skipped["video without frames"] += 1
            continue
        split = 1 if video in val else (2 if zlib.crc32(video.encode()) % 10 == 0 else 0)
        vi = len(videos)
        videos.append(video)
        for fname, fr in json.load(open(f)).items():
            p = fdir / f"{fname}.png"
            if not p.exists():
                skipped["missing frame"] += 1
                continue
            frame = np.asarray(Image.open(p).convert("RGB"))
            H, W = frame.shape[:2]
            fi = int(fname[1:])
            names = fr.get("brand_names", [None] * len(fr.get("brand", [])))
            for s, slug in zip(fr.get("brand", []), names):
                box = shape_box(s)
                if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                    skipped["degenerate shape"] += 1
                    continue
                crop, side = crop_square(frame, box)
                target = ALIASES.get(slug, slug)
                b = bidx.get(target, -1)
                if slug not in sidx and slug is not None:
                    sidx[slug] = len(slugs)
                    slugs.append(slug)
                add(crop, kind=KIND_POS if b >= 0 else KIND_UNK, brand=b, split=split, video=vi, frame=fi,
                    side=side, shape_px=shape_area(s), slug=sidx.get(slug, -1))
            for s in fr.get("ignore", []):
                box = shape_box(s)
                if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                    continue
                crop, side = crop_square(frame, box)
                add(crop, kind=KIND_IGN, brand=-1, split=split, video=vi, frame=fi, side=side,
                    shape_px=shape_area(s), slug=-1)
            occ = occupancy(fr.get("brand", []) + fr.get("ignore", []), W, H)
            for _ in range(a.foot_per_frame):
                for _try in range(20):
                    side = float(rng.uniform(16, 160))
                    cx, cy = rng.uniform(side / 2, W - side / 2), rng.uniform(side / 2, H - side / 2)
                    x0, y0 = int(cx - side / 2), int(cy - side / 2)
                    if not occ[max(0, y0):y0 + int(side), max(0, x0):x0 + int(side)].any():
                        add(crop_at(frame, cx, cy, side), kind=KIND_FOOT, brand=-1, split=split, video=vi,
                            frame=fi, side=side, shape_px=0.0, slug=-1)
                        break

    crops.flush()
    del crops
    tmp = np.load(out / "crops.tmp.npy", mmap_mode="r")
    final = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.uint8, shape=(n, OUT, OUT, 3))
    for i in range(0, n, 4096):
        j = min(i + 4096, n)
        final[i:j] = tmp[i:j]
    final.flush()
    del final, tmp
    (out / "crops.tmp.npy").unlink()

    dt = {"kind": np.int8, "brand": np.int16, "split": np.int8, "video": np.int16, "frame": np.int16,
          "side": np.float32, "shape_px": np.float32, "slug": np.int16}
    meta = {k: np.asarray(v, dt[k]) for k, v in rows.items()}
    names = json.dumps({"brands": brands, "videos": videos, "slugs": slugs, "splits": SPLITS,
                        "kinds": {"pos": KIND_POS, "unk": KIND_UNK, "foot": KIND_FOOT, "ign": KIND_IGN},
                        "aliases": ALIASES})
    np.savez(out / "meta.npz", names=np.array(names), **meta)

    kinds = {v: k for k, v in json.loads(names)["kinds"].items()}
    per_brand = Counter(brands[b] for b, k in zip(meta["brand"], meta["kind"]) if k == KIND_POS)
    summary = {
        "crops": n,
        "videos": len(videos),
        "by_kind": {kinds[k]: int((meta["kind"] == k).sum()) for k in kinds},
        "by_split": {SPLITS[s]: int((meta["split"] == s).sum()) for s in range(3)},
        "videos_by_split": {SPLITS[s]: len({v for v, sp in zip(meta["video"], meta["split"]) if sp == s})
                            for s in range(3)},
        "classifier_brands_covered": len(per_brand),
        "classifier_brands_missing": [b for b in brands if b not in per_brand],
        "pos_per_brand": dict(per_brand.most_common()),
        "skipped": dict(skipped),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "pos_per_brand"}, indent=1))


if __name__ == "__main__":
    main()
