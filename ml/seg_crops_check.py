"""Checks and summarises segment-crop shards (brandmask seg-crops).

Per set: row counts by kind, positives as whole logos / fragments, not-branding segments that
partly overlap a logo, crops per frame; with --synth, re-crops --sample random rows from the
frames with ml/cls_data.py crop_square (the training-crop rule) and reports the pixel difference
to the shard's crop (the Rust side resizes like PIL; small rounding differences are expected).

Usage: python seg_crops_check.py --shards DIR [--synth SYNTH_ROOT] [--sample 64] [--json OUT]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from cls_common import FIELDS
from cls_data import crop_square


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--synth", default="")
    ap.add_argument("--sample", type=int, default=64)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    files = sorted(Path(a.shards).glob("clip_*.npz"))
    cols = {k: [] for k in FIELDS + ["clip", "row", "seg_box"]}
    for f in files:
        with np.load(f) as z:
            n = len(z["kind"])
            assert z["crops"].shape == (n, 128, 128, 3), (f, z["crops"].shape)
            for k in FIELDS + ["seg_box"]:
                cols[k].append(z[k])
            cols["clip"].append(np.full(n, int(f.stem.split("_")[1])))
            cols["row"].append(np.arange(n))
    d = {k: np.concatenate(v) for k, v in cols.items()}
    kind = d["kind"]
    pos = kind == 0
    ovl = np.maximum(d["seg_cov"], d["seg_frac"])
    frames = len({(c, f) for c, f in zip(d["clip"], d["frame"])})
    st = {"shards": len(files), "rows": int(len(kind)), "frames_with_segments": frames,
          "kind": np.bincount(kind, minlength=3).tolist(),
          "pos_whole": int((pos & (d["seg_cov"] >= 0.5)).sum()), "pos_fragment": int((pos & (d["seg_cov"] < 0.5)).sum()),
          "pos_frac_lt_0.5": int((pos & (d["seg_frac"] < 0.5)).sum()),
          "not_branding_ambiguous_0.25": int(((kind == 2) & (ovl >= 0.25)).sum()),
          "not_branding_touching_0.05": int(((kind == 2) & (ovl >= 0.05)).sum()),
          "pos_vis_ge80": int((pos & (d["vis"] >= 80)).sum()),
          "side_quantiles": np.quantile(d["side"], [0.1, 0.5, 0.9]).round(1).tolist() if len(kind) else [],
          "source": np.unique(d["source"]).tolist(), "jit": np.unique(d["jit"]).tolist(),
          "bg": np.bincount(d["bg"] + 1, minlength=4).tolist()}
    if a.synth and len(kind):
        rng = random.Random(0)
        idx = rng.sample(range(len(kind)), min(a.sample, len(kind)))
        diffs = []
        for i in idx:
            clip, row, fr = int(d["clip"][i]), int(d["row"][i]), int(d["frame"][i])
            frame = np.asarray(Image.open(Path(a.synth) / f"clip_{clip:04d}" / "frames" / f"{fr:06d}.png").convert("RGB"))
            ref, side = crop_square(frame, tuple(float(v) for v in d["seg_box"][i]))
            with np.load(files[[int(f.stem.split("_")[1]) for f in files].index(clip)]) as z:
                got = z["crops"][row]
            assert abs(side - d["side"][i]) < 1.01, (side, d["side"][i])
            diffs.append(np.abs(ref.astype(int) - got.astype(int)))
        diffs = np.stack(diffs)
        st["recrop"] = {"n": len(idx), "mean_abs": float(diffs.mean()), "max_abs": int(diffs.max()),
                        "share_px_off_by_gt1": float((diffs > 1).mean())}
    print(json.dumps(st, indent=1))
    if a.json:
        json.dump(st, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
