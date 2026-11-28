"""Parity fixture for the Rust/Burn stage-2 port (crates/classify): clean brand crops of a
test set with their frame boxes, and the model input exactly as the Python evaluation built
it (the stored 128 px crop area-downscaled to 48 px by cls_common.resize_to).

Writes into --out DIR:
  parity.json          {"set", "items": [{"clip", "frame", "inst", "box": [x0, y0, x1, y1],
                        "variant": "brand/variant", "vis"}, ...]}: box = the instance's
                        pixel bounding box in gt_inst (as ml/cls_data.py cuts it)
  parity.safetensors   "x48" float32 [K,3,48,48]: the evaluation input of each item

Usage (uv environment, CPU only):
  python cls_parity_fixture.py --cache C/cls_test_fg --synth S/cls_test_fg --library L --out DIR
      [--n N] [--seed S]       (default: every clean brand crop)
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.numpy import save_file

from cls_common import resize_to, to_float

KIND_POS = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="crop shards of the test set (clip_*.npz)")
    ap.add_argument("--synth", required=True, help="the synth clips the shards were cut from")
    ap.add_argument("--library", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    variants = json.load(open(Path(a.library) / "library.json"))["variants"]

    rows = []  # (shard, row, clip, frame, inst, variant, vis)
    for f in sorted(Path(a.cache).glob("clip_*.npz")):
        z = np.load(f)
        for i in np.nonzero((z["kind"] == KIND_POS) & (z["jit"] == 0))[0]:
            rows.append((f, int(i), f.stem, int(z["frame"][i]), int(z["inst"][i]), variants[int(z["variant"][i])], float(z["vis"][i])))
    print(f"{len(rows)} clean brand crops", flush=True)
    if a.n and a.n < len(rows):
        rows = sorted(random.Random(a.seed).sample(rows, a.n), key=lambda r: (r[0], r[1]))

    items, xs = [], []
    shard, z, gt_key, gt = None, None, None, None
    for f, i, clip, frame, inst, var, vis in rows:
        if f != shard:
            shard, z = f, np.load(f)
        if (clip, frame) != gt_key:
            gt_key = (clip, frame)
            gt = np.asarray(Image.open(Path(a.synth) / clip / "gt_inst" / f"{frame:06d}.png"))
        ys, xs_ = np.nonzero(gt == inst)
        box = [float(xs_.min()), float(ys.min()), float(xs_.max() + 1), float(ys.max() + 1)]
        items.append({"clip": clip, "frame": frame, "inst": inst, "box": box, "variant": var, "vis": vis})
        xs.append(resize_to(to_float(torch.from_numpy(z["crops"][i:i + 1])), 48, 48)[0].numpy())
        if len(items) % 500 == 0:
            print(f"{len(items)} / {len(rows)}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({"x48": np.ascontiguousarray(np.stack(xs).astype(np.float32))}, str(out / "parity.safetensors"))
    json.dump({"set": Path(a.cache).name, "items": items}, open(out / "parity.json", "w"))
    print(f"wrote {len(items)} items -> {out}", flush=True)


if __name__ == "__main__":
    main()
