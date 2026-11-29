"""Preview of the classifier's training views: for a few real-ad crops, rows of
original | augment_128 | augment_strong x3 | augment_strong then rotate_views(deskew) x3 (the order training uses).

Usage: python ml/aug_preview.py --real DIR --out PNG [--n 6] [--seed 0]
"""
import argparse

import numpy as np
import torch
from PIL import Image

from cls_common import augment_128, augment_strong, rotate_views, to_float


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    crops = np.load(f"{a.real}/crops.npy", mmap_mode="r")
    kind = np.load(f"{a.real}/meta.npz")["kind"]
    rng = np.random.default_rng(a.seed)
    ii = np.sort(rng.choice(np.nonzero(kind == 0)[0], a.n, replace=False))
    x = to_float(torch.from_numpy(np.ascontiguousarray(crops[ii])))
    g = torch.Generator().manual_seed(a.seed)
    cols = [x, augment_128(x.clone(), g)]
    cols += [augment_strong(x.clone(), g) for _ in range(3)]
    cols += [rotate_views(augment_strong(x.clone(), g), "deskew", g) for _ in range(3)]
    grid = torch.cat([torch.cat([c[i] for c in cols], 2) for i in range(len(ii))], 1)
    Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)).save(a.out)
    print(f"wrote {a.out}: rows = crops {ii.tolist()}; columns = original, augment_128, strong x3, strong + deskew x3")


if __name__ == "__main__":
    main()
