"""Text branch: a text-region map net and a CTC line recogniser for wordmark logos.

Two small fully convolutional nets, trained on synthetic renders (Windows fonts + library
wordmark logos) pasted on real footage with perspective / cylinder / cloth warps:

* det: frame downscaled by 2 (1280x720 for 2560x1440) -> per 4x4 input px cell (8 native px):
  text logit, log2 text height (native px), cos 2a, sin 2a of the local baseline angle a.
  Text-line boxes are shrunk vertically (EAST-style) so stacked lines stay separate.
* rec: a 32 px tall gray crop of one text line (rectified along the predicted angle) ->
  per 4 px column logits over blank + CHARSET; greedy CTC decoding happens on the CPU in Rust.

The crop recipe (axis, extents, padding, supersampled bilinear sampling, gray conversion) is
mirrored exactly by crates/detect/src/text.rs + crates/gpu/src/shaders/text_crop.wgsl.

Inference does not use Python: `--out` is a JSON file with BN-folded conv weights (layout
[cout][cin][kh][kw]), the lexicon (ml/text_lexicon.py) and selftest vectors.

Usage (scripts/train_text.sh): python train_text.py --what det|rec --footage DIR --library DIR
    --fonts DIR --out FILE [--steps N] [--workers N]
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["det", "rec", "preview"], required=True)
    ap.add_argument("--footage", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    # data generation is torch-free (worker processes import only this file + text_data)
    from text_data import IGNORE, lexicon, list_backgrounds, list_fonts, list_logos, log, preview

    random.seed(a.seed)
    fonts = list_fonts(a.fonts)
    logos = list_logos(a.library)
    bgs = list_backgrounds(a.footage)
    n_text = sum(1 for _, l in logos if l and l != IGNORE)
    log(f"{len(fonts)} fonts, {len(logos)} logo variants ({n_text} with text lines), {len(bgs)} background frames, {len(lexicon())} lexicon brands")
    if a.what == "preview":
        return preview(a, fonts, logos, bgs)
    import numpy as np
    import torch

    from train_text_nets import train_det, train_rec

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {device}{' ' + torch.cuda.get_device_name(0) if device == 'cuda' else ''}")
    if a.what == "det":
        a.batch, a.lr = a.batch or 16, a.lr or 2e-3
        train_det(a, fonts, logos, bgs, device)
    else:
        a.batch, a.lr = a.batch or 96, a.lr or 1.5e-3
        train_rec(a, fonts, logos, bgs, device)


if __name__ == "__main__":
    main()
