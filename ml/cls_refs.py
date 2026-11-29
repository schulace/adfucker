"""Rendered reference views for the stage-2 classifier's "rendered reference" inference mode:
for each library variant, N random synthetic views of its rgba.png (perspective, scale,
rotation, lighting, blur, JPEG) composited on random training-footage crops, framed with the
same crop rule as the extractor (square = 1.2 x the logo's longest side) at 128x128.

Output: <out>.npz with crops uint8 [V*N,128,128,3], variant int16 [V*N]; or, if --out does not end
in .npz, a directory with crops.npy (written sequentially in variant order by ml/npy_writer.py, never through
a writable memory map: flushing a multi-GB memmap crashed Windows; for view sets of several GB)
and variant.npy.
Usage: python cls_refs.py --library L --footage D --frames-train D --out F [--views 20] [--workers 8]
"""
import math
import argparse
import io
import json
import os
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from npy_writer import NpyWriter

from cls_data import OUT, perspective_coeffs, to128

G = {}


def init(frame_paths):
    G["frames"] = frame_paths
    G["cache"] = {}


def footage_crop(rng):
    p = rng.choice(G["frames"])
    if p not in G["cache"]:
        if len(G["cache"]) > 6:
            G["cache"].pop(next(iter(G["cache"])))
        G["cache"][p] = Image.open(p).convert("RGB")
    im = G["cache"][p]
    s = int(min(rng.uniform(100, 700), im.height - 1, im.width - 1))
    x, y = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
    return im.crop((x, y, x + s, y + s)).resize((OUT, OUT), Image.BOX)


def strong_colour(rng, arr):
    """Colour changes a camera and grade make, on the logo layer's RGB (float, 0-255): gamma,
    saturation, a small hue rotation (brand colours identify brands, so at most +-12 deg) and
    sometimes grayscale."""
    rgb = arr[..., :3] / 255.0
    rgb = rgb ** rng.uniform(0.7, 1.4)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[..., None]
    sat = 0.0 if rng.random() < 0.08 else rng.uniform(0.6, 1.35)
    rgb = gray + (rgb - gray) * sat
    a = math.radians(rng.uniform(-12, 12))
    # Hue rotation about the gray axis (Rodrigues on the unit diagonal).
    k = np.ones(3) / math.sqrt(3)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)
    rgb = rgb @ R.T
    arr[..., :3] = np.clip(rgb * 255.0, 0, 255)
    return arr


def view(rng, tpl, strong=False):
    """One synthetic view of an RGBA template, framed at 128x128. `strong`: a wider homography
    (out-of-plane tilt; in-plane rotation stays +-15 deg, since the runtime deskews crops before the
    classifier, decisions.md 3.11) and the colour changes of strong_colour; off, the random stream
    (and so every view) is the same as before the option existed."""
    layer = tpl.rotate(rng.uniform(-15, 15), resample=Image.BICUBIC, expand=True)
    w, h = layer.size
    j = 0.2 if strong else 0.08
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(x + rng.uniform(-j, j) * w, y + rng.uniform(-j, j) * h) for x, y in src]
    sx = rng.uniform(0.85, 1.15)
    dst = [(x * sx, y) for x, y in dst]
    mx, my = min(p[0] for p in dst), min(p[1] for p in dst)
    dst = [(x - mx, y - my) for x, y in dst]
    W, H = int(max(p[0] for p in dst)) + 1, int(max(p[1] for p in dst)) + 1
    layer = layer.transform((W, H), Image.PERSPECTIVE, perspective_coeffs(src, dst), Image.BICUBIC)
    bb = layer.getchannel("A").point(lambda a: 255 if a > 32 else 0).getbbox()
    if bb:
        layer = layer.crop(bb)
    target = OUT / 1.2 * rng.uniform(0.9, 1.0)
    s = target / max(layer.size)
    layer = layer.resize((max(1, round(layer.width * s)), max(1, round(layer.height * s))), Image.LANCZOS)
    arr = np.asarray(layer).astype(np.float32)
    gain = rng.uniform(0.65, 1.2) * np.array([rng.uniform(0.92, 1.08) for _ in range(3)])
    arr[..., :3] = np.clip(arr[..., :3] * gain + rng.uniform(-30, 30), 0, 255)
    if strong:
        arr = strong_colour(rng, arr)
    layer = Image.fromarray(arr.astype(np.uint8), "RGBA")
    canvas = footage_crop(rng).convert("RGBA")
    canvas.alpha_composite(layer, ((OUT - layer.width) // 2, (OUT - layer.height) // 2))
    img = canvas.convert("RGB")
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(40, 90))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return np.asarray(img)


def render_variant(job):
    vi, path, n, seed, strong = job
    rng = random.Random(seed * 100003 + vi)
    tpl = Image.open(path).convert("RGBA")
    s = 320 / max(tpl.size)
    if s < 1:
        tpl = tpl.resize((max(1, round(tpl.width * s)), max(1, round(tpl.height * s))), Image.LANCZOS)
    return vi, np.stack([view(rng, tpl, strong) for _ in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--footage", required=True, help="data/footage/frames")
    ap.add_argument("--frames-train", required=True, help="dir naming the training background clips")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--strong", action="store_true", help="wider homography (tilt), gamma / saturation / hue / grayscale (strong_colour)")
    a = ap.parse_args()
    lib = Path(a.library)
    variants = json.load(open(lib / "library.json"))["variants"]
    frames = []
    for name in sorted(os.listdir(a.frames_train)):
        frames += sorted(str(p) for p in (Path(a.footage) / name).glob("*.png"))
    print(f"{len(variants)} variants x {a.views} views on {len(frames)} footage frames", flush=True)
    as_dir = not a.out.endswith(".npz")
    if as_dir:
        tmp_dir = Path(a.out + ".tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        crops = NpyWriter(tmp_dir / "crops.npy", (len(variants) * a.views, OUT, OUT, 3), np.uint8)
    else:
        crops = np.zeros((len(variants) * a.views, OUT, OUT, 3), np.uint8)
    jobs = [(i, str(lib / v / "rgba.png"), a.views, a.seed, a.strong) for i, v in enumerate(variants)]
    with Pool(a.workers, initializer=init, initargs=(frames,)) as pool:
        # ordered: the directory form is written sequentially
        for k, (vi, c) in enumerate(pool.imap(render_variant, jobs, chunksize=4)):
            assert vi == k, (vi, k)
            if as_dir:
                crops.write(c)
            else:
                crops[vi * a.views:(vi + 1) * a.views] = c
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(variants)}", flush=True)
    variant = np.repeat(np.arange(len(variants), dtype=np.int16), a.views)
    if as_dir:
        crops.close()
        np.save(tmp_dir / "variant.npy", variant)
        os.replace(tmp_dir, a.out)
        print(f"wrote {a.out}", flush=True)
        return
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, crops=crops, variant=variant)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
