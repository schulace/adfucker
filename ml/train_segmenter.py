"""Trains the stage-1 segmenter (ml/seg_model.py) on packs written by `brandmask seg-pack`.

Packs are decoded into host RAM as uint8 (x [N,360,640,3], y [N,360,640]); a background thread gathers
random batches and copies them to the GPU, where all augmentation runs:
  - scale (one factor per batch, log-uniform in [--scale-min, --scale-max], antialiased) and a
    random 288x512 crop per sample (padding past the frame: grey input, ignored label), h-flip;
  - colour: brightness / contrast / per-channel gain / saturation / gamma, some grayscale;
  - Gaussian blur (random sigma per batch), Gaussian noise.
Loss on non-ignored pixels: BCE with pos_weight (--pos-weight) + Tversky (alpha FP 0.3, beta FN
0.7), both favouring recall; options (MPS / CPU): size weights (--size-weight-*), focal BCE
(--focal-gamma), per-logo focal Tversky (--tversky instance), separation weights (--sep-w0); see loss_fn. Validation (full 640x384 frames) every epoch: pixel precision /
recall / IoU against coverage >= 50 %, instance recall (>= 50 % / >= 90 % of an instance's 4x4
blocks at prob >= 0.5) by size; the best epoch by inst recall@90 + IoU is kept.

Usage: python train_segmenter.py --packs DIR --train NAME [NAME ...] --val NAME --out CKPT.pt
           [--device cuda|mps|cpu] [--init CKPT.pt] [--train-weights W ...] [--select inst90+iou|iou*inst50]
           [--arch s1] [--epochs 30] [--batch 16] [--lr 3e-3]
"""
import argparse
import json
import math
import queue
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from seg_model import STRIDE, Segmenter

CROP_H, CROP_W = 288, 512
PAD_H = 384
SIZE_BINS = ((0, 40), (40, 80), (80, 200), (200, 1e9))


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


class GpuUtil:
    """Samples nvidia-smi GPU utilisation every 0.5 s in the background."""

    def __init__(self):
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                self.samples.append(float(out.split()[0]))
            except Exception:
                return
            self.stop.wait(0.5)

    def take(self):
        s, self.samples = self.samples, []
        return (sum(s) / len(s), len(s)) if s else (float("nan"), 0)


def decode_all(blob, ranges, col, shape):
    """Decodes the concatenated PNGs (byte ranges ranges[:, col:col+2]) into one uint8 array."""
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO

    from PIL import Image

    out = np.empty((len(ranges),) + shape, np.uint8)

    def one(k):
        o, n = ranges[k][col], ranges[k][col + 1]
        out[k] = np.asarray(Image.open(BytesIO(blob[o : o + n].tobytes())))

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, range(len(ranges))))
    return out


def load_pack(root, name, inst=False):
    """A pack written by `brandmask seg-pack` (x.bin / y.bin / inst.bin + index.json)."""
    d = Path(root) / name
    t0 = time.time()
    meta = json.loads((d / "index.json").read_text())
    h, w = meta["h"], meta["w"]
    r = meta["ranges"]
    x = decode_all(np.fromfile(d / "x.bin", np.uint8), r, 0, (h, w, 3))
    y = decode_all(np.fromfile(d / "y.bin", np.uint8), r, 2, (h, w))
    i = decode_all(np.fromfile(d / "inst.bin", np.uint8), r, 4, (h, w)) if inst else None
    meta["ignore_frac"] = float((y == 255).mean())
    log(f"{name}: {len(x)} frames ({(x.nbytes + y.nbytes) / 2**30:.2f} GB) in {time.time() - t0:.0f} s; positive {meta['positive_frac']:.2%}, ignored {meta['ignore_frac']:.2%}")
    return x, y, i, meta


def prep_frames(y, inst, sep_w0=0.0, sep_sigma=5.0):
    """Per-frame instance tables for the size-weighted / per-logo / separation losses.

    Returns (cell, area, sep): cell uint8 [N,H,W] = id of the nearest logo for logo pixels and for
    background within a halo of radius 0.5*sqrt(area)+4 px around it (0 elsewhere): the pixels a
    per-logo Tversky term counts as that logo's FP; area int32 [N,256] = instance pixel counts;
    sep = {frame: uint8 x16 weight} for frames with >= 2 logos when sep_w0 > 0: background pixel
    weight 1 + w0 * exp(-(d1 + d2)^2 / 2 sigma^2) (U-Net separation weight, d1/d2 = distance to the
    nearest / second-nearest logo). With sep_w0 > 0, ignored gap pixels between two logos that are
    not right at a logo edge (d1 >= 1.4 and the separation weight >= 2) become background, in y, in place."""
    n = len(inst)
    cell = np.zeros(inst.shape, np.uint8)
    area = np.zeros((n, 256), np.int32)
    sep = {}
    for f in range(n):
        c, area[f], w = prep_one(y[f], inst[f], sep_w0, sep_sigma)
        if c is not None:
            cell[f] = c
        if w is not None:
            sep[f] = w
    return cell, area, sep


def prep_one(yf, ids, sep_w0=0.0, sep_sigma=5.0):
    """prep_frames for one frame: -> (cell or None if no logos, area [256], sep weight or None).
    Converts separated ignore-gap pixels of yf to background in place (sep_w0 > 0)."""
    from scipy import ndimage

    a = np.bincount(ids.ravel(), minlength=256)
    area = a.astype(np.int32)
    a[0] = 0
    if not a.any():
        return None, area, None
    d1, (iy, ix) = ndimage.distance_transform_edt(ids == 0, return_indices=True)
    near = ids[iy, ix]
    r = 0.5 * np.sqrt(a) + 4
    cell = np.where(d1 <= r[near], near, 0).astype(np.uint8)
    ks = np.nonzero(a)[0]
    if sep_w0 <= 0 or len(ks) < 2:
        return cell, area, None
    reach = math.sqrt(2 * sep_sigma**2 * math.log(max(sep_w0, 1.0001) / 0.05))
    # second-nearest logo distance, only needed within `reach` of each logo
    H, W = ids.shape
    INF = np.float32(1e6)
    e1 = np.full((H, W), INF, np.float32)
    e2 = np.full((H, W), INF, np.float32)
    m = int(math.ceil(reach)) + 1
    for k in ks:
        yy, xx = np.nonzero(ids == k)
        y0, y1, x0, x1 = max(0, yy.min() - m), min(H, yy.max() + m + 1), max(0, xx.min() - m), min(W, xx.max() + m + 1)
        dk = ndimage.distance_transform_edt(ids[y0:y1, x0:x1] != k).astype(np.float32)
        a1, a2 = e1[y0:y1, x0:x1], e2[y0:y1, x0:x1]
        e2[y0:y1, x0:x1] = np.minimum(a2, np.maximum(a1, dk))
        e1[y0:y1, x0:x1] = np.minimum(a1, dk)
    w = 1 + sep_w0 * np.exp(-((e1 + e2) ** 2) / (2 * sep_sigma**2))
    w[ids > 0] = 1
    yf[(yf == 255) & (ids == 0) & (e1 >= 1.4) & (w >= 2)] = 0
    return cell, area, np.round(w * 16).clip(16, 255).astype(np.uint8)


def donor_table(cells, ys, areas, min_area=16):
    """All (pack, frame, id) logos usable as copy-paste donors (>= min_area labelled px)."""
    out = []
    for s, (c, y, ar) in enumerate(zip(cells, ys, areas)):
        for f in range(len(c)):
            for j in np.nonzero(ar[f][1:] >= min_area)[0] + 1:
                out.append((s, f, int(j)))
    return np.array(out, np.int32)


def copy_paste(x, y, cell, xs, ys, cells, donors, a, rng):
    """Simple copy-paste (Ghiasi et al. 2021) on one frame, in place on x / y: pastes 1..--cp-max
    labelled logos cut from random training frames, rescaled log-uniformly in --cp-scale, at a
    random spot or (with prob --cp-adjacent) 0-8 px beside an existing logo, so the model sees
    touching logos with exact instance boundaries. Adds the pack's 2 px ignore ring around pasted
    logos. Returns the new instance-id map (logo pixels only)."""
    from PIL import Image
    from scipy import ndimage

    H, W = y.shape
    ids = np.where(y == 250, cell, 0).astype(np.uint8)
    pasted = np.zeros((H, W), bool)
    for _ in range(rng.integers(1, a.cp_max + 1)):
        s, f, j = donors[rng.integers(len(donors))]
        m = (cells[s][f] == j) & (ys[s][f] == 250)
        yy, xx = np.nonzero(m)
        if len(yy) < 8:
            continue
        y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
        rgb, mk = xs[s][f][y0:y1, x0:x1], m[y0:y1, x0:x1]
        sc = math.exp(rng.uniform(math.log(a.cp_scale[0]), math.log(a.cp_scale[1])))
        h, w = max(1, round((y1 - y0) * sc)), max(1, round((x1 - x0) * sc))
        if h >= H - 4 or w >= W - 4:
            continue
        if (h, w) != rgb.shape[:2]:
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
            mk = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
        if mk.sum() < 8:
            continue
        have = np.unique(ids[ids > 0])
        if len(have) and rng.random() < a.cp_adjacent:
            ty, tx = np.nonzero(ids == rng.choice(have))
            ty0, ty1, tx0, tx1 = ty.min(), ty.max() + 1, tx.min(), tx.max() + 1
            g = int(rng.integers(0, 9))
            side = rng.integers(4)
            if side == 0:
                py, px = ty0 - g - h, int(rng.integers(tx0 - w + 1, tx1))
            elif side == 1:
                py, px = ty1 + g, int(rng.integers(tx0 - w + 1, tx1))
            elif side == 2:
                py, px = int(rng.integers(ty0 - h + 1, ty1)), tx0 - g - w
            else:
                py, px = int(rng.integers(ty0 - h + 1, ty1)), tx1 + g
            py, px = min(max(py, 0), H - h), min(max(px, 0), W - w)
        else:
            py, px = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        nid = int(ids.max()) + 1
        if nid > 255:
            break
        reg = (slice(py, py + h), slice(px, px + w))
        x[reg][mk] = rgb[mk]
        y[reg][mk] = 250
        ids[reg][mk] = nid
        pasted[reg] |= mk
    if pasted.any():
        ring = ndimage.binary_dilation(pasted, iterations=2) & ~pasted & (y == 0)
        y[ring] = 255
    return ids


def batch_weights(yb, cb, ab, sb, ref, exp, wmax):
    """uint8 x16 pixel weights for one batch: logo pixels of instance k get clip((ref / area_k)^exp,
    1, wmax), background gets its separation weight (or 1)."""
    w = np.empty(yb.shape, np.uint8)
    for k in range(len(yb)):
        if ref > 0 and exp > 0:
            fac = np.clip((ref / np.maximum(ab[k], 1)) ** exp, 1.0, wmax)
        else:
            fac = np.ones(256)
        fac[0] = 1.0
        lut = np.round(fac * 16).clip(16, 255).astype(np.uint8)
        bg = sb[k] if sb[k] is not None else 16
        w[k] = np.where(yb[k] == 250, lut[cb[k]], bg)
    return w


def occlude(x, y, ids, xs, ys, a, rng):
    """Occlusion on one frame, in place on x / y / ids: 1..--occ-max occluders, each over a random
    logo, sized 0.3-1x the logo's box and offset so it covers part of it (an arm, a person, a
    product in front of a sign). Occluder: a random ellipse or convex polygon filled with a
    logo-free patch of a random training frame (70 %) or a flat colour (30 %). Covered logo pixels
    become background (annotators mask only the visible part) and a 2 px ignore ring is added
    where the occluder cuts a logo, as the packs do at logo edges. Returns ids."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    H, W = y.shape
    have = np.unique(ids[ids > 0])
    if not len(have):
        return ids
    cut = np.zeros((H, W), bool)
    for _ in range(rng.integers(1, a.occ_max + 1)):
        ty, tx = np.nonzero(ids == rng.choice(have))
        if not len(ty):
            continue
        bh, bw = ty.max() + 1 - ty.min(), tx.max() + 1 - tx.min()
        h, w = max(3, round(bh * rng.uniform(0.3, 1.0))), max(3, round(bw * rng.uniform(0.3, 1.0)))
        cy = rng.uniform(ty.min(), ty.max() + 1) + rng.uniform(-0.5, 0.5) * h
        cx = rng.uniform(tx.min(), tx.max() + 1) + rng.uniform(-0.5, 0.5) * w
        py, px = int(min(max(cy - h / 2, 0), H - h)), int(min(max(cx - w / 2, 0), W - w))
        img = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(img)
        if rng.random() < 0.5:
            d.ellipse([0, 0, w - 1, h - 1], fill=255)
        else:
            pts = rng.uniform(0, 1, (7, 2)) * [w - 1, h - 1]
            c = pts.mean(0)
            pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
            d.polygon([tuple(q) for q in pts], fill=255)
        mk = np.asarray(img) > 127
        reg = (slice(py, py + h), slice(px, px + w))
        if rng.random() < 0.7:
            for _try in range(5):
                s = rng.integers(len(xs))
                f = rng.integers(len(xs[s]))
                sy, sx = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
                if not (ys[s][f][sy : sy + h, sx : sx + w][mk] != 0).any():
                    x[reg][mk] = xs[s][f][sy : sy + h, sx : sx + w][mk]
                    break
            else:
                x[reg][mk] = rng.integers(0, 256, 3, dtype=np.uint8)
        else:
            x[reg][mk] = rng.integers(0, 256, 3, dtype=np.uint8)
        y[reg][mk] = 0
        ids[reg][mk] = 0
        cut[reg] |= mk
    if cut.any():
        ring = ndimage.binary_dilation(ids > 0, iterations=2) & cut
        y[ring] = 255
    return ids


class Batches:
    """Background thread: random batches from host arrays, copied to the GPU. With `extra`
    (MPS / CPU only) = (cells, areas, seps, ref, exp, wmax) per --train pack, each batch also carries
    uint8 x16 pixel weights and the cell-id map (see prep_frames)."""

    def __init__(self, xs, ys, batch, device, depth=6, weights=None, extra=None, cp=None):
        self.xs, self.ys, self.extra, self.cp = xs, ys, extra, cp
        self.sizes = np.array([len(x) for x in xs])
        self.weights = np.array(weights, dtype=float) if weights else self.sizes.astype(float)
        self.batch, self.device = batch, device
        self.q = queue.Queue(depth)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        p = self.weights / self.weights.sum()
        cuda = str(self.device).startswith("cuda")
        stream = torch.cuda.Stream() if cuda else None
        rng = np.random.default_rng(np.random.randint(2**31)) if self.cp else None  # no global draw unless copy-paste is on
        while not self.stop.is_set():
            sets = np.random.choice(len(self.xs), self.batch, p=p)
            xb = np.empty((self.batch,) + self.xs[0].shape[1:], np.uint8)
            yb = np.empty((self.batch,) + self.ys[0].shape[1:], np.uint8)
            cb = np.empty_like(yb) if self.extra else None
            ab, sb = [], []
            for k, s in enumerate(sets):
                j = np.random.randint(self.sizes[s])
                xb[k] = self.xs[s][j]
                yb[k] = self.ys[s][j]
                if self.extra:
                    cells, areas, seps = self.extra[0][s], self.extra[1][s], self.extra[2][s]
                    cb[k] = cells[j]
                    ab.append(areas[j])
                    sb.append(seps.get(j))
                    if self.cp:
                        a_, donors = self.cp
                        do_cp = a_.copy_paste > 0 and rng.random() < a_.copy_paste
                        do_occ = a_.occlude > 0 and rng.random() < a_.occlude
                        if do_cp or do_occ:
                            ids = np.where(yb[k] == 250, cb[k], 0).astype(np.uint8)
                            if do_cp:
                                ids = copy_paste(xb[k], yb[k], cb[k], self.xs, self.ys, self.extra[0], donors, a_, rng)
                            if do_occ:
                                ids = occlude(xb[k], yb[k], ids, self.xs, self.ys, a_, rng)
                            c, ab[k], sb[k] = prep_one(yb[k], ids, a_.sep_w0, a_.sep_sigma)
                            cb[k] = 0 if c is None else c
            if not cuda:  # MPS / CPU: the main thread copies (MPS is not thread-safe)
                ext = None
                if self.extra:
                    wb = batch_weights(yb, cb, ab, sb, *self.extra[3:])
                    ext = (torch.from_numpy(wb), torch.from_numpy(cb))
                self.q.put((torch.from_numpy(xb), torch.from_numpy(yb), ext))
                continue
            assert not self.extra, "size / separation weights and per-logo losses are only wired up for MPS / CPU"
            with torch.cuda.stream(stream):
                xg = torch.from_numpy(xb).pin_memory().to(self.device, non_blocking=True)
                yg = torch.from_numpy(yb).pin_memory().to(self.device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(stream)
            self.q.put((xg, yg, ev))

    def next(self):
        """-> x, y, (weights, cells) or None."""
        xg, yg, ev = self.q.get()
        if not isinstance(ev, torch.cuda.Event):  # MPS / CPU: ev is the (weights, cells) pair or None
            return xg.to(self.device), yg.to(self.device), None if ev is None else tuple(t.to(self.device) for t in ev)
        torch.cuda.current_stream().wait_event(ev)
        return xg, yg, None


def gaussian_blur(x, sigma):
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def perspective(x, cover, valid, wt, cid, prob, mag):
    """Random perspective warp per frame (probability prob): each corner moves independently by up
    to mag x the frame side, i.e. a camera looking at the scene from a different angle; includes
    small rotations and shears. Image and soft target bilinear; weights and logo ids nearest; pixels
    from outside the frame are grey and ignored."""
    B, _, H, W = x.shape
    dev = x.device
    src = torch.tensor([[0, 0], [W, 0], [W, H], [0, H]], dtype=torch.float64)
    on = torch.rand(B) < prob
    jit = (torch.rand(B, 4, 2, dtype=torch.float64) * 2 - 1) * mag * torch.tensor([W, H], dtype=torch.float64)
    dst = src + jit * on[:, None, None]
    # homography mapping output (dst) pixels to input (src) pixels, solved on the CPU (8x8 per frame)
    A = torch.zeros(B, 8, 8, dtype=torch.float64)
    bvec = torch.zeros(B, 8, dtype=torch.float64)
    for i in range(4):
        u, v = dst[:, i, 0], dst[:, i, 1]
        X, Y = src[i, 0].expand(B), src[i, 1].expand(B)
        A[:, 2 * i] = torch.stack([u, v, torch.ones(B), torch.zeros(B), torch.zeros(B), torch.zeros(B), -u * X, -v * X], 1)
        A[:, 2 * i + 1] = torch.stack([torch.zeros(B), torch.zeros(B), torch.zeros(B), u, v, torch.ones(B), -u * Y, -v * Y], 1)
        bvec[:, 2 * i], bvec[:, 2 * i + 1] = X, Y
    Hm = torch.cat([torch.linalg.solve(A, bvec), torch.ones(B, 1, dtype=torch.float64)], 1).view(B, 3, 3).float().to(dev)
    gy, gx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5, torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    pts = torch.stack([gx, gy, torch.ones_like(gx)], -1).view(1, -1, 3) @ Hm.transpose(1, 2)  # B, HW, 3
    sx, sy = pts[..., 0] / pts[..., 2], pts[..., 1] / pts[..., 2]
    grid = torch.stack([sx / W * 2 - 1, sy / H * 2 - 1], -1).view(B, H, W, 2)
    inb = ((grid.abs() <= 1).all(-1)).float()[:, None]
    warp = lambda t, mode: F.grid_sample(t, grid, mode=mode, padding_mode="zeros", align_corners=False)
    x = warp(x, "bilinear") * inb + 0.5 * (1 - inb)
    cover = warp(cover, "bilinear")
    valid = (warp(valid, "bilinear") > 0.99).float() * inb
    if wt is not None:
        wt = warp(wt, "nearest") * inb + (1 - inb)
        cid = warp(cid, "nearest")
    return x, cover, valid, wt, cid


def augment(xb, yb, a, ext=None):
    """uint8 NHWC frames + uint8 labels (+ optional (uint8 x16 pixel weights, uint8 cell ids)) ->
    normalised NCHW crops, soft targets, valid mask, pixel weights and cell ids (None without ext).
    Weights and ids are resampled nearest-neighbour."""
    B = xb.shape[0]
    dev = xb.device
    x = xb.permute(0, 3, 1, 2).float() / 255.0
    cover = (yb.float() / 250.0).clamp(max=1.0)[:, None]
    valid = (yb != 255).float()[:, None]
    wt = None if ext is None else ext[0].float()[:, None] / 16.0
    cid = None if ext is None else ext[1].float()[:, None]
    if getattr(a, "persp", 0) > 0:
        x, cover, valid, wt, cid = perspective(x, cover, valid, wt, cid, a.persp, a.persp_mag)
    s = math.exp(random.uniform(math.log(a.scale_min), math.log(a.scale_max)))
    if abs(s - 1) > 0.02:
        size = (max(8, round(x.shape[2] * s)), max(8, round(x.shape[3] * s)))
        x = F.interpolate(x, size=size, mode="bilinear", antialias=s < 1, align_corners=False)
        cover = F.interpolate(cover, size=size, mode="bilinear", antialias=s < 1, align_corners=False)
        valid = (F.interpolate(valid, size=size, mode="bilinear", antialias=s < 1, align_corners=False) > 0.99).float()
        if wt is not None:
            wt = F.interpolate(wt, size=size, mode="nearest")
            cid = F.interpolate(cid, size=size, mode="nearest")
    H, W = x.shape[2:]
    # pad to at least the crop size: grey input, ignored label
    ph, pw = max(0, CROP_H - H), max(0, CROP_W - W)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), value=0.5)
        cover = F.pad(cover, (0, pw, 0, ph), value=0.0)
        valid = F.pad(valid, (0, pw, 0, ph), value=0.0)
        if wt is not None:
            wt = F.pad(wt, (0, pw, 0, ph), value=1.0)
            cid = F.pad(cid, (0, pw, 0, ph), value=0.0)
        H, W = x.shape[2:]
    xs, cs, vs, ws, ids = [], [], [], [], []
    for k in range(B):
        oy, ox = random.randint(0, H - CROP_H), random.randint(0, W - CROP_W)
        xs.append(x[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
        cs.append(cover[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
        vs.append(valid[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
        if wt is not None:
            ws.append(wt[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
            ids.append(cid[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
    x, cover, valid = torch.stack(xs), torch.stack(cs), torch.stack(vs)
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    cover = torch.where(flip[:, None, None, None], cover.flip(-1), cover)
    valid = torch.where(flip[:, None, None, None], valid.flip(-1), valid)
    if wt is not None:
        wt = torch.stack(ws)
        wt = torch.where(flip[:, None, None, None], wt.flip(-1), wt)
        cid = torch.stack(ids)
        cid = torch.where(flip[:, None, None, None], cid.flip(-1), cid)
    # colour
    u = lambda lo, hi, *shape: torch.empty(*shape, device=dev).uniform_(lo, hi)
    gray = x.mean(1, keepdim=True)
    sat = u(0.6, 1.4, B, 1, 1, 1)
    x = gray + (x - gray) * sat
    x = x * u(0.9, 1.1, B, 3, 1, 1) * u(0.7, 1.3, B, 1, 1, 1) + u(-0.1, 0.1, B, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.7, 1.3, B, 1, 1, 1) + mean
    x = x.clamp(0, 1) ** torch.exp(u(-0.3, 0.3, B, 1, 1, 1))
    g = torch.rand(B, device=dev) < 0.08
    x = torch.where(g[:, None, None, None], x.mean(1, keepdim=True).expand_as(x), x)
    r = random.random()
    if r < 0.35:
        x = gaussian_blur(x, random.uniform(0.3, 1.5))
    x = x + torch.randn_like(x) * u(0.0, 0.03, B, 1, 1, 1)
    x = x.clamp(0, 1) - 0.5
    return x, cover, valid, wt, cid


def loss_fn(logits, cover, valid, pos_weight, a, wt=None, cid=None):
    """bce + W * tversky -> (loss, bce, tversky).

    bce: BCE with pos_weight on non-ignored pixels, times wt (per-pixel weight: size weight on logo
    pixels, separation weight on background; 1 without), divided by the number of valid pixels.
    --focal-gamma g > 0 multiplies each pixel's BCE by |target - p|^g (focal loss; pos_weight plays
    the alpha_t role).
    --tversky global: 1 - TI over the whole batch, TI = TP / (TP + alpha FP + beta FN), with logo
    pixels' TP / FN mass scaled by wt (FP unweighted).
    --tversky instance: mean over logos k in the batch of (1 - TI_k)^gamma, TI_k from logo k's own
    pixels (TP_k, FN_k, unweighted) and FP_k = predicted mass on the background of k's cell (the
    halo around k, see prep_frames); every logo counts once, whatever its size.
    --tversky none or W = 0: BCE only."""
    n = valid.sum().clamp(min=1)
    w = valid if wt is None else valid * wt
    bce_px = F.binary_cross_entropy_with_logits(logits, cover, pos_weight=pos_weight, reduction="none")
    if a.focal_gamma > 0:
        bce_px = bce_px * (cover - torch.sigmoid(logits)).abs().pow(a.focal_gamma)
    bce = (bce_px * w).sum() / n
    p = torch.sigmoid(logits) * valid
    t = cover * valid
    if a.tversky == "none" or a.tversky_weight == 0:
        tv = torch.zeros((), device=logits.device)
    elif a.tversky == "global":
        tw_t = t if wt is None else t * wt
        tp = (p * tw_t).sum()
        fp = (p * (1 - t)).sum()
        fn = ((1 - p) * tw_t).sum()
        tv = 1 - (tp + 1) / (tp + a.alpha * fp + a.beta * fn + 1)
    else:  # per instance
        # per (sample, logo id) sums as a one-hot einsum: index_add on MPS is ~14x slower
        K = int(cid.max().item())
        if K == 0:
            return bce, bce.detach(), torch.zeros((), device=logits.device)
        oh = (cid == torch.arange(1, K + 1, device=logits.device).view(1, K, 1, 1)).float() * valid  # B,K,H,W
        v = torch.cat([p * t, (1 - p) * t, p * (1 - t)], 1)  # B,3,H,W
        s = torch.einsum("bkhw,bchw->bkc", oh, v).reshape(-1, 3)
        tp, fn, fp = s[:, 0], s[:, 1], s[:, 2]
        present = (tp + fn) >= 1
        ti = (tp + 1) / (tp + a.alpha * fp + a.beta * fn + 1)
        tv = (1 - ti[present]).clamp(min=1e-6).pow(a.inst_gamma).mean() if present.any() else torch.zeros((), device=logits.device)
    return bce + a.tversky_weight * tv, bce.detach(), tv.detach()


def router_loss(logits, gt, inst):
    """Routing term of the router segmenter (reports/moe_plan.md P2b): cross-entropy of the expert channels
    (logits [B,N+1,H,W], channel 0 = not branding), renormalised among the experts (log_softmax over
    channels 1..N), on the pixels of logos whose brand is in a group. gt long [B,H,W] = group 0..N-1 of the
    logo under the pixel, -1 elsewhere (background, ignore, unknown-brand logos: those get the branding term
    only); inst long [B,H,W] = logo id (0..255). Averaged per logo (every logo counts once, as L6), then over
    the logos of the batch. -> (loss, number of logos)."""
    on = gt >= 0
    if not on.any():
        return logits.sum() * 0.0, 0
    lp = F.log_softmax(logits[:, 1:].float(), 1)  # B,N,H,W
    ce = -lp.gather(1, gt.clamp(min=0)[:, None])[:, 0]  # B,H,W
    B = logits.shape[0]
    key = (torch.arange(B, device=logits.device).view(B, 1, 1) * 256 + inst)[on]
    s = torch.zeros(B * 256, device=logits.device).index_add_(0, key, ce[on])
    n = torch.zeros(B * 256, device=logits.device).index_add_(0, key, torch.ones_like(ce[on]))
    have = n > 0
    return (s[have] / n[have]).mean(), int(have.sum())


def to_input(xb):
    """uint8 NHWC 640x360 -> normalised NCHW zero-padded to 384 rows."""
    x = xb.permute(0, 3, 1, 2).float() / 255.0 - 0.5
    return F.pad(x, (0, 0, 0, PAD_H - x.shape[2]))


@torch.no_grad()
def validate(model, x, y, inst, meta, device, thr=0.5):
    model.eval()
    tp = fp = fn = 0
    cov = {}
    for i in range(0, len(x), 16):
        xb = torch.from_numpy(x[i : i + 16]).to(device)
        with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            p = torch.sigmoid(model(to_input(xb)).float())[:, 0, : x.shape[1]]
        yb = torch.from_numpy(y[i : i + 16]).to(device)
        on = p >= thr
        valid = yb != 255
        pos = (yb >= 125) & valid
        tp += int((on & pos).sum())
        fp += int((on & ~pos & valid).sum())
        fn += int((~on & pos).sum())
        # per-instance coverage on the CPU: many tiny indexed kernels (an MPS hang on Apple M2)
        ib = torch.from_numpy(inst[i : i + 16]).long()
        onc = on.cpu()
        for k in range(len(xb)):
            ids = ib[k]
            tot = torch.bincount(ids.flatten(), minlength=256)
            hit = torch.bincount(ids[onc[k]].flatten(), minlength=256)
            for j in torch.nonzero(tot[1:]).flatten().tolist():
                cov[(i + k, j + 1)] = hit[j + 1].item() / tot[j + 1].item()
    model.train()
    rows = {"p": tp / max(tp + fp, 1), "r": tp / max(tp + fn, 1), "iou": tp / max(tp + fp + fn, 1)}
    bins = {f"{lo}-{hi}" if hi < 1e9 else f">={lo}": [0, 0, 0] for lo, hi in SIZE_BINS}
    h50 = h90 = tot = 0
    for f, j, size, surf, vis in meta["instances"]:
        c = cov.get((f, j))
        if c is None:
            continue
        tot += 1
        h50 += c >= 0.5
        h90 += c >= 0.9
        for (lo, hi), key in zip(SIZE_BINS, bins):
            if lo <= size < hi:
                bins[key][0] += c >= 0.5
                bins[key][1] += c >= 0.9
                bins[key][2] += 1
    rows["inst50"] = h50 / max(tot, 1)
    rows["inst90"] = h90 / max(tot, 1)
    rows["instances"] = tot
    rows["by_size"] = {k: (v[0] / max(v[2], 1), v[1] / max(v[2], 1), v[2]) for k, v in bins.items()}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="s1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--scale-min", type=float, default=0.55)
    ap.add_argument("--scale-max", type=float, default=1.3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--select", default="inst90+iou", choices=["inst90+iou", "iou*inst50"],
                    help="best-epoch score; iou*inst50 does not reward marking everything (small real-ad val sets)")
    ap.add_argument("--init", help="checkpoint to start from (fine-tuning, e.g. on real-ad packs)")
    ap.add_argument("--train-weights", nargs="+", type=float, help="sampling weight per --train pack (default: by size)")
    ap.add_argument("--tversky-weight", type=float, default=1.0, help="loss = bce + W * tversky")
    ap.add_argument("--alpha", type=float, default=0.3, help="Tversky false-positive weight")
    ap.add_argument("--beta", type=float, default=0.7, help="Tversky false-negative weight")
    ap.add_argument("--size-weight-ref", type=float, default=0.0,
                    help="> 0: weight branding pixels by clip((REF / instance area px)^EXP, 1, --size-weight-max)")
    ap.add_argument("--size-weight-exp", type=float, default=0.5, help="EXP above (0.5 = sqrt; a logo's total weight ~ area^(1-EXP))")
    ap.add_argument("--size-weight-max", type=float, default=8.0)
    ap.add_argument("--tversky", default="global", choices=["global", "instance", "none"])
    ap.add_argument("--inst-gamma", type=float, default=0.75, help="--tversky instance: focal exponent on (1 - TI_k)")
    ap.add_argument("--focal-gamma", type=float, default=0.0, help="> 0: focal BCE, pixel BCE x |target - p|^g")
    ap.add_argument("--sep-w0", type=float, default=0.0,
                    help="> 0: U-Net separation weight 1 + w0 exp(-(d1+d2)^2 / 2 sigma^2) on background between logos")
    ap.add_argument("--sep-sigma", type=float, default=5.0, help="px at 640x360")
    ap.add_argument("--copy-paste", type=float, default=0.0, help="> 0: probability per training frame of copy-paste (see copy_paste)")
    ap.add_argument("--cp-max", type=int, default=3, help="max logos pasted per frame")
    ap.add_argument("--cp-adjacent", type=float, default=0.5, help="probability a pasted logo goes 0-8 px beside an existing one")
    ap.add_argument("--cp-scale", type=float, nargs=2, default=[0.5, 1.5], help="log-uniform rescale range of pasted logos")
    ap.add_argument("--occlude", type=float, default=0.0, help="> 0: probability per training frame of occluding logos (see occlude)")
    ap.add_argument("--occ-max", type=int, default=2, help="max occluders per frame")
    ap.add_argument("--persp", type=float, default=0.0, help="> 0: probability per frame of a random perspective warp (see perspective)")
    ap.add_argument("--persp-mag", type=float, default=0.12, help="max corner shift as a fraction of the frame side")
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = a.device
    cuda = device.startswith("cuda")
    log(f"device {torch.cuda.get_device_name(0) if cuda else device}; args {vars(a)}")
    need_inst = a.size_weight_ref > 0 or a.tversky == "instance" or a.sep_w0 > 0 or a.copy_paste > 0 or a.occlude > 0
    xs, ys, cells, areas, seps = [], [], [], [], []
    for n in a.train:
        x, y, i, _ = load_pack(a.packs, n, inst=need_inst)
        xs.append(x)
        ys.append(y)
        if i is not None:
            t1 = time.time()
            c, ar, sp = prep_frames(y, i, a.sep_w0, a.sep_sigma)
            del i
            cells.append(c)
            areas.append(ar)
            seps.append(sp)
            log(f"{n}: cell maps{f', separation weights on {len(sp)} frames' if a.sep_w0 > 0 else ''} in {time.time() - t1:.0f} s; "
                f"ignored now {(y == 255).mean():.2%}")
    extra = (cells, areas, seps, a.size_weight_ref, a.size_weight_exp, a.size_weight_max) if need_inst else None
    xv, yv, iv, mv = load_pack(a.packs, a.val, inst=True)
    model = Segmenter(a.arch)
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        model.load_state_dict(ck["model"])
        log(f"initialised from {a.init} (epoch {ck.get('epoch')})")
    model = model.to(device).to(memory_format=torch.channels_last)
    log(f"model {a.arch}: {sum(p.numel() for p in model.parameters())} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=cuda)
    pos_weight = torch.tensor(a.pos_weight, device=device)
    cp = None
    if a.copy_paste > 0 or a.occlude > 0:
        donors = donor_table(cells, ys, areas) if a.copy_paste > 0 else None
        cp = (a, donors)
        if a.copy_paste > 0:
            log(f"copy-paste: p {a.copy_paste}, up to {a.cp_max} logos, adjacent {a.cp_adjacent}, scale {a.cp_scale}; {len(donors)} donor logos")
        if a.occlude > 0:
            log(f"occlusion: p {a.occlude}, up to {a.occ_max} occluders")
    if a.persp > 0:
        log(f"perspective: p {a.persp}, corner shift up to {a.persp_mag:.0%}")
    batches = Batches(xs, ys, a.batch, device, weights=a.train_weights, extra=extra, cp=cp)
    util = GpuUtil()
    util.thread.start()
    best = None
    history = []
    t0 = time.time()
    for ep in range(a.epochs):
        te = time.time()
        sums = np.zeros(3)
        for _ in range(a.steps_per_epoch):
            xb, yb, ext = batches.next()
            x, cover, valid, wt, cid = augment(xb, yb, a, ext)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=cuda):
                logits = model(x)
            loss, bce, tv = loss_fn(logits.float(), cover, valid, pos_weight, a, wt, cid)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += [loss.item(), bce.item(), tv.item()]
        sums /= a.steps_per_epoch
        u, nu = util.take()
        v = validate(model, xv, yv, iv, mv, device)
        score = v["inst90"] + v["iou"] if a.select == "inst90+iou" else v["iou"] * v["inst50"]
        history.append({"epoch": ep + 1, "loss": sums.tolist(), "val": v, "gpu_util": u})
        bs = " ".join(f"{k} {r50:.0%}/{r90:.0%}" for k, (r50, r90, n) in v["by_size"].items())
        log(f"epoch {ep + 1}/{a.epochs} lr {sched.get_last_lr()[0]:.2e} loss {sums[0]:.4f} (bce {sums[1]:.4f} tversky {sums[2]:.4f}) "
            f"val P {v['p']:.1%} R {v['r']:.1%} IoU {v['iou']:.1%} inst@50 {v['inst50']:.1%} inst@90 {v['inst90']:.1%} "
            f"[{bs}] ; {time.time() - te:.0f} s, GPU util {u:.0f}% ({nu} samples)")
        if best is None or score >= best:
            best = score
            torch.save({"arch": a.arch, "model": model.state_dict(), "epoch": ep + 1, "val": v, "args": vars(a)}, a.out)
    batches.stop.set()
    util.stop.set()
    Path(a.out).with_suffix(".history.json").write_text(json.dumps(history, indent=1))
    log(f"training {time.time() - t0:.0f} s; best score {best:.3f}; checkpoint {a.out}")


if __name__ == "__main__":
    main()
