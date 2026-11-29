"""Joint training of the stage-1 segmenter and the stage-2 classifier on the hand-masked real ads.

The two models are trained separately everywhere else; here one loss reaches both:
  * option 1 (probability channel): every crop the classifier sees carries the segmenter's
    probability map as a 4th input channel, cropped and rotated with the RGB. The classifier loss
    therefore has a gradient into the segmenter (through that channel); the segmenter learns to mark
    what the classifier needs (whole logos, one logo per region), the classifier learns to use it.
  * option 6 (closed loop, online): the classifier trains on the segmenter's own regions every step
    (threshold, 8-connected components, top-K by peak probability, as run2), labelled by overlap
    with the hand masks, plus a crop of every hand-masked logo.
  * deskew (FUTURE_WORK §3, option b'): each crop is rotated level by the skew of its gradients, the
    magnitude-weighted circular mean of exp(i 4 phi) under a Gaussian window (SIFT-style orientation,
    modulo 90 degrees): theta = arg(sum w |g| e^{i4phi}) / 4, applied only when the peak strength
    |sum| / sum w |g| is at least --deskew-min. The angle is not differentiated; the crop sampling is
    (grid_sample), so the gradient still reaches the probability channel.

Loss = segmenter loss (BCE + per-logo focal Tversky, as seg_l6_aug: train_segmenter.loss_fn)
     + --cls-weight * classifier loss (hierarchical CE: brand positives at brand level only, other
       branding = unknown branding, background regions = not branding)
     + --kd * T^2 KL(frozen 3-channel classifier || classifier) on the variant logits (keeps the variant
       and design structure the real crops cannot teach).

--hr: the classifier's crops (and the deskew angle) come from 1280x720 copies of the frames
(data/real_ads/frames_hr, ml/real_ads_hr_frames.py: same frame, same letterbox, every coordinate x2), as
run2 crops from the full-resolution frame; the segmenter still sees the 640x360 frame. They are kept as JPEG
bytes in memory and decoded per batch; frames without a 1280x720 copy are left out.

--no-prob: the probability channel is zero (the classifier still has 4 inputs) and the segmenter only
gets its own loss: the closed loop without the gradient coupling (ablation of option 1).
--eval-only: evaluates --seg / --cls (3- or 4-channel) end to end on the held-out ads and exits.

Data: data/real_ads/{ann,frames}. Splits as ml/real_ads_cls_export.py: val = val_videos.txt, test = crc32 %
10 == 0, train = the rest; training uses train, the end-to-end evaluation val + test (the ads the
segmenter seg_l6_aug never saw; its real_val_abl).

End-to-end metrics (eval, per hand-masked logo of >= 16 px, top-K regions per frame at --thr):
  found: a kept region covers >= 50 % of it; masked: the region covering most of it is classified as
  branding (a brand or unknown branding) = it would be masked; brand_ok: for logos of a classifier brand,
  that region's brand is right; false_masks/frame: kept regions on no logo (and not mostly in an ignore
  area) classified as branding.

Output dir: ckpt.pt (latest, atomic, with a .bak of the previous), best.pt (best e2e masked + brand_ok
on val), history.json, previews/epNNN.png (4 val frames: input + hand masks | probability | regions with
their verdict), log on stdout. Resumes automatically.

Usage: python ml/train_joint.py --seg SEG.pt --cls CLS.pt --library L --spend TSV --out DIR
           [--epochs 20] [--steps 400] [--batch 8] [--no-prob] [--no-deskew] [--eval-only]
"""
import argparse
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from dash import emit  # noqa: E402
from cls_common import Classifier, Hierarchy, Labels, hier_loss, load_checkpoint, normalise  # noqa: E402
from real_ads import H, W, labels as frame_labels  # noqa: E402
from real_ads_cls_export import ALIASES  # noqa: E402
from seg_model import Segmenter  # noqa: E402
from train_segmenter import loss_fn, prep_one, to_input  # noqa: E402

N_IN = 48
SUPER = 2  # crops are sampled at SUPER x 48 and area-averaged down (antialiasing)
KIND_POS, KIND_UNK, KIND_NB = 0, 1, 2


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data

def split_of(video, val):
    return 1 if video in val else (2 if zlib.crc32(video.encode()) % 10 == 0 else 0)


def load_frames(root, labels, want_splits, hr=False):
    """Frames of the wanted splits: x uint8 [N,H,W,3], y uint8 [N,H,W] (0 / 250 / 255), inst uint8 [N,H,W],
    cell uint8 [N,H,W] (per-logo Tversky cells), and per frame a dict instance id -> brand index (-1 =
    branding the classifier does not know). With hr, a 7th element: the 1280x720 JPEG bytes of each frame
    (frames without one are left out)."""
    from concurrent.futures import ThreadPoolExecutor

    val = set((root / "val_videos.txt").read_text().split())
    bi = {b: i for i, b in enumerate(labels.brands)}
    jobs = []
    for f in sorted((root / "ann").glob("*.json")):
        video = f.stem
        if split_of(video, val) not in want_splits:
            continue
        for fname, entry in sorted(json.load(open(f)).items()):
            jobs.append((video, fname, entry))

    def one(job):
        video, fname, entry = job
        p = root / "frames" / video / f"{fname}.png"
        if not p.exists():
            return None
        hb = None
        if hr:
            ph = root / "frames_hr" / video / f"{fname}.jpg"
            if not ph.exists():
                return None
            hb = ph.read_bytes()
        x = np.asarray(Image.open(p).convert("RGB"))
        if x.shape != (H, W, 3):
            return None
        y, inst, _ = frame_labels(entry)
        slugs = entry.get("brand_names", [None] * len(entry.get("brand", [])))
        br = {j: (bi.get(ALIASES.get(s, s), -1) if s else -1) for j, s in enumerate(slugs, start=1)}
        cell, _, _ = prep_one(y.copy(), inst)
        return x, y, inst, (cell if cell is not None else np.zeros_like(inst)), br, f"{video}/{fname}", hb

    with ThreadPoolExecutor(8) as ex:
        got = [r for r in ex.map(one, jobs) if r is not None]
    xs, ys, ins, cells, brands, names, hbs = (list(c) for c in zip(*got))
    out = (np.stack(xs), np.stack(ys), np.stack(ins), np.stack(cells), brands, names)
    return out + (hbs,) if hr else out


def decode_hr(hbs, idx, dev):
    """1280x720 frames idx of the JPEG bytes list -> float [B,3,720,1280] in 0..1 on dev."""
    from concurrent.futures import ThreadPoolExecutor
    import io

    with ThreadPoolExecutor(8) as ex:
        arr = list(ex.map(lambda i: np.asarray(Image.open(io.BytesIO(hbs[i])).convert("RGB")), idx))
    return torch.from_numpy(np.stack(arr)).to(dev).permute(0, 3, 1, 2).float() / 255


# ---------------------------------------------------------------- regions and crops

def regions(p, thr, topk, min_px=4):
    """run2's stage-1 regions on one probability map (numpy HxW): 8-connected components at >= thr
    of >= min_px pixels, the topk by peak probability. -> list of (label image, label id, box x0 y0 x1 y1)."""
    lab, n = ndimage.label(p >= thr, structure=np.ones((3, 3)))
    if n == 0:
        return lab, []
    idx = np.arange(1, n + 1)
    size = ndimage.sum(np.ones_like(p), lab, idx)
    peak = ndimage.maximum(p, lab, idx)
    objs = ndimage.find_objects(lab)
    keep = [k for k in np.argsort(-peak) if size[k] >= min_px][:topk]
    out = []
    for k in keep:
        sl = objs[k]
        out.append((k + 1, (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)))
    return lab, out


def region_label(lab, rid, inst, y, brands, area):
    """(kind, brand) of a region by overlap with the hand masks, or None (ambiguous: skip in training).
    Background (< 10 % on logos): not branding, unless mostly in an ignore area. Otherwise the logo
    with the most overlap, when it holds >= 70 % of the region's logo pixels and >= 30 % of that logo
    lies in the region; else None (several logos merged, or a sliver of one)."""
    m = lab == rid
    n = m.sum()
    ov = np.bincount(inst[m], minlength=256)
    ov[0] = 0
    on_logo = ov.sum()
    if on_logo < 0.1 * n:
        if ((y[m] == 255) & (inst[m] == 0)).sum() > 0.3 * n:
            return None
        return KIND_NB, -1
    k = int(ov.argmax())
    if ov[k] >= 0.7 * on_logo and ov[k] >= 0.3 * max(area[k], 1):
        b = brands.get(k, -1)
        return (KIND_POS, b) if b >= 0 else (KIND_UNK, -1)
    return None


def skew(gray, boxes, min_strength, n=64, sigma=0.35):
    """Deskew angle (radians, |theta| <= pi/4) per square box (cx, cy, side) on gray [H,W] (torch, 0..1):
    magnitude-weighted circular mean of exp(i 4 phi) of the Sobel gradients under a Gaussian window
    (sigma = 0.35 side), sampled on a 64x64 grid over the box. Angles with a peak strength below
    min_strength are 0."""
    if len(boxes) == 0:
        return torch.zeros(0, device=gray.device)
    g = gray[None, None]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device)[None, None] / 8
    gx = F.conv2d(g, kx, padding=1)
    gy = F.conv2d(g, kx.transpose(2, 3), padding=1)
    gg = torch.cat([gx, gy], 1)
    b = torch.as_tensor(boxes, dtype=torch.float32, device=gray.device)
    t = (torch.arange(n, device=gray.device) + 0.5) / n - 0.5  # -0.5..0.5
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    px = b[:, 0, None, None] + xx * b[:, 2, None, None]
    py = b[:, 1, None, None] + yy * b[:, 2, None, None]
    grid = torch.stack([2 * px / W - 1, 2 * py / H - 1], -1)
    s = F.grid_sample(gg.expand(len(b), -1, -1, -1), grid, align_corners=False, padding_mode="zeros")
    mag = torch.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2)
    phi = torch.atan2(s[:, 1], s[:, 0])
    win = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))[None]
    wm = win * mag
    zc = (wm * torch.cos(4 * phi)).sum((1, 2))
    zs = (wm * torch.sin(4 * phi)).sum((1, 2))
    strength = torch.sqrt(zc ** 2 + zs ** 2) / wm.sum((1, 2)).clamp_min(1e-8)
    theta = torch.atan2(zs, zc) / 4
    return torch.where(strength >= min_strength, theta, torch.zeros_like(theta))


def sample_crops(img, prob, bidx, boxes, theta, jitter=None, sup=SUPER):
    """Crops of [B,3,H,W] images (0..1) and [B,1,H,W] probabilities: for each crop (frame index bidx,
    square box cx, cy, side, angle theta) the square rotated by theta, sampled at SUPER x N_IN and
    area-averaged to N_IN. RGB edges replicate (as crop_square), the probability is 0 outside.
    jitter: optional (dtheta, dscale, dx, dy) per crop. -> rgb [n,3,48,48], p [n,1,48,48]."""
    n = len(bidx)
    b = torch.as_tensor(boxes, dtype=torch.float32, device=img.device)
    cx, cy, side = b[:, 0], b[:, 1], b[:, 2]
    th = theta.clone()
    if jitter is not None:
        dth, dsc, dx, dy = jitter
        th = th + dth
        side = side * dsc
        cx, cy = cx + dx * side, cy + dy * side
    c, s = torch.cos(th), torch.sin(th)
    r = sup * N_IN
    t = (torch.arange(r, device=img.device) + 0.5) / r - 0.5
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    u, v = xx[None] * side[:, None, None], yy[None] * side[:, None, None]
    px = cx[:, None, None] + c[:, None, None] * u - s[:, None, None] * v
    py = cy[:, None, None] + s[:, None, None] * u + c[:, None, None] * v
    grid = torch.stack([2 * px / W - 1, 2 * py / H - 1], -1)
    bi = torch.as_tensor(bidx, device=img.device)
    rgb = F.grid_sample(img[bi], grid, align_corners=False, padding_mode="border")
    p = F.grid_sample(prob[bi], grid, align_corners=False, padding_mode="zeros")
    return F.avg_pool2d(rgb, sup), F.avg_pool2d(p, sup)


def square(box):
    """(cx, cy, side) of a pixel box x0 y0 x1 y1: side 1.2 x the longest side (ml/cls_data crop_square), >= 8."""
    x0, y0, x1, y1 = box
    return ((x0 + x1) / 2, (y0 + y1) / 2, max(8.0, 1.2 * max(x1 - x0, y1 - y0)))


def rotate_frames(img, maps, ang):
    """Rotates frames about their centre by ang (radians, per frame, image coordinates): img float
    [B,C,H,W] bilinear (0 outside), maps: list of uint8 [B,H,W] label / id maps, nearest (0 outside)."""
    B = img.shape[0]
    dev = img.device
    h, w = img.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    cx, cy = w / 2, h / 2
    c, s = torch.cos(-ang)[:, None, None], torch.sin(-ang)[:, None, None]
    u, v = xs[None] - cx, ys[None] - cy
    px, py = cx + c * u - s * v, cy + s * u + c * v
    grid = torch.stack([2 * px / w - 1, 2 * py / h - 1], -1)
    out = F.grid_sample(img, grid, mode="bilinear", align_corners=False, padding_mode="zeros")
    rot = [F.grid_sample(m[:, None].float(), grid, mode="nearest", align_corners=False, padding_mode="zeros")[:, 0].round().to(torch.uint8) for m in maps]
    return out, rot


def rotate_held(data, deg, seed, dev):
    """The held-out frames and their masks rotated by U(-deg, deg) each (fixed seed: every run sees the
    same angles)."""
    x, y, inst, cell, brands, names = data[:6]
    g = np.random.default_rng(seed)
    angs = g.uniform(-deg, deg, len(x)) * math.pi / 180
    xs, ys, ins = [], [], []
    for i in range(0, len(x), 32):
        img = torch.from_numpy(x[i:i + 32]).to(dev).permute(0, 3, 1, 2).float()
        r, (ry, ri) = rotate_frames(img, [torch.from_numpy(y[i:i + 32]).to(dev), torch.from_numpy(inst[i:i + 32]).to(dev)],
                                    torch.from_numpy(angs[i:i + 32]).float().to(dev))
        xs.append(r.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
        ys.append(ry.cpu().numpy())
        ins.append(ri.cpu().numpy())
    out = (np.concatenate(xs), np.concatenate(ys), np.concatenate(ins), cell, brands, names)
    # the 1280x720 copies are rotated by the same angles when decoded (evaluate)
    return out + (data[6], angs) if len(data) > 6 else out


def cls_input(rgb, p, use_prob):
    return torch.cat([normalise(rgb), (p * 2 - 1) if use_prob else torch.zeros_like(p)], 1)


# ---------------------------------------------------------------- models

def widen(cls3):
    """A 4-input copy of a 3-input student: the stem gets a 4th input channel with zero weights, so it
    starts out computing exactly what the 3-channel model does."""
    m = Classifier(cls3.arch, cls3.nv).to(next(cls3.parameters()).device)
    m.load_state_dict(cls3.state_dict())
    old = m.net.stem[0]  # ConvBN is Sequential(conv, bn)
    new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None).to(old.weight.device)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    m.net.stem[0] = new
    return m


def load_cls(path, dev):
    """A student checkpoint: 3-channel (train_student.py) is widened to 4; a joint checkpoint is 4."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    if "cls" in ck:  # joint checkpoint
        m = widen(Classifier(ck["cls_arch"], ck["nv"]).to(dev))
        m.load_state_dict(ck["cls"])
        return m
    m3, _ = load_checkpoint(path, dev)
    return widen(m3)


def load_seg(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Segmenter(ck.get("arch", "s1")).to(dev)
    m.load_state_dict(ck["seg"] if "seg" in ck else ck["model"])
    return m


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(seg, cls, hier, data, a, dev, nb, preview=None):
    """End-to-end metrics on held-out frames (see module docs); optionally draws `preview` (4 frames)."""
    seg.eval()
    cls.eval()
    x, y, inst, _, brands, names = data[:6]
    hbs = data[6] if len(data) > 6 else None
    hr_angs = data[7] if len(data) > 7 else None
    st = {"logos": 0, "found": 0, "masked": 0, "brand_n": 0, "brand_ok": 0, "small": 0, "small_masked": 0,
          "frames": 0, "false_masks": 0, "regions": 0}
    pics = []
    for i in range(0, len(x), 16):
        xb = torch.from_numpy(x[i:i + 16]).to(dev)
        img = xb.permute(0, 3, 1, 2).float() / 255
        prob = torch.sigmoid(seg(to_input(xb)))[:, :, :H]
        pn = prob[:, 0].cpu().numpy()
        crops, meta = [], []
        for k in range(len(xb)):
            f = i + k
            lab, regs = regions(pn[k], a.thr, a.topk)
            st["frames"] += 1
            st["regions"] += len(regs)
            for rid, box in regs:
                crops.append((k, square(box)))
                meta.append((f, rid, lab))
        if crops:
            src = img
            if hbs is not None:
                src = decode_hr(hbs, range(i, i + len(xb)), dev)
                if hr_angs is not None:
                    src, _ = rotate_frames(src, [], torch.from_numpy(hr_angs[i:i + len(xb)]).float().to(dev))
            gray = src.mean(1)
            boxes = [c[1] for c in crops]
            bidx = [c[0] for c in crops]
            theta = torch.zeros(len(crops), device=dev)
            if a.deskew:
                for k in set(bidx):
                    sel = [j for j, bk in enumerate(bidx) if bk == k]
                    theta[sel] = skew(gray[k], [boxes[j] for j in sel], a.deskew_min)
            rgb, pc = sample_crops(src, prob, bidx, boxes, theta, sup=4 if hbs is not None else SUPER)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = cls.embed(cls_input(rgb, pc, a.prob))
            _, _, lb = hier.levels(cls.proto_logits(e))
            if getattr(a, "nb_bias", 0.0):
                lb = lb.clone()
                lb[:, nb + 1] -= a.nb_bias  # > 0: mask more readily (not branding needs a larger margin)
            pred = lb.argmax(1).cpu().numpy()
        else:
            pred = np.zeros(0, int)
        # per frame: logo verdicts
        for k in range(len(xb)):
            f = i + k
            area = np.bincount(inst[f].ravel(), minlength=256)
            mine = [(j, m) for j, m in enumerate(meta) if m[0] == f]
            best_cov = {}
            for j, (_, rid, lab) in mine:
                m = lab == rid
                ov = np.bincount(inst[f][m], minlength=256)
                for lid in np.nonzero(ov[1:])[0] + 1:
                    if ov[lid] > best_cov.get(lid, (0, -1))[0]:
                        best_cov[lid] = (ov[lid], j)
                if ov[1:].sum() < 0.1 * m.sum() and not (((y[f][m] == 255) & (inst[f][m] == 0)).sum() > 0.3 * m.sum()):
                    st["false_masks"] += int(pred[j] <= nb)
            for lid in np.nonzero(area[1:])[0] + 1:
                if area[lid] < 16:
                    continue
                st["logos"] += 1
                small = math.sqrt(area[lid]) * 4 < 80  # < 80 px at 2560 wide
                st["small"] += small
                cov, j = best_cov.get(lid, (0, -1))
                if cov >= 0.5 * area[lid]:
                    st["found"] += 1
                if j >= 0 and cov >= 0.5 * area[lid] and pred[j] <= nb:
                    st["masked"] += 1
                    st["small_masked"] += small
                b = brands[f].get(lid, -1)
                if b >= 0:
                    st["brand_n"] += 1
                    st["brand_ok"] += int(j >= 0 and cov >= 0.5 * area[lid] and pred[j] == b)
            if preview is not None and f in preview:
                pics.append(draw_preview(x[f], y[f], pn[k], [(meta[j][2] == meta[j][1], pred[j]) for j, _ in mine], hier, nb, names[f]))
    seg.train()
    cls.train()
    L = max(st["logos"], 1)
    res = {"found": st["found"] / L, "masked": st["masked"] / L, "brand_ok": st["brand_ok"] / max(st["brand_n"], 1),
           "small_masked": st["small_masked"] / max(st["small"], 1), "false_masks_per_frame": st["false_masks"] / max(st["frames"], 1),
           "regions_per_frame": st["regions"] / max(st["frames"], 1), "logos": st["logos"], "brand_logos": st["brand_n"]}
    return res, pics


def draw_preview(x, y, p, regs, hier, nb, name):
    """input + hand masks | probability | regions coloured by verdict (green brand, yellow unknown
    branding, red not branding)."""
    ov = np.array(Image.fromarray(x).convert("RGB"))
    logo = y == 250
    ov[logo & ~ndimage.binary_erosion(logo, iterations=2)] = (255, 0, 255)  # hand-mask outlines, magenta
    a = Image.fromarray(ov)
    pm = Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    r = np.array(Image.fromarray(x).convert("RGB")) // 2
    for m, pr in regs:
        col = (0, 255, 0) if pr < nb else (255, 220, 0) if pr == nb else (255, 0, 0)
        r[m] = col
    out = Image.new("RGB", (3 * W, H + 14), "black")
    for k, im in enumerate([a, pm, Image.fromarray(r)]):
        out.paste(im, (k * W, 14))
    ImageDraw.Draw(out).text((3, 1), f"{name}   input + hand masks (magenta) | probability | regions (green brand, yellow unknown branding, red not branding)", fill="white")
    return out


# ---------------------------------------------------------------- training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--seg", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr-seg", type=float, default=3e-4)
    ap.add_argument("--lr-cls", type=float, default=5e-4)
    ap.add_argument("--cls-weight", type=float, default=1.0)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--thr", type=float, default=0.3, help="stage-1 threshold for regions")
    ap.add_argument("--topk", type=int, default=8, help="regions kept per frame (classifier calls)")
    ap.add_argument("--deskew-min", type=float, default=0.15)
    ap.add_argument("--no-deskew", dest="deskew", action="store_false")
    ap.add_argument("--no-prob", dest="prob", action="store_false")
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--nb-bias", type=float, default=0.0, help="subtracted from the not-branding logit at evaluation (> 0 masks more)")
    ap.add_argument("--nb-bias-sweep", default="", help="eval-only: comma-separated --nb-bias values -> sweep.json")
    ap.add_argument("--hr", action="store_true", help="classifier crops from the 1280x720 frames (data/real_ads/frames_hr)")
    ap.add_argument("--eval-rotate", type=float, default=0.0, help="evaluate on the held-out frames rotated by U(-DEG, DEG)")
    ap.add_argument("--train-rotate", type=float, default=0.0, help="rotate training frames (and masks) by U(-DEG, DEG)")
    ap.add_argument("--train-rotate-p", type=float, default=0.5, help="share of training frames rotated")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    # segmenter loss settings of seg_l6_aug (L6: per-logo focal Tversky)
    a.tversky, a.tversky_weight, a.alpha, a.beta, a.inst_gamma, a.focal_gamma = "instance", 1.0, 0.3, 0.7, 0.75, 0.0
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    out = Path(a.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)
    nb = labels.nb
    root = Path(a.root)

    t0 = time.time()
    held = load_frames(root, labels, {1, 2}, hr=a.hr)
    log(f"held-out frames: {len(held[0])} ({time.time() - t0:.0f} s)")
    if a.eval_rotate > 0:
        held = rotate_held(held, a.eval_rotate, 12345, dev)
        log(f"held-out frames rotated by U(-{a.eval_rotate}, {a.eval_rotate}) deg")
    preview = set(np.linspace(0, len(held[0]) - 1, 4).astype(int).tolist())

    seg = load_seg(a.seg, dev)
    cls = load_cls(a.cls, dev)
    if a.eval_only and a.nb_bias_sweep:
        rows = []
        for b in [float(v) for v in a.nb_bias_sweep.split(",")]:
            a.nb_bias = b
            res, _ = evaluate(seg, cls, hier, held, a, dev, nb)
            emit(nb_bias=b, **{k: v for k, v in res.items() if isinstance(v, (int, float))})
            rows.append({"nb_bias": b, **res})
        (out / "sweep.json").write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1))
        log(f"sweep done: {out / 'sweep.json'}")
        return
    if a.eval_only:
        res, pics = evaluate(seg, cls, hier, held, a, dev, nb, preview)
        emit(**{k: v for k, v in res.items() if isinstance(v, (int, float))})
        log(f"eval done: {out / 'eval.json'}")
        (out / "eval.json").write_text(json.dumps({"args": vars(a), **res}, indent=1))
        sheet(pics).save(out / "previews" / "eval.png")
        return

    t0 = time.time()
    tr = load_frames(root, labels, {0}, hr=a.hr)
    x, y, inst, cell, brands, _ = tr[:6]
    hbs = tr[6] if a.hr else None
    log(f"train frames: {len(x)} ({(x.nbytes + y.nbytes + inst.nbytes + cell.nbytes) / 2**30:.1f} GB, {time.time() - t0:.0f} s)")
    area = np.stack([np.bincount(f.ravel(), minlength=256) for f in inst])

    teacher = load_cls(a.cls, dev).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": seg.parameters(), "lr": a.lr_seg}, {"params": cls.parameters(), "lr": a.lr_cls}], weight_decay=0.01)
    base = [a.lr_seg, a.lr_cls]
    total = a.epochs * a.steps
    pos_weight = torch.tensor(a.pos_weight, device=dev)
    hist, ep0, step, best = [], 0, 0, -1.0
    ck = out / "ckpt.pt"
    if ck.exists():
        r = torch.load(ck, map_location=dev, weights_only=False)
        seg.load_state_dict(r["seg"])
        cls.load_state_dict(r["cls"])
        opt.load_state_dict(r["opt"])
        hist, ep0, step, best = r["hist"], r["epoch"], r["step"], r["best"]
        torch.set_rng_state(r["rng"].cpu())  # loaded onto the GPU with the checkpoint; set_rng_state takes a CPU ByteTensor
        log(f"resumed after epoch {ep0}")
    else:
        res, pics = evaluate(seg, cls, hier, held, a, dev, nb, preview)
        emit(epoch=0, epoch_total=a.epochs, step=0, step_total=a.epochs * a.steps, **{k: v for k, v in res.items() if isinstance(v, (int, float))})
        sheet(pics).save(out / "previews" / "ep000.png")
        hist.append({"epoch": 0, **res})
    rng = np.random.default_rng(a.seed + ep0)
    for ep in range(ep0, a.epochs):
        t0 = time.time()
        sums = np.zeros(5)
        n_crops = 0
        for _ in range(a.steps):
            f = min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * f
            idx = rng.choice(len(x), a.batch, replace=False)
            xb = torch.from_numpy(x[idx]).to(dev)
            yb = torch.from_numpy(y[idx]).to(dev)
            cb8 = torch.from_numpy(cell[idx]).to(dev)
            ib = torch.from_numpy(inst[idx]).to(dev)
            img = xb.permute(0, 3, 1, 2).float() / 255
            B = len(idx)
            rot_ang = None
            if a.train_rotate > 0:
                # rotation (with the masks); no mirroring: logos must not be flipped
                ang = torch.empty(B, device=dev).uniform_(-a.train_rotate, a.train_rotate) * math.pi / 180
                ang = ang * (torch.rand(B, device=dev) < a.train_rotate_p)
                img, (yb, ib, cb8) = rotate_frames(img, [yb, ib, cb8], ang)
                rot_ang = ang
            cb = cb8.long()[:, None]
            yk, ik = yb.cpu().numpy(), ib.cpu().numpy()
            ak = [np.bincount(f.ravel(), minlength=256) for f in ik]
            u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)
            fc, fg, fch = u(0.75, 1.25), u(0.8, 1.2), torch.empty(B, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
            m = img.mean((1, 2, 3), keepdim=True)
            img = (((img - m) * fc + m) * fg * fch).clamp(0, 1)
            src = img
            if hbs is not None:
                src = decode_hr(hbs, idx, dev)
                ms = src.mean((1, 2, 3), keepdim=True)
                src = (((src - ms) * fc + ms) * fg * fch).clamp(0, 1)
                if rot_ang is not None:
                    src, _ = rotate_frames(src, [], rot_ang)
            inp = F.pad(img - 0.5, (0, 0, 0, 384 - H))
            logits = seg(inp)[:, :, :H]
            prob = torch.sigmoid(logits)
            cover = (yb.float() / 250.0).clamp(max=1.0)[:, None]
            valid = (yb != 255).float()[:, None]
            seg_loss, bce, tv = loss_fn(logits, cover, valid, pos_weight, a, None, cb)
            # crops: the segmenter's own regions (closed loop) + every hand-masked logo
            pn = prob[:, 0].detach().float().cpu().numpy()
            crops, tgt = [], []
            for k in range(B):
                fi = idx[k]
                lab, regs = regions(pn[k], a.thr, a.topk)
                for rid, box in regs:
                    lbl = region_label(lab, rid, ik[k], yk[k], brands[fi], ak[k])
                    if lbl is not None:
                        crops.append((k, square(box)))
                        tgt.append(lbl)
                for lid in np.nonzero(ak[k][1:])[0] + 1:
                    if ak[k][lid] < 16:
                        continue
                    ys_, xs_ = np.nonzero(ik[k] == lid)
                    crops.append((k, square((xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1))))
                    b = brands[fi].get(lid, -1)
                    tgt.append((KIND_POS, b) if b >= 0 else (KIND_UNK, -1))
            cls_loss = kd = torch.zeros((), device=dev)
            if crops:
                bidx = [c[0] for c in crops]
                boxes = [c[1] for c in crops]
                theta = torch.zeros(len(crops), device=dev)
                if a.deskew:
                    with torch.no_grad():
                        gray = src.mean(1)
                        for k in set(bidx):
                            sel = [j for j, bk in enumerate(bidx) if bk == k]
                            theta[sel] = skew(gray[k], [boxes[j] for j in sel], a.deskew_min)
                n = len(crops)
                jit = (torch.empty(n, device=dev).uniform_(-0.09, 0.09), torch.empty(n, device=dev).uniform_(0.9, 1.1),
                       torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05))
                rgb, pc = sample_crops(src, prob if a.prob else prob.detach(), bidx, boxes, theta, jit, sup=4 if hbs is not None else SUPER)
                kinds = np.array([t[0] for t in tgt])
                bb = np.array([t[1] for t in tgt])
                pos = kinds == KIND_POS
                rej = np.where(kinds == KIND_UNK, 0, 1)
                tv_ = torch.from_numpy(np.where(pos, -100, labels.nv + rej)).to(dev)
                td_ = torch.from_numpy(np.where(pos, -100, labels.nd + rej)).to(dev)
                tb_ = torch.from_numpy(np.where(pos, bb, labels.nb + rej)).to(dev)
                w_ = torch.from_numpy(np.where(pos, 2.0, 1.0)).float().to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = cls.embed(cls_input(rgb, pc, a.prob))
                lv = cls.proto_logits(e)
                cls_loss = hier_loss(lv, hier, tv_, td_, tb_, w_)
                if a.kd > 0:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        lt = teacher.proto_logits(teacher.embed(cls_input(rgb, pc, False)))
                    kd = F.kl_div(F.log_softmax(lv / a.T, 1), F.log_softmax(lt.float() / a.T, 1), log_target=True, reduction="batchmean") * a.T ** 2
                n_crops += n
            loss = seg_loss + a.cls_weight * cls_loss + a.kd * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += [loss.item(), bce.item(), tv.item(), cls_loss.item(), kd.item()]
            step += 1
            if step % 50 == 0:
                emit(step=step, step_total=total, train_loss=loss.item(), train_cls=cls_loss.item())
        L = sums / a.steps
        el = time.time() - t0
        res, pics = evaluate(seg, cls, hier, held, a, dev, nb, preview)
        score = res["masked"] + res["brand_ok"]
        rec = {"epoch": ep + 1, "loss": L[0], "bce": L[1], "tversky": L[2], "cls": L[3], "kd": L[4],
               "crops_per_step": n_crops / a.steps, "seconds": el, **res}
        hist.append(rec)
        emit(epoch=ep + 1, epoch_total=a.epochs, step=step, step_total=total, **{k: v for k, v in rec.items() if k != "epoch" and isinstance(v, (int, float))})
        sheet(pics).save(out / "previews" / f"ep{ep + 1:03d}.png")
        state = {"seg": seg.state_dict(), "cls": cls.state_dict(), "cls_arch": cls.arch, "nv": cls.nv, "arch": seg.arch,
                 "opt": opt.state_dict(), "hist": hist, "epoch": ep + 1, "step": step, "best": max(best, score),
                 "rng": torch.get_rng_state(), "args": vars(a)}
        if score > best:
            best = score
            torch.save(state, str(out / "best.pt") + ".tmp")
            os.replace(str(out / "best.pt") + ".tmp", out / "best.pt")
        torch.save(state, str(ck) + ".tmp")
        if ck.exists():
            os.replace(ck, str(ck) + ".bak")
        os.replace(str(ck) + ".tmp", ck)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
    log(f"done; best masked + brand_ok {best:.3f}")


def sheet(pics):
    if not pics:
        return Image.new("RGB", (8, 8))
    w, h = pics[0].size
    s = Image.new("RGB", (w, h * len(pics)))
    for k, p in enumerate(pics):
        s.paste(p, (0, k * h))
    return s


if __name__ == "__main__":
    main()
