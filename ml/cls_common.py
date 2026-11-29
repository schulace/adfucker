"""Shared pieces of the stage-2 classifier experiment: label hierarchy, ad spend, shard loading,
GPU-side resizing / augmentation, models, prototype logits and the hierarchical loss.

Runs in the uv environment (scripts/py) (torch + CUDA). Crops are 128x128 uint8 RGB (ml/cls_data.py).
"""
import json
import math
import subprocess
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = [128, 96, 64, 48, 32, 24, 16]
N_UNK_PROTO = 4
N_NB_PROTO = 8
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
KIND_POS, KIND_UNK, KIND_FOOT, KIND_LOOK = 0, 1, 2, 3
SURFACES = ["flat", "cylinder", "cloth"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- labels

class Labels:
    """variant (765) -> design (153) -> brand (133); the two reject classes are appended at
    every level: index n_level = unknown branding, n_level + 1 = not branding."""

    def __init__(self, library, spend_tsv):
        lib = Path(library)
        self.variants = json.load(open(lib / "library.json"))["variants"]
        designs, brands = [], []
        for v in self.variants:
            b, var = v.split("/")
            meta = tomllib.load(open(lib / b / var / "meta.toml", "rb"))
            base = meta.get("generated_from") or var
            designs.append(f"{b}/{base}")
            brands.append(b)
        self.designs = sorted(set(designs))
        self.brands = sorted(set(brands))
        di = {d: i for i, d in enumerate(self.designs)}
        bi = {b: i for i, b in enumerate(self.brands)}
        self.v2d = np.array([di[d] for d in designs])
        self.v2b = np.array([bi[b] for b in brands])
        self.nv, self.nd, self.nb = len(self.variants), len(self.designs), len(self.brands)
        self.spend = np.zeros(self.nb)
        self.company = [""] * self.nb
        for line in open(spend_tsv, encoding="utf-8").read().splitlines()[1:]:
            b, c, s, _ = line.split("\t")
            self.spend[bi[b]] = float(s)
            self.company[bi[b]] = c
        assert (self.spend > 0).all(), "brand without spend"
        self.share = self.spend / self.spend.sum()

    def targets(self, kind, variant):
        """Class index at variant / design / brand level for each crop."""
        kind = np.asarray(kind)
        variant = np.asarray(variant).astype(np.int64)
        pos = kind == KIND_POS
        rej = np.where(kind == KIND_UNK, 0, 1)
        tv = np.where(pos, variant, self.nv + rej)
        td = np.where(pos, self.v2d[np.clip(variant, 0, None)], self.nd + rej)
        tb = np.where(pos, self.v2b[np.clip(variant, 0, None)], self.nb + rej)
        return tv, td, tb

    def sample_weights(self, kind, variant, alpha):
        """brand spend ^ alpha, normalised to mean 1 over positives; reject crops weight 1."""
        kind = np.asarray(kind)
        pos = kind == KIND_POS
        w = np.ones(len(kind))
        if pos.any():
            ws = self.spend[self.v2b[np.asarray(variant)[pos]]] ** alpha
            w[pos] = ws / ws.mean()
        return w


# ---------------------------------------------------------------- shards

FIELDS = ["kind", "jit", "variant", "surface", "vis", "occ", "side", "frame", "inst", "font_split", "bg",
          "source", "seg_cov", "seg_frac", "seg_prob"]
# Fields added with the stage-1 segment crops (brandmask seg-crops): shards and packs written before
# them get these values. source: 0 = crop of a ground-truth box (ml/cls_data.py) or a rendered view,
# 1 = crop of a stage-1 segment (jit 3); seg_cov / seg_frac: fraction of the labelled instance inside
# the segment / of the segment on it (for not-branding segments the largest over all instances and
# distractors); seg_prob: the segment's mean stage-1 probability. -1 = not a segment.
FIELD_DEFAULTS = {"source": 0, "seg_cov": -1.0, "seg_frac": -1.0, "seg_prob": -1.0}
FIELD_DTYPES = {"kind": np.int8, "jit": np.int8, "variant": np.int16, "surface": np.int8, "vis": np.float32,
                "occ": np.float32, "side": np.float32, "frame": np.int16, "inst": np.int16, "font_split": np.int8,
                "bg": np.int8, "source": np.int8, "seg_cov": np.float32, "seg_frac": np.float32, "seg_prob": np.float32}
SOURCE_SEGMENT = 1
JIT_SEGMENT = 3


def field(z, k, n):
    """Column k of an npz / dict with n rows, or its default if the file predates the field."""
    files = z.files if hasattr(z, "files") else z.keys()
    if k in files:
        return z[k]
    return np.full(n, FIELD_DEFAULTS[k], FIELD_DTYPES[k])


def load_shards(dirs, with_crops=True):
    """Concatenate all clip shards of the given cache dirs. Returns dict of numpy arrays plus
    'set' (index into dirs) and 'clip' (clip number)."""
    parts = {k: [] for k in FIELDS + ["crops", "set", "clip"]}
    for si, d in enumerate(dirs):
        files = sorted(Path(d).glob("clip_*.npz"))
        for f in files:
            z = np.load(f)
            n = len(z["kind"])
            for k in FIELDS:
                parts[k].append(field(z, k, n))
            if with_crops:
                parts["crops"].append(z["crops"])
            parts["set"].append(np.full(n, si, np.int8))
            parts["clip"].append(np.full(n, int(f.stem.split("_")[1]), np.int16))
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()}
    return out


# ---------------------------------------------------------------- GPU preprocessing

def to_float(crops_u8):
    """[B,128,128,3] uint8 (GPU) -> [B,3,128,128] float in [0,1]."""
    return crops_u8.permute(0, 3, 1, 2).float().div_(255.0)


def resize_to(x, r, n):
    """Area-downscale to r x r (the 'crop size'), then resize to the model input n x n."""
    if x.shape[-1] != r:
        x = F.interpolate(x, size=(r, r), mode="area")
    if r != n:
        x = F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False, antialias=r > n)
    return x


def normalise(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def _dct_matrix(device):
    k = torch.arange(8, device=device, dtype=torch.float32)
    d = torch.cos((2 * k[None, :] + 1) * k[:, None] * math.pi / 16) * math.sqrt(2 / 8)
    d[0] /= math.sqrt(2)
    return d


Q_LUMA = torch.tensor([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=torch.float32).view(8, 8)
Q_CHROMA = torch.full((8, 8), 99.0)
Q_CHROMA[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]], dtype=torch.float32)


def jpeg_sim(x, quality):
    """Blockwise 8x8 DCT quantisation in YCbCr (JPEG without chroma subsampling / entropy
    coding). x [B,3,H,W] in [0,1] with H, W multiples of 8; quality [B] in 1..100."""
    B, _, H, W = x.shape
    dev = x.device
    m = torch.tensor([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], device=dev)
    y = torch.einsum("ij,bjhw->bihw", m, x * 255.0) - torch.tensor([128.0, 0, 0], device=dev).view(1, 3, 1, 1)
    blocks = y.view(B, 3, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5)  # B,3,h,w,8,8
    D = _dct_matrix(dev)
    coef = D @ blocks @ D.T
    q = quality.float().clamp(1, 100)
    scale = torch.where(q < 50, 5000 / q, 200 - 2 * q) / 100.0  # B
    Q = torch.stack([Q_LUMA, Q_CHROMA, Q_CHROMA]).to(dev)  # 3,8,8
    Q = (Q[None] * scale.view(B, 1, 1, 1)).clamp(min=1).view(B, 3, 1, 1, 8, 8)
    coef = torch.round(coef / Q) * Q
    rec = (D.T @ coef @ D).permute(0, 1, 2, 4, 3, 5).reshape(B, 3, H, W)
    rec = rec + torch.tensor([128.0, 0, 0], device=dev).view(1, 3, 1, 1)
    inv = torch.linalg.inv(m)
    return (torch.einsum("ij,bjhw->bihw", inv, rec) / 255.0).clamp(0, 1)


def gaussian_blur(x, sigma):
    """Per-sample separable gaussian blur; sigma [B] in px (0 = none)."""
    B, C, H, W = x.shape
    k = 7
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    s = sigma.clamp(min=1e-3).view(B, 1)
    ker = torch.exp(-0.5 * (t[None] / s) ** 2)
    ker = ker / ker.sum(1, keepdim=True)
    ker = ker.repeat_interleave(C, 0)  # B*C, k
    xx = x.reshape(1, B * C, H, W)
    pad = k // 2
    if H > pad and W > pad:
        xx = F.pad(xx, (pad, pad, pad, pad), mode="reflect")
    else:
        xx = F.pad(xx, (pad, pad, pad, pad), mode="replicate")
    xx = F.conv2d(xx, ker.view(B * C, 1, k, 1), groups=B * C)
    xx = F.conv2d(xx, ker.view(B * C, 1, 1, k), groups=B * C)
    return xx.view(B, C, H, W)


def rotate_crops(x, ang):
    """Square crops x [B,C,S,S] rotated about their centre by ang (radians, per crop; image coordinates,
    y down), bilinear, edge pixels replicated."""
    B = x.shape[0]
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def crop_skew(x, sigma=0.35, min_strength=0.15):
    """Skew (radians, |theta| <= pi/4) of square crops x [B,3,S,S] in [0,1], FUTURE_WORK §3 option b'
    (as ml/train_joint.py skew, on a whole crop): magnitude-weighted circular mean of exp(i 4 phi) of the
    Sobel gradients under a Gaussian window (sigma = 0.35 side); 0 where the peak strength is below
    min_strength. Rotating the crop by -theta (rotate_crops) levels its dominant edges, modulo 90 deg."""
    g = x.mean(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device)[None, None] / 8
    gx = F.conv2d(g, kx, padding=1)[:, 0]
    gy = F.conv2d(g, kx.transpose(2, 3), padding=1)[:, 0]
    S = x.shape[-1]
    t = (torch.arange(S, device=x.device) + 0.5) / S - 0.5
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    win = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))[None]
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    phi = torch.atan2(gy, gx)
    wm = win * mag
    zc = (wm * torch.cos(4 * phi)).sum((1, 2))
    zs = (wm * torch.sin(4 * phi)).sum((1, 2))
    strength = torch.sqrt(zc ** 2 + zs ** 2) / wm.sum((1, 2)).clamp_min(1e-8)
    theta = torch.atan2(zs, zc) / 4
    return torch.where(strength >= min_strength, theta, torch.zeros_like(theta))


def augment_128(x, g):
    """Rotation (+-10 deg) and colour jitter at 128 px. x [B,3,128,128] in [0,1]."""
    B = x.shape[0]
    dev = x.device
    u = lambda lo, hi: torch.rand(B, device=dev, generator=g) * (hi - lo) + lo
    ang = u(-10, 10) * math.pi / 180
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    bright = u(0.7, 1.3).view(B, 1, 1, 1)
    contrast = u(0.7, 1.3).view(B, 1, 1, 1)
    sat = u(0.6, 1.4).view(B, 1, 1, 1)
    gains = (torch.rand(B, 3, 1, 1, device=dev, generator=g) * 0.2 + 0.9)
    x = x * bright * gains
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = gray + (x - gray) * sat
    return x.clamp(0, 1)


def homography_grid(B, S, ang, jitter, g, device):
    """Sampling grid [B,S,S,2] (normalised coordinates, align_corners=False) of a random perspective view of
    the crop, mostly out-of-plane tilt: the output square's corners map to the input square's corners moved
    as a trapezoid (a vertical and a horizontal tilt, each U(-jitter, jitter) of the side: one edge narrower,
    the opposite wider), plus independent corner noise of U(-jitter / 3, jitter / 3), then rotated by ang
    (radians) about the centre."""
    base = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], device=device)  # TL TR BR BL
    tv = (torch.rand(B, device=device, generator=g) * 2 - 1) * (2 * jitter)
    th = (torch.rand(B, device=device, generator=g) * 2 - 1) * (2 * jitter)
    sgn = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)  # top edge in / bottom out by tv; left in / right out by th
    off = torch.stack([tv[:, None] * sgn[None], th[:, None] * sgn[None]], -1)
    dst = base[None] + off + (torch.rand(B, 4, 2, device=device, generator=g) * 2 - 1) * (2 * jitter / 3)
    c, s = torch.cos(ang).view(B, 1), torch.sin(ang).view(B, 1)
    dst = torch.stack([c * dst[..., 0] - s * dst[..., 1], s * dst[..., 0] + c * dst[..., 1]], -1)
    # solve H (h33 = 1) with H @ [base, 1] ~ [dst, 1]
    A = torch.zeros(B, 8, 8, device=device)
    rhs = torch.zeros(B, 8, device=device)
    for i in range(4):
        x, y = base[i, 0], base[i, 1]
        u, v = dst[:, i, 0], dst[:, i, 1]
        A[:, 2 * i, 0], A[:, 2 * i, 1], A[:, 2 * i, 2] = x, y, 1
        A[:, 2 * i, 6], A[:, 2 * i, 7] = -u * x, -u * y
        A[:, 2 * i + 1, 3], A[:, 2 * i + 1, 4], A[:, 2 * i + 1, 5] = x, y, 1
        A[:, 2 * i + 1, 6], A[:, 2 * i + 1, 7] = -v * x, -v * y
        rhs[:, 2 * i], rhs[:, 2 * i + 1] = u, v
    h = torch.linalg.solve(A, rhs)
    H = torch.cat([h, torch.ones(B, 1, device=device)], 1).view(B, 3, 3)
    t = (torch.arange(S, device=device, dtype=torch.float32) + 0.5) / S * 2 - 1
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    p = torch.stack([xx, yy, torch.ones_like(xx)], -1).view(1, S * S, 3)
    q = p @ H.transpose(1, 2)
    q = q[..., :2] / q[..., 2:].clamp_min(1e-6)
    return q.view(B, S, S, 2)


def augment_strong(x, g, jitter=0.15, max_rot=3.0, p_gray=0.08):
    """augment_128 with a wider geometry and colour range (--aug-strong): a random perspective view
    (homography_grid: out-of-plane tilt up to `jitter` of the side) with only a mild in-plane rotation
    (+-max_rot deg: training with --rot deskew levels the crop afterwards anyway, so the strength goes into
    tilt / foreshortening). Applied to the upright crop BEFORE rotate_views (camera perspective first, then
    the deskew levels it, as at run time). Brightness / contrast / per-channel
    gains as augment_128, then gamma U(0.7, 1.4), saturation U(0.6, 1.35), a hue rotation about the grey axis
    of at most +-12 deg (brand colours identify brands) and grayscale with p = p_gray. x [B,3,S,S] in [0,1]."""
    B, _, S, _ = x.shape
    dev = x.device
    u = lambda lo, hi: torch.rand(B, device=dev, generator=g) * (hi - lo) + lo
    ang = u(-max_rot, max_rot) * math.pi / 180
    grid = homography_grid(B, S, ang, jitter, g, dev)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    bright = u(0.7, 1.3).view(B, 1, 1, 1)
    contrast = u(0.7, 1.3).view(B, 1, 1, 1)
    gains = (torch.rand(B, 3, 1, 1, device=dev, generator=g) * 0.2 + 0.9)
    x = (x * bright * gains).clamp(0, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean).clamp(0, 1)
    x = x.clamp_min(1e-6) ** u(0.7, 1.4).view(B, 1, 1, 1)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = gray + (x - gray) * u(0.6, 1.35).view(B, 1, 1, 1)
    # hue: rotation about the (1,1,1) axis (Rodrigues)
    th = u(-12, 12) * math.pi / 180
    K = torch.tensor([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=torch.float32, device=dev) / math.sqrt(3)
    R = (torch.eye(3, device=dev)[None] + torch.sin(th).view(B, 1, 1) * K[None]
         + (1 - torch.cos(th)).view(B, 1, 1) * (K @ K)[None])
    x = torch.einsum("bij,bjhw->bihw", R, x)
    gm = (torch.rand(B, device=dev, generator=g) < p_gray).view(B, 1, 1, 1)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)
    x = torch.where(gm, gray, x)
    return x.clamp(0, 1)


def augment_small(x, g, p_blur=0.5, p_jpeg=0.5):
    """Blur and JPEG noise at the working (crop) resolution."""
    B = x.shape[0]
    dev = x.device
    blur = torch.rand(B, device=dev, generator=g) < p_blur
    if blur.any():
        sig = torch.rand(int(blur.sum()), device=dev, generator=g) * 1.2 + 0.3
        x[blur] = gaussian_blur(x[blur], sig)
    jp = torch.rand(B, device=dev, generator=g) < p_jpeg
    if jp.any():
        q = torch.randint(25, 91, (int(jp.sum()),), device=dev, generator=g)
        x[jp] = jpeg_sim(x[jp], q)
    return x


def rotate_views(x, mode, g):
    """Rotation training views (FUTURE_WORK §3) of crops x [B,3,S,S] in [0,1]: `none` leaves them; `any`
    rotates each by U(0, 360) deg; `deskew` does the same and then levels it with the gradient-histogram
    rotater (crop_skew) as at inference, so it ends up at a multiple of 90 deg from upright, the same for a
    given logo every time. One resampling either way."""
    if mode == "none":
        return x
    ang = torch.rand(x.shape[0], device=x.device, generator=g) * (2 * math.pi)
    if mode == "deskew":
        ang = ang + crop_skew(rotate_crops(x, ang))
    return rotate_crops(x, ang)


def train_batch(crops_u8, n_in, g, sizes=SIZES, rot="none"):
    """Mixed-resolution augmented batch: each crop is area-downscaled to a random size from
    `sizes`, augmented, and resized to the model input n_in. rot: rotate_views mode."""
    x = rotate_views(augment_128(to_float(crops_u8), g), rot, g)
    B = x.shape[0]
    pick = torch.randint(0, len(sizes), (B,), device=x.device, generator=g)
    out = torch.empty(B, 3, n_in, n_in, device=x.device)
    for i, r in enumerate(sizes):
        m = pick == i
        if m.any():
            xs = x[m]
            if r != 128:
                xs = F.interpolate(xs, size=(r, r), mode="area")
            xs = augment_small(xs, g)
            out[m] = resize_to(xs, r, n_in)
    return normalise(out)


def eval_batch(crops_u8, r, n_in):
    return normalise(resize_to(to_float(crops_u8), r, n_in))


# ---------------------------------------------------------------- models

class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


class SmallResNet(nn.Module):
    def __init__(self, dim=128, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers += [BasicBlock(cin, w, stride), BasicBlock(w, w, 1)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, dim)

    def forward(self, x):
        return self.fc(self.body(self.stem(x)).mean(dim=(2, 3)))


class MobileNetEmb(nn.Module):
    def __init__(self, dim=128, pretrained=True):
        super().__init__()
        import torchvision
        w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = torchvision.models.mobilenet_v3_small(weights=w).features
        self.fc = nn.Linear(576, dim)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3)))


class DinoEmb(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.fc = nn.Linear(384 * 2, dim)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        return self.fc(torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1))


class ConvBN(nn.Sequential):
    """conv (no bias) + BatchNorm; folded into one biased conv at export (ml/cls_export_student.py)."""

    def __init__(self, cin, cout, k, stride=1, groups=1):
        super().__init__(nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout))


class PlainBlock(nn.Module):
    """3x3 conv-BN-ReLU, 3x3 conv-BN, + shortcut (identity or 1x1 conv-BN), ReLU."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a = ConvBN(cin, cout, 3, stride)
        self.b = ConvBN(cout, cout, 3)
        self.short = ConvBN(cin, cout, 1, stride) if stride != 1 or cin != cout else None

    def forward(self, x):
        y = self.b(F.relu(self.a(x)))
        return F.relu(y + (x if self.short is None else self.short(x)))


class DSBlock(nn.Module):
    """Two depthwise-separable convs (dw 3x3-BN-ReLU, pw 1x1-BN[-ReLU]) + shortcut, ReLU."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a_dw = ConvBN(cin, cin, 3, stride, groups=cin)
        self.a_pw = ConvBN(cin, cout, 1)
        self.b_dw = ConvBN(cout, cout, 3, groups=cout)
        self.b_pw = ConvBN(cout, cout, 1)
        self.short = ConvBN(cin, cout, 1, stride) if stride != 1 or cin != cout else None

    def forward(self, x):
        y = F.relu(self.a_pw(F.relu(self.a_dw(x))))
        y = self.b_pw(F.relu(self.b_dw(y)))
        return F.relu(y + (x if self.short is None else self.short(x)))


class StudentNet(nn.Module):
    """Small CNN for 48x48 crops, WGSL-friendly ops only (conv, ReLU, residual add, global
    average pool, linear): stem 3x3 s1 (48 px), then one stage per width, each halving the
    resolution in its first block (48 -> 24 -> 12 -> 6 px), GAP, linear to the embedding."""

    def __init__(self, dim=128, block="plain", stem=32, widths=(48, 96, 192), blocks=2):
        super().__init__()
        B = {"plain": PlainBlock, "ds": DSBlock}[block]
        self.stem = ConvBN(3, stem, 3)
        layers, cin = [], stem
        for w in widths:
            layers.append(B(cin, w, 2))
            layers += [B(w, w, 1) for _ in range(blocks - 1)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, dim)
        self.cfg = {"block": block, "stem": stem, "widths": list(widths), "blocks": blocks, "dim": dim}

    def forward(self, x):
        return self.fc(self.body(F.relu(self.stem(x))).mean(dim=(2, 3)))


MODELS = {
    # name: (constructor, default input size, backbone parameter prefix)
    "dino": (DinoEmb, 112, "backbone."),
    "mnv3": (MobileNetEmb, 64, "features."),
    "resnet": (SmallResNet, 64, None),
    # distillation students (ml/train_student.py), 48x48 input
    "s_plain": (lambda dim: StudentNet(dim, "plain"), 48, None),
    # plain 3x3 residual blocks, stem 32, 48/96/192 channels: 1.58 M params, 0.263 GFLOPs (0.132 GMACs)
    # depthwise-separable blocks at twice the width: 0.85 M params, 0.134 GFLOPs (0.067 GMACs)
    "s_ds": (lambda dim: StudentNet(dim, "ds", widths=(96, 192, 384)), 48, None),
    # plain blocks, stem 48, 64/128/256 channels: 2.80 M params, 0.471 GFLOPs (capacity check)
    "s_wide": (lambda dim: StudentNet(dim, "plain", stem=48, widths=(64, 128, 256)), 48, None),
}


class Classifier(nn.Module):
    """Embedding net + prototypes: nv variant prototypes, N_UNK_PROTO unknown-branding and
    N_NB_PROTO not-branding prototypes. Logits = s * cos(embedding, prototype)."""

    def __init__(self, arch, nv, dim=128, s=16.0):
        super().__init__()
        self.arch = arch
        self.net = MODELS[arch][0](dim)
        self.nv = nv
        self.protos = nn.Parameter(F.normalize(torch.randn(nv + N_UNK_PROTO + N_NB_PROTO, dim), dim=1))
        self.s = s

    def embed(self, x):
        return F.normalize(self.net(x).float(), dim=1)

    def proto_logits(self, emb, protos=None):
        """[B, nv + 2] variant-level logits: variants, then LSE over the unknown-branding and
        the not-branding prototypes."""
        p = F.normalize(self.protos if protos is None else protos, dim=1)
        l = self.s * emb @ p.T
        nv = self.nv
        unk = torch.logsumexp(l[:, nv:nv + N_UNK_PROTO], 1, keepdim=True)
        nb = torch.logsumexp(l[:, nv + N_UNK_PROTO:], 1, keepdim=True)
        return torch.cat([l[:, :nv], unk, nb], 1)


class Hierarchy:
    """Group variant-level logits [B, nv+2] into design [B, nd+2] / brand [B, nb+2] logits by
    logsumexp over member variants; the two reject columns pass through."""

    def __init__(self, labels: Labels, device):
        self.nv, self.nd, self.nb = labels.nv, labels.nd, labels.nb
        self.Md = torch.zeros(labels.nd, labels.nv, device=device)
        self.Md[torch.as_tensor(labels.v2d), torch.arange(labels.nv)] = 1
        self.Mb = torch.zeros(labels.nb, labels.nv, device=device)
        self.Mb[torch.as_tensor(labels.v2b), torch.arange(labels.nv)] = 1
        self.v2b = torch.as_tensor(labels.v2b, device=device)
        self.log_prior_b = torch.as_tensor(np.log(labels.share * labels.nb), dtype=torch.float32, device=device)

    def group(self, lv, M):
        v = lv[:, :self.nv]
        mx = v.max(1, keepdim=True).values
        g = torch.log((torch.exp(v - mx) @ M.T).clamp_min(1e-30)) + mx
        return torch.cat([g, lv[:, self.nv:]], 1)

    def levels(self, lv, tau=0.0):
        """(variant, design, brand) logits. tau adds tau * log(nb * share_b) to every variant of
        brand b (= to the brand logit), i.e. a spend prior relative to uniform."""
        if tau:
            lv = torch.cat([lv[:, :self.nv] + tau * self.log_prior_b[self.v2b][None], lv[:, self.nv:]], 1)
        return lv, self.group(lv, self.Md), self.group(lv, self.Mb)


def hier_loss(lv, hier, tv, td, tb, w):
    v, d, b = hier.levels(lv)
    l = 0.25 * F.cross_entropy(v, tv, reduction="none") + 0.25 * F.cross_entropy(d, td, reduction="none") \
        + 0.5 * F.cross_entropy(b, tb, reduction="none")
    return (l * w).sum() / w.sum()


# ---------------------------------------------------------------- misc

class GpuUtil:
    """Samples nvidia-smi GPU utilisation every 0.5 s in the background."""

    def __init__(self):
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.samples.append(float(out.split()[0]))
            except Exception:
                return
            self.stop.wait(0.5)

    def take(self):
        s, self.samples = self.samples, []
        return (sum(s) / len(s), len(s)) if s else (float("nan"), 0)


def build_model(arch, nv, device):
    m = Classifier(arch, nv).to(device)
    return m


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = Classifier(ck["arch"], ck["nv"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


@torch.no_grad()
def embed_all(model, crops_u8_gpu, r, n_in, batch=1024):
    out = []
    for i in range(0, len(crops_u8_gpu), batch):
        x = eval_batch(crops_u8_gpu[i:i + batch], r, n_in)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.embed(x)
        out.append(e.float())
    return torch.cat(out) if out else torch.zeros(0, 128, device=crops_u8_gpu.device)


# ---------------------------------------------------------------- packed training sets

def load_pack(d):
    """A pack written by ml/cls_pack.py: (crops memmap uint8 [N,S,S,3] (S = 128, or smaller after
    ml/pack_resize.py), dict of meta arrays)."""
    d = Path(d)
    crops = np.load(d / "crops.npy", mmap_mode="r")
    z = np.load(d / "meta.npz")
    meta = {k: z[k] for k in z.files if k != "names"}
    for k in FIELD_DEFAULTS:
        meta[k] = field(meta, k, len(crops))
    meta["names"] = json.loads(str(z["names"]))
    return crops, meta


class HostBatches:
    """Background gather of training batches from a host (memory-mapped) uint8 crop array:
    for each index batch, a worker thread gathers the rows (torch index_select releases the GIL),
    pins them and copies them to the GPU on a side stream. Iterate with `for idx, crops in ...`."""

    def __init__(self, crops_np, dev, depth=4, threads=3):
        import queue
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only memmap: torch warns, we never write
            self.t = torch.from_numpy(crops_np)
        self.dev, self.depth, self.threads, self.queue = dev, depth, threads, queue

    def run(self, batches):
        """batches: list of CPU int64 index tensors. Yields (idx on GPU, uint8 crops on GPU) in order."""
        q_out = {}
        cv = threading.Condition()
        nxt = [0]
        err = []

        def work(wi):
            stream = torch.cuda.Stream(self.dev)
            try:
                for k in range(wi, len(batches), self.threads):
                    with cv:
                        cv.wait_for(lambda: k < nxt[0] + self.depth or err)
                        if err:
                            return
                    idx = batches[k]
                    order = torch.argsort(idx)
                    rows = torch.index_select(self.t, 0, idx[order]).pin_memory()
                    with torch.cuda.stream(stream):
                        g = rows.to(self.dev, non_blocking=True)
                        gi = idx[order].to(self.dev, non_blocking=True)
                    stream.synchronize()
                    with cv:
                        q_out[k] = (gi, g)
                        cv.notify_all()
            except Exception as e:  # surfaced in the consumer
                with cv:
                    err.append(e)
                    cv.notify_all()

        ws = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(self.threads)]
        for w in ws:
            w.start()
        cur = torch.cuda.current_stream(self.dev)
        for k in range(len(batches)):
            with cv:
                cv.wait_for(lambda: k in q_out or err)
                if err:
                    raise err[0]
                gi, g = q_out.pop(k)
                nxt[0] = k + 1
                cv.notify_all()
            g.record_stream(cur)
            gi.record_stream(cur)
            yield gi, g
        for w in ws:
            w.join()
