"""Trains the stage-1 segmenter (ml/seg_model.py) on packs written by `brandmask seg-pack`.

Packs are decoded into host RAM as uint8 (x [N,360,640,3], y [N,360,640]); a background thread gathers
random batches and copies them to the GPU, where all augmentation runs:
  - scale (one factor per batch, log-uniform in [--scale-min, --scale-max], antialiased) and a
    random 288x512 crop per sample (padding past the frame: grey input, ignored label), h-flip;
  - colour: brightness / contrast / per-channel gain / saturation / gamma, some grayscale;
  - Gaussian blur (random sigma per batch), Gaussian noise.
Loss on non-ignored pixels: BCE with pos_weight (--pos-weight) + Tversky (alpha FP 0.3, beta FN
0.7), both favouring recall. Validation (full 640x384 frames) every epoch: pixel precision /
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


def size_weights(y, inst, ref, wmax):
    """uint8 per-pixel loss weight x16 (16 = 1.0): branding pixels of instance k get
    clip(sqrt(ref / area_k), 1, wmax), so small logos count as much as large ones; others 1."""
    w = np.full(y.shape, 16, np.uint8)
    for f in range(len(y)):
        ids = inst[f].astype(np.int64)
        area = np.bincount(ids.ravel())
        fac = np.clip(np.sqrt(ref / np.maximum(area, 1)), 1.0, wmax)
        fac[0] = 1.0
        w[f] = np.round(fac[ids] * 16).clip(16, 255).astype(np.uint8)
    return w


class Batches:
    """Background thread: random batches from host arrays, copied to the GPU."""

    def __init__(self, xs, ys, batch, device, depth=6, weights=None, ws=None):
        self.xs, self.ys, self.ws = xs, ys, ws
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
        while not self.stop.is_set():
            sets = np.random.choice(len(self.xs), self.batch, p=p)
            xb = np.empty((self.batch,) + self.xs[0].shape[1:], np.uint8)
            yb = np.empty((self.batch,) + self.ys[0].shape[1:], np.uint8)
            wb = np.empty((self.batch,) + self.ys[0].shape[1:], np.uint8) if self.ws else None
            for k, s in enumerate(sets):
                j = np.random.randint(self.sizes[s])
                xb[k] = self.xs[s][j]
                yb[k] = self.ys[s][j]
                if self.ws:
                    wb[k] = self.ws[s][j]
            if not cuda:  # MPS / CPU: the main thread copies (MPS is not thread-safe)
                self.q.put((torch.from_numpy(xb), torch.from_numpy(yb), None if wb is None else torch.from_numpy(wb)))
                continue
            assert wb is None, "--size-weight-ref is only wired up for MPS / CPU"
            with torch.cuda.stream(stream):
                xg = torch.from_numpy(xb).pin_memory().to(self.device, non_blocking=True)
                yg = torch.from_numpy(yb).pin_memory().to(self.device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(stream)
            self.q.put((xg, yg, ev))

    def next(self):
        xg, yg, ev = self.q.get()
        if not isinstance(ev, torch.cuda.Event):  # MPS / CPU: ev is the weight batch (or None)
            return xg.to(self.device), yg.to(self.device), None if ev is None else ev.to(self.device)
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


def augment(xb, yb, a, wb=None):
    """uint8 NHWC frames + uint8 labels (+ optional uint8 x16 pixel weights) -> normalised NCHW
    crops, soft targets, valid mask, pixel weights (None without wb)."""
    B = xb.shape[0]
    dev = xb.device
    x = xb.permute(0, 3, 1, 2).float() / 255.0
    cover = (yb.float() / 250.0).clamp(max=1.0)[:, None]
    valid = (yb != 255).float()[:, None]
    wt = None if wb is None else wb.float()[:, None] / 16.0
    s = math.exp(random.uniform(math.log(a.scale_min), math.log(a.scale_max)))
    if abs(s - 1) > 0.02:
        size = (max(8, round(x.shape[2] * s)), max(8, round(x.shape[3] * s)))
        x = F.interpolate(x, size=size, mode="bilinear", antialias=s < 1, align_corners=False)
        cover = F.interpolate(cover, size=size, mode="bilinear", antialias=s < 1, align_corners=False)
        valid = (F.interpolate(valid, size=size, mode="bilinear", antialias=s < 1, align_corners=False) > 0.99).float()
        if wt is not None:
            wt = F.interpolate(wt, size=size, mode="nearest")
    H, W = x.shape[2:]
    # pad to at least the crop size: grey input, ignored label
    ph, pw = max(0, CROP_H - H), max(0, CROP_W - W)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), value=0.5)
        cover = F.pad(cover, (0, pw, 0, ph), value=0.0)
        valid = F.pad(valid, (0, pw, 0, ph), value=0.0)
        if wt is not None:
            wt = F.pad(wt, (0, pw, 0, ph), value=1.0)
        H, W = x.shape[2:]
    xs, cs, vs, ws = [], [], [], []
    for k in range(B):
        oy, ox = random.randint(0, H - CROP_H), random.randint(0, W - CROP_W)
        xs.append(x[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
        cs.append(cover[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
        vs.append(valid[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
        if wt is not None:
            ws.append(wt[k, :, oy : oy + CROP_H, ox : ox + CROP_W])
    x, cover, valid = torch.stack(xs), torch.stack(cs), torch.stack(vs)
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    cover = torch.where(flip[:, None, None, None], cover.flip(-1), cover)
    valid = torch.where(flip[:, None, None, None], valid.flip(-1), valid)
    if wt is not None:
        wt = torch.stack(ws)
        wt = torch.where(flip[:, None, None, None], wt.flip(-1), wt)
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
    return x, cover, valid, wt


def loss_fn(logits, cover, valid, pos_weight, alpha=0.3, beta=0.7, tw=1.0, wt=None):
    """bce + tw * tversky. wt (optional per-pixel weight, 1 on background) scales BCE and the
    TP / FN mass of each branding pixel; FP stays unweighted."""
    n = valid.sum().clamp(min=1)
    w = valid if wt is None else valid * wt
    bce = (F.binary_cross_entropy_with_logits(logits, cover, pos_weight=pos_weight, reduction="none") * w).sum() / n
    p = torch.sigmoid(logits) * valid
    t = cover * valid
    tw_t = t if wt is None else t * wt
    tp = (p * tw_t).sum()
    fp = (p * (1 - t)).sum()
    fn = ((1 - p) * tw_t).sum()
    tversky = 1 - (tp + 1) / (tp + alpha * fp + beta * fn + 1)
    return bce + tw * tversky, bce.detach(), tversky.detach()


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
                    help="> 0: weight branding pixels by clip(sqrt(REF / instance area px), 1, --size-weight-max)")
    ap.add_argument("--size-weight-max", type=float, default=8.0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = a.device
    cuda = device.startswith("cuda")
    log(f"device {torch.cuda.get_device_name(0) if cuda else device}; args {vars(a)}")
    xs, ys, wts = [], [], []
    for n in a.train:
        x, y, i, _ = load_pack(a.packs, n, inst=a.size_weight_ref > 0)
        xs.append(x)
        ys.append(y)
        if i is not None:
            wts.append(size_weights(y, i, a.size_weight_ref, a.size_weight_max))
            del i
            log(f"{n}: size weights (ref {a.size_weight_ref:.0f} px, max {a.size_weight_max:g}), mean on branding "
                f"{wts[-1][(ys[-1] > 0) & (ys[-1] != 255)].mean() / 16:.2f}")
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
    batches = Batches(xs, ys, a.batch, device, weights=a.train_weights, ws=wts or None)
    util = GpuUtil()
    util.thread.start()
    best = None
    history = []
    t0 = time.time()
    for ep in range(a.epochs):
        te = time.time()
        sums = np.zeros(3)
        for _ in range(a.steps_per_epoch):
            xb, yb, wb = batches.next()
            x, cover, valid, wt = augment(xb, yb, a, wb)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=cuda):
                logits = model(x)
            loss, bce, tv = loss_fn(logits.float(), cover, valid, pos_weight, a.alpha, a.beta, a.tversky_weight, wt)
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
