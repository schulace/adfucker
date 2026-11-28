"""Branding-region proposal model: which coarse cells of a frame might contain a logo.

A tiny fully convolutional net looks at the frame downscaled by `--factor` (relative to
2560x1440) and scores every `--cell` x `--cell` block of the native frame. Cells it rejects
are skipped by the (expensive) logo matcher. Trained on `brandmask synth` clips: positives
are library-logo silhouettes (gt_sil) plus distractor-logo boxes (labels.jsonl), because the
model should propose anything that looks like branding; the matcher decides which brand.

With `--cues`, the input also has three logo-cue planes (flat-pixel fraction, sharp-step
fraction, chroma of flat pixels; crates/gpu/src/shaders/logo_cues.wgsl), read from the
clip/cues/*.png maps that `brandmask cue-maps` writes with the same GPU kernel inference uses.

Inference does not use Python: `--out` is a JSON weight file that the WGSL kernels in
crates/gpu/src/proposal.rs run.

Run via scripts/train_proposal.sh (uv environment with CUDA).
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

NATIVE_W, NATIVE_H = 2560, 1440
CACHE_VERSION = 3


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def grid_dims(cell):
    return math.ceil(NATIVE_W / cell), math.ceil(NATIVE_H / cell)


def frame_paths(root):
    """(frame png, gt_sil png, gt_inst png, distractor boxes) for every frame under root."""
    out = []
    for clip in sorted(Path(root).glob("clip_*")):
        if not (clip / "DONE").exists():
            continue
        labels = {}
        for line in (clip / "labels.jsonl").read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                labels[d["frame"]] = d.get("distractors", [])
        for f in sorted((clip / "frames").glob("*.png")):
            idx = int(f.stem)
            out.append((f, clip / "gt_sil" / f.name, clip / "gt_inst" / f.name, labels.get(idx, [])))
    return out


def prepare(item, factor, cell, blur, cues):
    """Model input (3 or 6 x H x W uint8), cell targets (gh x gw float), per-instance cell pixel counts."""
    fpath, sil_path, inst_path, distractors = item
    img = Image.open(fpath).convert("RGB")
    s = NATIVE_W / img.width  # native px per stored px
    iw, ih = round(NATIVE_W / factor), round(NATIVE_H / factor)
    small = img.resize((iw, ih), Image.BOX)
    if blur > 0:
        small = small.filter(ImageFilter.GaussianBlur(blur))
    x = np.asarray(small, dtype=np.uint8).transpose(2, 0, 1).copy()
    if cues:
        cpath = fpath.parent.parent / "cues" / fpath.name
        if not cpath.exists():
            sys.exit(f"no cue map {cpath} (run brandmask cue-maps)")
        c = np.asarray(Image.open(cpath).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
        if c.shape[1:] != x.shape[1:]:
            sys.exit(f"{cpath}: cue map {c.shape[1:]} vs input {x.shape[1:]}")
        x = np.concatenate([x, c])

    gw, gh = grid_dims(cell)
    sil = np.asarray(Image.open(sil_path).convert("L")) > 0
    inst = np.asarray(Image.open(inst_path).convert("L"))
    pos = sil.copy()
    for (x0, y0, x1, y1) in distractors:  # boxes in stored-frame px, like the masks
        a, b = int(max(0, x0)), int(max(0, y0))
        c, d = int(min(pos.shape[1], math.ceil(x1))), int(min(pos.shape[0], math.ceil(y1)))
        pos[b:d, a:c] = True
    # Cell index of every stored pixel.
    ys, xs = np.mgrid[0 : pos.shape[0], 0 : pos.shape[1]]
    cells = (np.minimum((ys * s / cell).astype(np.int64), gh - 1) * gw + np.minimum((xs * s / cell).astype(np.int64), gw - 1)).ravel()
    per_cell = np.bincount(cells, minlength=gw * gh).astype(np.float32)
    cover = np.bincount(cells, weights=pos.ravel().astype(np.float32), minlength=gw * gh) / np.maximum(per_cell, 1)
    target = cover.reshape(gh, gw).astype(np.float32)
    instances = []
    for k in np.unique(inst):
        if k == 0:
            continue
        sel = inst.ravel() == k
        c, n = np.unique(cells[sel], return_counts=True)
        instances.append((c.astype(np.int32), n.astype(np.int32), float(math.sqrt(n.sum()) * s)))
    return x, target, instances


def _prepare_args(a):
    return prepare(*a)


class GpuUtil:
    """Samples nvidia-smi GPU utilisation every 0.5 s in the background (training should keep
    the GPU busy; this shows whether it does)."""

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
        """Mean and count of the samples since the last call."""
        s, self.samples = self.samples, []
        return (sum(s) / len(s), len(s)) if s else (float("nan"), 0)


def load_split(roots, factor, cell, blur, cues, cache_dir, name):
    cache = Path(cache_dir) / f"{name}_f{factor}_c{cell}_b{blur}{'_cues' if cues else ''}_v{CACHE_VERSION}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        log(f"{name}: {len(z['x'])} frames from cache {cache}")
        return z["x"], z["t"], list(z["inst"])
    items = [it for r in roots for it in frame_paths(r)]
    log(f"{name}: preparing {len(items)} frames from {roots} ({os.cpu_count()} processes)")
    xs, ts, insts = [], [], []
    with Pool(os.cpu_count()) as pool:
        for i, (x, t, inst) in enumerate(pool.imap(_prepare_args, [(it, factor, cell, blur, cues) for it in items], chunksize=8)):
            xs.append(x)
            ts.append(t)
            insts.append(inst)
            if (i + 1) % 400 == 0:
                log(f"  {i + 1}/{len(items)}")
    x, t = np.stack(xs), np.stack(ts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    inst_arr = np.empty(len(insts), dtype=object)
    inst_arr[:] = insts
    np.savez(cache, x=x, t=t, inst=inst_arr)
    return x, t, insts


def layer_plan(factor, cell, cin=3):
    """(cin, cout, k, stride, dilation) per conv; ReLU after all but the last."""
    downs = int(round(math.log2(cell / factor)))
    if 2**downs * factor != cell or downs < 0:
        sys.exit(f"cell {cell} must be factor {factor} times a power of two")
    plan = [(cin, 16, 3, 1, 1)]
    widths = [24, 32, 48, 48, 48]
    c = 16
    for i in range(downs):
        plan.append((c, widths[i], 3, 2, 1))
        c = widths[i]
    plan += [(c, 48, 3, 1, 2), (48, 48, 3, 1, 4), (48, 1, 1, 1, 1)]
    return plan


class Proposal(nn.Module):
    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        self.convs = nn.ModuleList(nn.Conv2d(ci, co, k, s, padding=d * (k // 2), dilation=d) for ci, co, k, s, d in plan)

    def forward(self, x):
        x = x / 255.0 - 0.5
        for i, c in enumerate(self.convs):
            x = c(x)
            if i + 1 < len(self.convs):
                x = F.relu(x)
        return x[:, 0]


def augment(x):
    """Random flip + brightness/contrast jitter on a uint8 batch (on device). Jitter only
    touches the RGB planes; the cue planes are flip-invariant measurements."""
    x = x.float()
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x[flip] = x[flip].flip(-1)
    gain = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    bias = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(-25, 25)
    x[:, :3] = (x[:, :3] * gain + bias).clamp(0, 255)
    return x, flip


SIZE_BINS = ((0, 40), (40, 80), (80, 200), (200, 1e9))


def recall_at_budgets(model, x, insts, gw, gh, device, budgets=(0.03, 0.05, 0.1, 0.2, 0.3)):
    """Instance recall (>= 90% of its visible px in proposed cells, proposals dilated by one
    cell) when the threshold is set so that proposals cover each area budget on average.
    Rows: (budget, area, recall, instances, recall per SIZE_BINS of sqrt(visible native px))."""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            probs.append(torch.sigmoid(model(torch.from_numpy(x[i : i + 64]).to(device).float())).cpu())
    p = torch.cat(probs)[:, :gh, :gw]
    dil = F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]
    flat = dil.reshape(len(p), -1).numpy()
    rows = []
    for budget in budgets:
        thr = np.quantile(flat, 1 - budget)
        hit = tot = 0
        bins = [[0, 0] for _ in SIZE_BINS]
        for f, inst in enumerate(insts):
            on = flat[f] >= thr
            for cells, counts, size in inst:
                ok = counts[on[cells]].sum() >= 0.9 * counts.sum()
                tot += 1
                hit += ok
                for b, (lo, hi) in zip(bins, SIZE_BINS):
                    if lo <= size < hi:
                        b[0] += ok
                        b[1] += 1
        rows.append((budget, float((flat >= thr).mean()), hit / max(tot, 1), tot, [h / n if n else float("nan") for h, n in bins]))
    model.train()
    return rows


def selftest_input(c, h, w):
    """Deterministic uint8 test image (CHW), regenerated by the Rust loader to check that the
    WGSL kernels reproduce PyTorch: value = (i * 2654435761 >> 13) & 255 over the flat index."""
    i = np.arange(c * h * w, dtype=np.uint64)
    return (((i * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(13) & np.uint64(255)).astype(np.float32).reshape(1, c, h, w)


def selftest_logits(model, iw, ih):
    """Reference logits in exact fp32 on the CPU (CUDA convs default to TF32, ~1e-3 error)."""
    cpu = Proposal(model.plan)
    cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    cpu.eval()
    with torch.no_grad():
        return cpu(torch.from_numpy(selftest_input(model.plan[0][0], ih, iw)))[0].reshape(-1).tolist()


def reexport(path):
    """Recompute the selftest of an exported weight file (fixes files written before the CPU
    reference)."""
    doc = json.loads(Path(path).read_text())
    plan = [(l["cin"], l["cout"], l["k"], l["stride"], l["dilation"]) for l in doc["layers"]]
    model = Proposal(plan)
    with torch.no_grad():
        for conv, l in zip(model.convs, doc["layers"]):
            conv.weight.copy_(torch.tensor(l["weight"]).reshape(conv.weight.shape))
            conv.bias.copy_(torch.tensor(l["bias"]))
    doc["selftest_logits"] = selftest_logits(model, doc["input_w"], doc["input_h"])
    Path(path).write_text(json.dumps(doc))
    log(f"re-exported {path}")


def export(model, path, factor, cell, blur, plan, gw, gh, metrics):
    iw, ih = round(NATIVE_W / factor), round(NATIVE_H / factor)
    expect = selftest_logits(model, iw, ih)
    layers = []
    for (ci, co, k, s, d), conv in zip(plan, model.convs):
        layers.append({
            "cin": ci, "cout": co, "k": k, "stride": s, "dilation": d, "pad": d * (k // 2),
            "relu": conv is not model.convs[-1],
            "weight": conv.weight.detach().cpu().reshape(-1).tolist(),  # [cout][cin][k][k]
            "bias": conv.bias.detach().cpu().tolist(),
        })
    doc = {
        "kind": "brandmask-proposal", "version": 1, "factor": factor, "cell": cell, "blur": blur,
        "cues": plan[0][0] == 6,
        "input_w": iw, "input_h": ih, "grid_w": gw, "grid_h": gh,
        "input_scale": 1 / 255.0, "input_shift": -0.5, "layers": layers, "val": metrics,
        "selftest_logits": expect,
    }
    Path(path).write_text(json.dumps(doc))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--reexport":
        return reexport(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--factor", type=int, default=8)
    ap.add_argument("--cell", type=int, default=64)
    ap.add_argument("--blur", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cues", action="store_true", help="add the logo-cue planes (clip/cues/*.png)")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {device}{' ' + torch.cuda.get_device_name(0) if device == 'cuda' else ''}; factor {a.factor}, cell {a.cell}, blur {a.blur}")
    gw, gh = grid_dims(a.cell)
    xtr, ttr, _ = load_split(a.train, a.factor, a.cell, a.blur, a.cues, a.cache, "train")
    xva, tva, iva = load_split(a.val, a.factor, a.cell, a.blur, a.cues, a.cache, "val")
    plan = layer_plan(a.factor, a.cell, 6 if a.cues else 3)
    model = Proposal(plan).to(device)
    log(f"model: {sum(p.numel() for p in model.parameters())} parameters, layers {plan}")

    xt = torch.from_numpy(xtr).to(device)
    tt = (torch.from_numpy(ttr).to(device) >= 0.02).float()
    pos_frac = tt.mean().item()
    pos_weight = torch.tensor((1 - pos_frac) / max(pos_frac, 1e-6), device=device).clamp(max=20.0)
    log(f"train {len(xt)} frames, {pos_frac:.2%} positive cells, pos_weight {pos_weight.item():.1f}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * math.ceil(len(xt) / a.batch))
    best = None
    util = GpuUtil()
    util.thread.start()
    t_train = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(xt), device=device)
        tot = 0.0
        for i in range(0, len(xt), a.batch):
            idx = perm[i : i + a.batch]
            xb, flip = augment(xt[idx])
            tb = tt[idx].clone()
            tb[flip] = tb[flip].flip(-1)
            logits = model(xb)[:, :gh, :gw]
            loss = F.binary_cross_entropy_with_logits(logits, tb, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
            rows = recall_at_budgets(model, xva, iva, gw, gh, device)
            r10 = dict((b, r) for b, _, r, _, _ in rows)[0.1]
            u, n = util.take()
            log(f"epoch {ep + 1}/{a.epochs} loss {tot / len(xt):.4f} val recall @10% area {r10:.1%}; GPU util {u:.0f}% ({n} samples)")
            if best is None or r10 >= best[0]:
                best = (r10, rows)
                export(model, a.out, a.factor, a.cell, a.blur, plan, gw, gh, [{"area_budget": b, "area": ar, "recall": r, "instances": n, "recall_by_size": dict(zip([f"{lo}-{hi}" for lo, hi in SIZE_BINS], bs))} for b, ar, r, n, bs in rows])
        else:
            log(f"epoch {ep + 1}/{a.epochs} loss {tot / len(xt):.4f}")
    util.stop.set()
    log(f"training {time.time() - t_train:.0f} s; best val recall @10% area {best[0]:.1%}; weights -> {a.out}")
    log("val instance recall by proposal area (proposals dilated by one cell); by size: <40 / 40-80 / 80-200 / >=200 px:")
    for b, ar, r, n, bs in best[1]:
        log(f"  budget {b:>4.0%}  area {ar:5.1%}  recall {r:6.1%}  ({n} instances)  by size " + " / ".join(f"{v:5.1%}" for v in bs))


if __name__ == "__main__":
    main()
