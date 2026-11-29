"""Crop router for the mixture-of-experts classifier (reports/moe_plan.md "a second router",
reports/moe_format.md "Crop router"): a small CNN that picks the expert from the classifier's own input, the
48 px deskewed crop, instead of the segmenter's expert channels.

Model: a StudentNet trunk (cls_common, today's student format: conv-BN / residual add / GAP / linear, then L2
normalisation) and a linear head to N logits on the L2-normalised embedding; route r = softmax(logits). Sizes
(--models SIZE:LOSS ...):
  r12  stem 12, widths 16-32-64,  embedding 64      r16  stem 16, widths 24-48-96, embedding 64
  r24  stem 24, widths 32-64-128, embedding 64
  s32  stem 32, widths 48-96-192, embedding 128 (= today's student s_plain: the upper bound)
LOSS: ce = cross-entropy on the brand's group (positives only); kd = ce + --kd * T^2 KL to the oracle (the stand-in
classifier's brand posterior at temperature T, brand columns renormalised, summed per group: soft targets for
confusable brands), and the crops that need no route (unknown branding, not branding) get the oracle's group
distribution too, at --neg-weight (see "Negatives").

All models of the grid --models x --ns train in ONE process on the SAME batches: the store is built once, and each
batch is augmented once and seen by the oracle once (the expensive parts), then every model takes its own step.
This is also the fairest comparison: every N and size sees exactly the same crops in the same order.

Data (as ml/train_expert.py, whose loader is reused: train_expert.load_data): packs (default r2), optional rendered
view sets, real flow crops (train split; real crops x --real-weight); spend ^ alpha weights on positives. Order of
the per-crop views as the experts: augment_strong on the upright crop -> rotate_views deskew (random rotation, then
levelled by the crop's gradient skew, as at run time) -> student degradation to 48 px (train_student.student_view:
48 / 32 / 24 / 16 px, blur / JPEG, back up to 48). The oracle sees that same 48 px view.

Negatives (unknown branding, not branding): no expert is "right" for them (every expert rejects them), so a hard
target would be noise. A uniform target is the wrong soft target: it would push r_top below tau on every negative,
and most kept regions at run time are negatives, so the second expert would run on nearly all of them (cost). The
oracle's group distribution sends a look-alike (red can, swoosh-like shape) to the expert of the brand it resembles,
the one best placed to reject it, and stays confident where the oracle is. So: --neg teacher (default for kd models,
weight --neg-weight); ce models ignore negatives (their route there is whatever the net extrapolates).

Evaluation (--eval), on the held-out real ads (val_videos.txt + crc32 % 10 == 0: the split of train_router.py,
train_joint.py and the real crop export), logos of grouped brands (all 133 classifier brands are in a group):
  clean: the hand-masked crops (cls_export_flow, splits 1 + 2, offset 0), deskewed and area-downscaled to 48 px
         as at run time; < 80 px: sqrt(shape px) x 4 < 80 (the logo size at 2560 wide, as real_ads.labels);
  regions: the crops the runtime classifies: the shipped segmenter (closed_hr_kd seg_only.pt), regions at >= 0.3,
         top-8 by peak (>= 4 px), a logo's owner region (>= 50 % of the logo, as train_router.routing), cropped
         as run2 / train_joint.evaluate (square 1.2 x box, deskewed by the frame's gradients, sampled from the
         1280x720 frame at 4x and area-averaged to 48 px; the 640x360 frame at 2x where no 1280x720 copy exists).
         Built once (--build-regions) into OUT/regions.npz, independent of N.
  top-1 / top-2 = the logo's group is the router's first / one of its two best experts; 2nd = share of crops with
  r_top < tau (--tau 0.6: the second expert also runs), over the grouped logos and over all kept regions;
  "oracle" = the stand-in classifier itself used as a router (its group-summed brand posterior).
Final models only (no epoch selection on the held-out ads).

Checkpoints: OUT/resume_<models>.pt (all models, optimisers, generator, position in the epoch; atomic with .bak) every
--ckpt-steps steps and at every epoch end; a rerun of the same command resumes. Final: OUT/models/<tag>.pt.

Usage:
  python ml/train_crop_router.py --out-dir RUN --models r16:kd r24:kd s32:kd --ns 2 4 8 16 32 [--epochs E]
  python ml/train_crop_router.py --out-dir RUN --build-regions        (GPU; once)
  python ml/train_crop_router.py --out-dir RUN --eval                 (every OUT/models/*.pt, + the oracle per N)
  python ml/train_crop_router.py --out-dir RUN --table OUT.md [--seg-table data/runs/router_sweep/table.md]
  python ml/train_crop_router.py --export RUN/models/TAG.pt --export-out DIR/classifier/router
"""
import argparse
import gc
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from dash import emit  # noqa: E402
from cls_common import (KIND_POS, MEAN, STD, GpuUtil, Hierarchy, Labels, StudentNet, augment_strong, crop_skew,  # noqa: E402
                        log, normalise, rotate_crops, rotate_views, to_float)
from moe_common import load_classifier, load_groups  # noqa: E402

SIZES = {
    "r12": dict(stem=12, widths=(16, 32, 64), dim=64),
    "r16": dict(stem=16, widths=(24, 48, 96), dim=64),
    "r24": dict(stem=24, widths=(32, 64, 128), dim=64),
    "s32": dict(stem=32, widths=(48, 96, 192), dim=128),
}
ORACLE = "data/runs/closed_hr_kd/ckpt.pt"  # the shipped classifier (closed loop), the stand-in groups' teacher
SEG = "data/runs/closed_hr_kd/seg_only.pt"  # the shipped segmenter


class CropRouter(nn.Module):
    """StudentNet trunk -> L2-normalised embedding -> linear head to n logits."""

    def __init__(self, size, n):
        super().__init__()
        c = SIZES[size]
        self.size, self.n = size, n
        self.net = StudentNet(c["dim"], "plain", stem=c["stem"], widths=c["widths"])
        self.head = nn.Linear(c["dim"], n)
        nn.init.normal_(self.head.weight, std=1.0)
        nn.init.zeros_(self.head.bias)

    def embed(self, x):
        return F.normalize(self.net(x).float(), dim=1)

    def forward(self, x):
        return self.head(self.embed(x))


def macs(model, n_in=48):
    """Multiply-accumulates of one 48 px crop (convs and linears)."""
    tot = [0]

    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            tot[0] += o.numel() // o.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            tot[0] += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, n_in, n_in, device=next(model.parameters()).device))
    model.train(was)
    for h in hs:
        h.remove()
    return tot[0]


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def tag_of(size, loss, n):
    return f"{size}_{loss}_n{n}"


def group_matrix(gob, n, dev):
    G = torch.zeros(len(gob), n, device=dev)
    G[torch.arange(len(gob)), torch.as_tensor(gob)] = 1
    return G


@torch.no_grad()
def oracle_group_logp(oracle, hier, xs, Gs, T):
    """log of the oracle's group posteriors at temperature T, one [B, N] per group matrix in Gs (brand columns
    only, renormalised). xs: normalised 48 px views."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        e = oracle.embed(xs)
    _, _, lb = hier.levels(oracle.proto_logits(e.float()))
    pb = torch.softmax(lb[:, :hier.nb].float() / T, 1)
    return [torch.log((pb @ G).clamp_min(1e-8)) for G in Gs]


# ---------------------------------------------------------------- training

def save_atomic(obj, path):
    path = Path(path)
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    if path.exists():
        shutil.copyfile(path, str(path) + ".bak")
    os.replace(tmp, path)


@torch.no_grad()
def deskew48(crops_u8):
    """128 px crops (uint8 [B,S,S,3], GPU) -> deskewed, area-downscaled, normalised [B,3,48,48] (as
    moe_common.brand_logits: the run-time deskew of a crop)."""
    f = to_float(crops_u8)
    f = rotate_crops(f, crop_skew(f))
    f = (f * 255).round().clamp(0, 255) / 255  # the u8 round trip of brand_logits
    return normalise(F.interpolate(f, size=(48, 48), mode="area"))


def train(a):
    import train_expert
    from train_student import build_split_store, build_store, student_view

    dev = torch.device("cuda")
    out = Path(a.out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    labels = Labels(a.library, a.spend)
    specs = [m.split(":") for m in a.models]
    assert all(s in SIZES and l in ("ce", "kd") for s, l in specs), a.models
    grid = [(s, l, n) for s, l in specs for n in a.ns]
    todo = [g for g in grid if not (out / "models" / f"{tag_of(*g)}.pt").exists()]
    log(f"grid {len(grid)} models, to train {len(todo)}: {[tag_of(*g) for g in todo]}")
    if not todo:
        return
    groups = {n: load_groups(Path(a.groups_dir) / f"groups_{n}.json", labels)[1] for n in a.ns}
    use_oracle = any(l == "kd" for _, l, _ in todo)

    # data: train_expert's loader (packs, views, real flow crops; per-row kind / brand / real / w / keep)
    la = argparse.Namespace(pack=a.pack, extra_views=a.extra_views, real=a.real, val_views="", alpha=a.alpha,
                            seg_ambig=0.25, seg_min_frac=0.1, kd_seg_neg=0.0, real_weight=a.real_weight, kd_real=1.0)
    crops_list, rows, val_sets = train_expert.load_data(la, labels, dev)
    t0 = time.time()
    store = build_split_store(crops_list, a.store, dev, a.store_gpu_gb) if a.store_gpu_gb > 0 else build_store(crops_list, a.store, dev)
    del crops_list
    gc.collect()
    log(f"store {store.numel() / 1e9:.2f} GB at {a.store} px ({time.time() - t0:.0f} s)")
    kind, brand, keep = rows["kind"], rows["brand"], rows["keep"]
    pos = (kind == KIND_POS) & (brand >= 0) & keep
    neg = np.isin(kind, [1, 2, 3]) & keep
    brand_t = torch.from_numpy(np.where(pos, brand, -1)).to(dev)
    w_t = torch.from_numpy(rows["w"]).float().to(dev)
    pos_idx = torch.from_numpy(np.nonzero(pos)[0]).to(dev)
    neg_idx = torch.from_numpy(np.nonzero(neg)[0]).to(dev)
    n_neg = int(round(a.neg_frac * len(neg_idx))) if use_oracle else 0
    n_epoch = len(pos_idx) + n_neg
    steps_per_epoch = math.ceil(n_epoch / a.batch)
    total = steps_per_epoch * a.epochs
    log(f"per epoch {len(pos_idx)} positives + {n_neg} of {len(neg_idx)} negatives; {steps_per_epoch} steps/epoch, {total} steps")
    vr = val_sets["real"]
    v_rows = vr["rows"]
    v_pos = torch.from_numpy((v_rows["kind"] == KIND_POS) & (v_rows["brand"] >= 0)).to(dev)
    v_x = deskew48(vr["crops"][v_pos])
    v_brand = torch.from_numpy(v_rows["brand"]).to(dev)[v_pos]

    oracle = hier = None
    if use_oracle:
        oracle, oinfo = load_classifier(a.oracle, dev)
        for p in oracle.parameters():
            p.requires_grad_(False)
        hier = Hierarchy(labels, dev)
        log(f"oracle {a.oracle} ({oinfo['kind']}, {oinfo['arch']}, input {oinfo['input']}, rot {oinfo['rot']})")
    Gs = {n: group_matrix(groups[n], n, dev) for n in a.ns}
    gob_t = {n: torch.as_tensor(groups[n], device=dev) for n in a.ns}

    torch.manual_seed(a.seed)
    models, opts = {}, {}
    for s, l, n in todo:
        t = tag_of(s, l, n)
        m = CropRouter(s, n).to(dev).to(memory_format=torch.channels_last)
        decay = [p for nm, p in m.named_parameters() if p.ndim > 1 and not nm.startswith("head.")]
        rest = [p for nm, p in m.named_parameters() if not (p.ndim > 1 and not nm.startswith("head."))]
        models[t] = (m, s, l, n)
        opts[t] = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr)
        log(f"{t}: {n_params(m) / 1e6:.3f} M params, {macs(m) / 1e6:.1f} M MACs")
    warm = min(steps_per_epoch, max(1, total // 10))
    sizes = [int(x.split(":")[0]) for x in a.sizes.split(",")]
    probs = torch.tensor([float(x.split(":")[1]) for x in a.sizes.split(",")], device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)
    step, ep0, pos0, order, hist = 0, 0, 0, None, {t: [] for t in models}
    resume = out / f"resume_{'+'.join(a.models).replace(':', '-')}.pt"  # one per --models grid (the sweep runs one per size)
    if resume.exists():
        r = torch.load(resume, map_location=dev, weights_only=False)
        assert sorted(r["models"]) == sorted(models), f"{resume} holds {sorted(r['models'])}, the grid is {sorted(models)}"
        for t, (m, *_) in models.items():
            m.load_state_dict(r["models"][t])
            opts[t].load_state_dict(r["opts"][t])
        g.set_state(r["g"].cpu())  # map_location put it on the GPU; generator states are CPU ByteTensors
        step, ep0, pos0, order, hist = r["step"], r["epoch"], r["pos"], r["order"], r["hist"]
        log(f"resumed from {resume}: epoch {ep0 + 1}, position {pos0}, step {step}")

    def save_resume(ep, p, order):
        save_atomic({"models": {t: m.state_dict() for t, (m, *_) in models.items()}, "opts": {t: o.state_dict() for t, o in opts.items()},
                     "g": g.get_state(), "step": step, "epoch": ep, "pos": p, "order": order, "hist": hist, "args": vars(a)}, resume)

    gpu = GpuUtil()
    T = a.T
    done = step >= total or (a.max_steps and step >= a.max_steps)
    for ep in range(ep0, a.epochs):
        if done:
            break
        t0 = time.time()
        if order is None:
            ids = torch.cat([pos_idx, neg_idx[torch.randperm(len(neg_idx), device=dev, generator=g)[:n_neg]]])
            order = ids[torch.randperm(len(ids), device=dev, generator=g)]
            pos0 = 0
        sums = {t: torch.zeros(2, device=dev) for t in models}
        cnt, t_aug, t_models, n_steps = 0, 0.0, 0.0, 0
        for i in range(pos0, len(order), a.batch):
            ts = time.time()
            idx = order[i:i + a.batch]
            f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            with torch.no_grad():
                x = augment_strong(to_float(store[idx]), g)
                xr = rotate_views(x, "deskew", g)
                xs = student_view(xr, 48, g, sizes, probs).contiguous(memory_format=torch.channels_last)
                b = brand_t[idx]
                is_pos = b >= 0
                w = w_t[idx]
                lt = oracle_group_logp(oracle, hier, xs, [Gs[n] for n in a.ns], T) if oracle is not None else None
                lt = dict(zip(a.ns, lt)) if lt is not None else None
            if a.time_steps:
                torch.cuda.synchronize()
            tm = time.time()
            for t, (m, s, l, n) in models.items():
                for pg in opts[t].param_groups:
                    pg["lr"] = a.lr * f
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = m(xs).float()
                tgt = gob_t[n][b.clamp_min(0)]
                ce = F.cross_entropy(z, tgt, reduction="none")
                wp = w * is_pos
                loss = (ce * wp).sum() / wp.sum().clamp_min(1e-6)
                if l == "kd":
                    kl = F.kl_div(F.log_softmax(z / T, 1), lt[n], log_target=True, reduction="none").sum(1) * T * T
                    wk = torch.where(is_pos, w * a.kd, torch.full_like(w, a.neg_weight))
                    loss = loss + (kl * wk).sum() / wp.sum().clamp_min(1e-6)
                opts[t].zero_grad(set_to_none=True)
                loss.backward()
                opts[t].step()
                sums[t] += torch.stack([loss.detach(), ((z.argmax(1) == tgt) & is_pos).float().sum()])
            if a.time_steps:
                torch.cuda.synchronize()
            cnt += int(is_pos.sum())
            step += 1
            t_aug += tm - ts
            t_models += time.time() - tm
            n_steps += 1
            if step % 50 == 0:
                emit(step=step, step_total=total, aug_ms=1000 * t_aug / n_steps, models_ms=1000 * t_models / n_steps)
            if a.max_steps and step >= a.max_steps:
                done = True
                save_resume(ep, i + a.batch, order)
                break
            if step % a.ckpt_steps == 0 and i + a.batch < len(order):
                save_resume(ep, i + a.batch, order)
        torch.cuda.synchronize()
        util, _ = gpu.take()
        el = time.time() - t0
        rec_all = {}
        for t, (m, s, l, n) in models.items():
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                zv = m(v_x).float()
            m.train()
            gt = gob_t[n][v_brand]
            o = zv.argsort(1, descending=True)
            rec = {"epoch": ep + 1, "loss": (sums[t][0] / max(n_steps, 1)).item(), "train_top1": (sums[t][1] / max(cnt, 1)).item(),
                   "val_top1": (o[:, 0] == gt).float().mean().item(), "val_top2": (o[:, :2] == gt[:, None]).any(1).float().mean().item()}
            hist[t].append(rec)
            rec_all.update({f"{t}_{k}": v for k, v in rec.items() if k != "epoch"})
        emit(epoch=ep + 1, epoch_total=a.epochs, step=step, step_total=total, gpu_util=util, epoch_s=el,
             step_ms=1000 * el / max(n_steps, 1), aug_ms=1000 * t_aug / max(n_steps, 1), models_ms=1000 * t_models / max(n_steps, 1), **rec_all)
        order = None
        if not done:
            save_resume(ep + 1, 0, None)
    finished = step >= total
    for t, (m, s, l, n) in models.items():
        ck = {"kind": "crop_router", "size": s, "loss": l, "n": n, "net_cfg": m.net.cfg, "groups": str(Path(a.groups_dir) / f"groups_{n}.json"),
              "groups_json": json.load(open(Path(a.groups_dir) / f"groups_{n}.json")), "state": m.state_dict(), "history": hist[t],
              "steps": step, "steps_total": total, "finished": finished, "params": n_params(m), "macs": macs(m), "args": vars(a)}
        if finished:
            save_atomic(ck, out / "models" / f"{t}.pt")
        else:  # a smoke run (--max-steps): a partial model next to the resume file, never taken for a finished one
            save_atomic(ck, out / "models" / f"{t}.partial.pt")
    if finished:
        resume.unlink(missing_ok=True)
        Path(str(resume) + ".bak").unlink(missing_ok=True)
    log(f"{'done' if finished else 'stopped'} at step {step}/{total}")


def load_router(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CropRouter(ck["size"], ck["n"])
    m.load_state_dict(ck["state"])
    return m.to(dev).eval(), ck


# ---------------------------------------------------------------- evaluation sets

@torch.no_grad()
def build_regions(a):
    """OUT/regions.npz: every kept region of the shipped segmenter on the held-out ads as the runtime crops it,
    and per grouped logo its owner region (see module docs)."""
    from PIL import Image
    from scipy import ndimage

    import train_joint as tj
    import train_router as tr
    from real_ads import H, W
    from seg_model import load_segmenter

    dev = torch.device("cuda")
    root = Path(a.root)
    labels = Labels(a.library, a.spend)
    bix = {b: i for i, b in enumerate(labels.brands)}
    t0 = time.time()
    held = tr.load_held(root, bix)  # lut: logo id -> brand index (-1: not a classifier brand)
    log(f"held-out frames {len(held['x'])} ({time.time() - t0:.0f} s)")
    seg = load_segmenter(torch.load(a.seg, map_location="cpu", weights_only=False)).to(dev)
    pb, _ = tr.maps(seg, held["x"], dev)
    size = {(f, j): s for f, j, s, *_ in held["meta"]["instances"]}
    crops, reg_frame, reg_logo = [], [], []
    logo_reg, logo_brand, logo_size, logo_frame = [], [], [], []
    n_hr = 0
    for f in range(len(pb)):
        p = pb[f].astype(np.float32)
        lab, regs = tj.regions(p, a.route_thr, a.route_k)
        ids, lut = held["inst"][f], held["lut"][f]
        if not regs:  # the frame's logos count as not found
            for j in np.unique(ids[ids > 0]):
                if lut[j] >= 0 and (f, int(j)) in size:
                    logo_reg.append(-1)
                    logo_brand.append(int(lut[j]))
                    logo_size.append(size[(f, int(j))])
                    logo_frame.append(f)
            continue
        hp = root / "frames_hr" / f"{held['names'][f]}.jpg"
        if hp.exists():
            src = torch.from_numpy(np.asarray(Image.open(hp).convert("RGB")).copy()).to(dev).permute(2, 0, 1)[None].float() / 255
            sup = 4
            n_hr += 1
        else:
            src = torch.from_numpy(held["x"][f].copy()).to(dev).permute(2, 0, 1)[None].float() / 255
            sup = tj.SUPER
        boxes = [tj.square(b) for _, b in regs]
        theta = tj.skew(src.mean(1)[0], boxes, a.deskew_min)
        rgb, _ = tj.sample_crops(src, torch.zeros_like(src[:, :1]), [0] * len(boxes), boxes, theta, sup=sup)
        base = sum(len(c) for c in crops)
        crops.append((rgb * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
        rid2i = {rid: base + k for k, (rid, _) in enumerate(regs)}
        reg_frame += [f] * len(regs)
        owner = [-1] * len(regs)
        for j in np.unique(ids[ids > 0]):
            if lut[j] < 0 or (f, int(j)) not in size:
                continue
            m = ids == j
            ov = np.bincount(lab[m], minlength=lab.max() + 1)
            ov[0] = 0
            s_ = int(ov.argmax())
            ri = rid2i.get(s_, -1) if ov[s_] >= 0.5 * m.sum() else -1
            logo_reg.append(ri)
            logo_brand.append(int(lut[j]))
            logo_size.append(size[(f, int(j))])
            logo_frame.append(f)
            if ri >= 0:
                owner[ri - base] = int(lut[j])
        reg_logo += owner
    crops = np.concatenate(crops) if crops else np.zeros((0, 3, 48, 48), np.uint8)
    np.savez(Path(a.out_dir) / "regions.npz", crops=crops, reg_frame=np.array(reg_frame), reg_owner_brand=np.array(reg_logo),
             logo_region=np.array(logo_reg), logo_brand=np.array(logo_brand), logo_size=np.array(logo_size, np.float32),
             logo_frame=np.array(logo_frame), names=np.array(held["names"]),
             info=json.dumps({"seg": a.seg, "thr": a.route_thr, "k": a.route_k, "frames": len(pb), "frames_hr": n_hr,
                              "deskew_min": a.deskew_min}))
    found = np.mean(np.array(logo_reg) >= 0) if logo_reg else 0
    log(f"regions.npz: {len(crops)} regions in {len(pb)} frames ({n_hr} with a 1280x720 copy); {len(logo_reg)} classifier-brand logos, "
        f"{found:.3f} with a kept owner region")


def clean_set(a, labels, dev):
    """Held-out hand-masked crops (cls_export_flow splits 1 + 2, offset 0) of classifier brands -> (x [M,3,48,48]
    normalised, deskewed; brand [M]; size [M])."""
    from train_student import load_real

    rc, rm = load_real(a.real, labels)
    ii = np.nonzero(np.isin(rm["split"], [1, 2]) & (rm["offset"] == 0) & (rm["kind"] == KIND_POS) & (rm["brand"] >= 0))[0]
    xs = [deskew48(torch.from_numpy(np.ascontiguousarray(rc[ii[k:k + 1024]])).to(dev)) for k in range(0, len(ii), 1024)]
    return torch.cat(xs), torch.from_numpy(rm["brand"][ii]).to(dev), np.sqrt(rm["shape_px"][ii]) * 4


def route_stats(r, gt, small, tau):
    """r [M,N] route probabilities, gt [M] groups, small [M] bool -> top-1 / top-2 overall and small, 2nd share."""
    o = r.argsort(1, descending=True)
    t1 = (o[:, 0] == gt).cpu().numpy()
    t2 = (o[:, :2] == gt[:, None]).any(1).cpu().numpy() if r.shape[1] > 1 else t1
    sec = (r.max(1).values < tau).cpu().numpy()
    s = np.asarray(small, bool)
    f = lambda v, m: float(v[m].mean()) if m.any() else float("nan")
    return {"top1": f(t1, np.ones_like(s)), "top2": f(t2, np.ones_like(s)), "small_top1": f(t1, s), "small_top2": f(t2, s),
            "second": f(sec, np.ones_like(s)), "n": int(len(s)), "small_n": int(s.sum())}


@torch.no_grad()
def route_probs(fn, x, bs=2048):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])


def evaluate(a):
    dev = torch.device("cuda")
    out = Path(a.out_dir)
    labels = Labels(a.library, a.spend)
    cx, cb, csz = clean_set(a, labels, dev)
    R = np.load(out / "regions.npz")
    rx = normalise(torch.from_numpy(R["crops"]).to(dev).float() / 255)
    lr, lb, lsz = R["logo_region"], R["logo_brand"], R["logo_size"]
    found = lr >= 0
    lr_t = torch.from_numpy(lr[found]).to(dev)
    lb_t = torch.from_numpy(lb[found]).to(dev)
    log(f"eval: {len(cb)} clean crops ({int((csz < 80).sum())} < 80 px); {len(rx)} regions, {int(found.sum())} of {len(lr)} logos with an "
        f"owner region ({int((lsz[found] < 80).sum())} < 80 px)")
    (out / "eval").mkdir(exist_ok=True)

    def run(name, fn, n, gob, extra):
        g = torch.as_tensor(gob, device=dev)
        rc = route_probs(fn, cx)
        rr = route_probs(fn, rx)
        res = {"name": name, "n": n, **extra,
               "clean": route_stats(rc, g[cb], csz < 80, a.tau),
               "regions": route_stats(rr[lr_t], g[lb_t], lsz[found] < 80, a.tau),
               "regions_all_second": float((rr.max(1).values < a.tau).float().mean().item()),
               "regions_found": float(found.mean()), "tau": a.tau}
        (out / "eval" / f"{name}.json").write_text(json.dumps(res, indent=1))
        emit(model=name, clean_top1=res["clean"]["top1"], clean_top2=res["clean"]["top2"], reg_top1=res["regions"]["top1"],
             reg_top2=res["regions"]["top2"], reg_small_top1=res["regions"]["small_top1"], second=res["regions"]["second"])
        return res

    oracle, _ = load_classifier(a.oracle, dev)
    hier = Hierarchy(labels, dev)
    for n in a.ns:
        p = Path(a.groups_dir) / f"groups_{n}.json"
        if not p.exists():
            continue
        _, gob = load_groups(p, labels)
        G = group_matrix(gob, n, dev)

        def ofn(x, G=G):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = oracle.embed(x)
            _, _, lbl = hier.levels(oracle.proto_logits(e.float()))
            return torch.softmax(lbl[:, :hier.nb].float(), 1) @ G
        run(f"oracle_n{n}", ofn, n, gob, {"kind": "oracle", "size": "oracle", "loss": "-", "params": 0, "macs": 0})
    for mp in sorted((out / "models").glob("*.pt")):
        if mp.name.endswith(".partial.pt") and not a.partial:
            continue
        m, ck = load_router(mp, dev)
        _, gob = load_groups(ck["groups"], labels)

        def fn(x, m=m):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return torch.softmax(m(x).float(), 1)
        run(mp.name[:-3], fn, ck["n"], gob, {"kind": "router", "size": ck["size"], "loss": ck["loss"], "params": ck["params"],
                                             "macs": ck["macs"], "finished": ck["finished"], "steps": ck["steps"]})


# ---------------------------------------------------------------- table

def seg_table(path):
    """N -> (top-1, top-2, top-1 < 80, top-2 < 80) of the segmenter router sweep table (train_router.py --table)."""
    res = {}
    if not Path(path).exists():
        return res
    for line in Path(path).read_text().splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 10 and c[0].isdigit() and c[2] != "pending":
            res[int(c[0])] = tuple(c[6:10])
    return res


def table(a):
    out = Path(a.out_dir)
    rows = [json.loads(p.read_text()) for p in sorted((out / "eval").glob("*.json"))]
    seg = seg_table(a.seg_table)
    pct = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}"
    order = {"oracle": 0, "r12": 1, "r16": 2, "r24": 3, "s32": 4}
    rows.sort(key=lambda r: (r["n"], order.get(r["size"], 9), r["loss"]))
    L = ["| N | router | params | MMACs | regions top-1 | top-2 | top-1 <80 | top-2 <80 | clean top-1 | top-2 | top-1 <80 | top-2 <80 | "
         f"2nd expert (tau {a.tau}) logos / all regions |", "|" + "---|" * 13]
    last = None
    for r in rows:
        n = r["n"]
        if n != last and n in seg:
            s = seg[n]
            L.append(f"| {n} | segmenter router (sweep) | - | - | {s[0]} | {s[1]} | {s[2]} | {s[3]} | - | - | - | - | - |")
        last = n
        name = "oracle (stand-in classifier)" if r["kind"] == "oracle" else f"{r['size']} {r['loss']}" + ("" if r.get("finished", True) else " (partial)")
        g, c = r["regions"], r["clean"]
        L.append(f"| {n} | {name} | {r['params'] / 1e6:.3f} M | {r['macs'] / 1e6:.1f} | " if r["kind"] != "oracle" else f"| {n} | {name} | 1.6 M | 132 | ")
        L[-1] += (f"{pct(g['top1'])} | {pct(g['top2'])} | {pct(g['small_top1'])} | {pct(g['small_top2'])} | {pct(c['top1'])} | {pct(c['top2'])} | "
                  f"{pct(c['small_top1'])} | {pct(c['small_top2'])} | {pct(g['second'])} / {pct(r['regions_all_second'])} |")
    info = rows[0] if rows else {}
    doc = ("Crop router vs segmenter router (ml/train_crop_router.py). Held-out real ads (val + test split), logos of grouped brands. "
           "regions: the shipped segmenter's top-8 regions at 0.3, the logo's owner region cropped as at run time "
           f"(found for {pct(info.get('regions_found'))}% of logos; n = {info.get('regions', {}).get('n', '-')}, "
           f"< 80 px {info.get('regions', {}).get('small_n', '-')}); "
           f"clean: hand-masked crops (n = {info.get('clean', {}).get('n', '-')}, < 80 px {info.get('clean', {}).get('small_n', '-')}). "
           "Segmenter router rows: data/runs/router_sweep/table.md (its own segmenter's regions). "
           "oracle = the stand-in classifier's group-summed brand posterior (the teacher of the stand-in groups; not a deployable router). "
           "2nd expert: share of crops with top route < tau (the second expert also runs).\n\n" + "\n".join(L) + "\n")
    Path(a.table).parent.mkdir(parents=True, exist_ok=True)
    Path(a.table).write_text(doc)
    print(doc)


# ---------------------------------------------------------------- export

def export(a):
    """classifier/router/ per reports/moe_format.md: student_arch.json (kind brandmask-cls-router), student.safetensors
    (trunk + head.weight / head.bias), reference.safetensors + reference.json (parity fixture)."""
    from safetensors.torch import save_file
    from cls_export_burn import DESKEW, arch_layers, run_arch, selftest_input

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mkldnn.enabled = False
    out = Path(a.export_out)
    out.mkdir(parents=True, exist_ok=True)
    m, ck = load_router(a.export, torch.device("cpu"))
    m = m.float().eval()
    net = m.net
    sd = {k: v.detach().float().contiguous().clone() for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
    sd["head.weight"] = m.head.weight.detach().float().contiguous().clone()
    sd["head.bias"] = m.head.bias.detach().float().contiguous().clone()
    save_file(sd, str(out / "student.safetensors"), metadata={"arch": f"router_{ck['size']}", "n_experts": str(ck["n"])})
    bn = next(x for x in net.modules() if isinstance(x, nn.BatchNorm2d))
    arch = {"kind": "brandmask-cls-router", "version": 2, "arch": f"router_{ck['size']}", "net_cfg": net.cfg, "n_experts": ck["n"],
            "input": {"w": 48, "h": 48, "layout": "NCHW", "channels": "RGB", "scale": "u8 / 255", "deskew": DESKEW},
            "normalize": {"mean": MEAN.view(-1).tolist(), "std": STD.view(-1).tolist()}, "bn_eps": bn.eps,
            "layers": arch_layers(net), "output": "embedding",
            "head": {"op": "linear", "in": "embedding", "out": "logits", "weight": "head.weight", "bias": "head.bias",
                     "cin": m.head.in_features, "cout": m.head.out_features,
                     "semantics": "logits = head.weight @ embedding + head.bias (embedding: the L2-normalised output of the layers); "
                                  "route = softmax(logits); expert k = group k of groups.json"},
            "groups": {"file": Path(ck["groups"]).name, "n_groups": ck["groups_json"]["n_groups"]},
            "n_params": int(sum(v.numel() for k, v in sd.items() if "running" not in k)), "macs": ck["macs"],
            "train": {"size": ck["size"], "loss": ck["loss"], "steps": ck["steps"], "finished": ck["finished"]}}
    (out / "student_arch.json").write_text(json.dumps(arch, indent=1))
    # reference: the hash pattern + held-out clean crops (deskewed, area-downscaled 48 px u8)
    labels = Labels(a.library, a.spend)
    from train_student import load_real
    rc, rm = load_real(a.real, labels)
    ii = np.nonzero(np.isin(rm["split"], [1, 2]) & (rm["offset"] == 0) & (rm["kind"] == KIND_POS) & (rm["brand"] >= 0))[0]
    rng = np.random.default_rng(0)
    ii = np.sort(rng.choice(ii, size=min(15, len(ii)), replace=False))
    f = to_float(torch.from_numpy(np.ascontiguousarray(rc[ii])))
    f = rotate_crops(f, crop_skew(f))
    f = (f * 255).round().clamp(0, 255) / 255
    u8 = (F.interpolate(f, size=(48, 48), mode="area") * 255).round().clamp(0, 255).to(torch.uint8)
    u8 = torch.cat([torch.from_numpy(selftest_input(3, 48, 48))[None], u8]).contiguous()
    x = u8.float() / 255
    with torch.no_grad():
        e = m.embed((x - MEAN) / STD)
        e_arch = run_arch(arch, sd, x)
        z = m.head(e)
        z_arch = e_arch @ sd["head.weight"].T + sd["head.bias"]
    err_e, err_z = (e - e_arch).abs().max().item(), (z - z_arch).abs().max().item()
    log(f"arch interpreter vs model: embedding {err_e:.2e}, logits {err_z:.2e} (max abs)")
    assert err_e < 1e-4 and err_z < 1e-3, (err_e, err_z)
    save_file({"input_u8": u8, "input": x.contiguous(), "embedding": e.contiguous(), "logits": z.contiguous(),
               "route": torch.softmax(z, 1).contiguous()}, str(out / "reference.safetensors"))
    gob = ck["groups_json"]["group_of_brand"]
    desc = [{"what": "hash pattern u8[i] = ((i * 2654435761) mod 2^32) >> 13 & 255 over flat CHW"}]
    names = json.loads(str(np.load(Path(a.real) / "meta.npz")["names"]))
    for k, i in enumerate(ii):
        b = labels.brands[rm["brand"][i]]
        desc.append({"what": "held-out hand-masked crop, deskewed (cls_common.crop_skew) and area-downscaled 128 -> 48",
                     "source": f"{a.real}#{int(i)}", "video": names["videos"][rm["video"][i]], "brand": b, "group": gob[b]})
    r = torch.softmax(z, 1)
    for d, rr in zip(desc, r):
        d["route_top"] = int(rr.argmax())
        d["route_p"] = round(float(rr.max()), 4)
    (out / "reference.json").write_text(json.dumps({"inputs": desc, "outputs": "fp32 PyTorch CPU (mkldnn off): embedding [K,D], logits [K,N], route [K,N]",
                                                    "tolerance": "max abs logit error < 1e-3 expected"}, indent=1))
    for p in sorted(out.iterdir()):
        log(f"  {p.name}: {p.stat().st_size / 1e6:.3f} MB")
    log(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/runs/crop_router")
    ap.add_argument("--models", nargs="+", default=["r16:kd", "r24:kd", "s32:kd"], help="SIZE:LOSS (sizes r16 r24 s32; loss ce or kd)")
    ap.add_argument("--ns", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    ap.add_argument("--groups-dir", default="data/moe/standin")
    ap.add_argument("--library", default="data/library_bench")
    ap.add_argument("--spend", default="ml/brand_spend.tsv")
    ap.add_argument("--pack", nargs="*", default=[])
    ap.add_argument("--extra-views", nargs="*", default=[])
    ap.add_argument("--real", default="data/real_ads/cls_export_flow")
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--oracle", default=ORACLE, help="stand-in classifier: KD targets and the oracle router of the table")
    ap.add_argument("--seg", default=SEG)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--real-weight", type=float, default=3.0)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--neg-frac", type=float, default=0.5, help="share of the negatives drawn per epoch (kd models use them)")
    ap.add_argument("--neg-weight", type=float, default=0.25, help="weight of the oracle KL on negatives")
    ap.add_argument("--store", type=int, default=80)
    ap.add_argument("--store-gpu-gb", type=float, default=0.0)
    ap.add_argument("--sizes", default="48:0.5,32:0.1667,24:0.1667,16:0.1666")
    ap.add_argument("--ckpt-steps", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--time-steps", action="store_true", help="synchronise around the model steps (accurate aug / model timing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--route-thr", type=float, default=0.3)
    ap.add_argument("--route-k", type=int, default=8)
    ap.add_argument("--deskew-min", type=float, default=0.15)
    ap.add_argument("--build-regions", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--partial", action="store_true", help="--eval: also the partial models of a smoke run")
    ap.add_argument("--table", default="")
    ap.add_argument("--seg-table", default="data/runs/router_sweep/table.md")
    ap.add_argument("--export", default="", help="a models/TAG.pt to export")
    ap.add_argument("--export-out", default="")
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    if a.export:
        export(a)
    elif a.build_regions:
        build_regions(a)
    elif a.eval:
        evaluate(a)
    elif a.table:
        table(a)
    else:
        if a.pack == ["none"]:
            a.pack = []
        elif not a.pack:
            a.pack = [str(Path(os.environ.get("BM_ML_HOME", "brandmask-ml")) / "cls_cache" / "packs" / "r2")]
        train(a)


if __name__ == "__main__":
    main()
