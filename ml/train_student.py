"""Distils the stage-2 DINOv2 classifier (teacher) into a small CNN with 48x48 input (student).

Data: one or more packs (ml/cls_pack.py; several --pack values are concatenated, so a new set of
crops need not be packed together with, i.e. copied next to, an existing pack). All crops are
area-downscaled once to --store px (default 80) and
kept in GPU memory as uint8; augmentation and resizing run on the GPU. Per step, every crop is
rotated / colour-jittered once at --store px; from that same view
  * the teacher sees the crop resized to its input (112), without further degradation;
  * the student sees it area-downscaled to 48 px, or (mixed degradation) to 32 / 24 / 16 px and
    upsampled back to 48, with blur / JPEG at the working size (p = 0.5 each).
Loss = hard hierarchical CE (0.25 variant + 0.25 design + 0.5 brand, logsumexp group logits,
spend weights ^ alpha; as in train_classifier.py)
     + --kd  * T^2 * KL(teacher || student) on the variant-level logits [nv + 2] at temperature T
     + --emb * (1 - cos(student embedding, teacher embedding)).
The student's prototypes start from the teacher's (--init-protos teacher) or at random. With
--kd 0 --emb 0 --init-protos random the teacher is not used at all (control).

Stage-1 segment crops (pack rows with source = 1, from brandmask seg-crops; closed-loop training):
  * --seg-weight / --seg-neg-weight multiply the hard-loss weight of positive / non-positive
    segment crops (stage-1 false positives are the hard negatives);
  * --seg-ambig X drops not-branding segment crops that overlap a logo or distractor by >= X
    (max of seg_cov, seg_frac: partly on a logo, neither branding nor clean background);
  * --seg-min-frac X drops positive segment crops of which less than X lies on the logo (a large
    stage-1 region that happens to contain a small logo: labelled with the brand by the coverage
    rule, but the logo is a few pixels of the 48 px crop);
  * --kd-seg-neg scales the distillation terms (KL and embedding) on non-positive segment crops:
    the teacher never saw stage-1 false positives, so by default (0) only the hard labels teach them;
  * --seg-val-set adds brand top-1 of positive segments and the share of not-branding segments
    taken for branding to the per-epoch validation.

Real-ad crops (--real DIR, ml/real_ads_cls_export.py; hand-masked shapes of real ads, labelled by brand only):
  * the train split joins training: brand positives with a brand-level loss only (variant and design
    targets ignored; the brand term carries the full hierarchical weight), "other branding" as unknown
    branding, random background boxes as not branding; ignore shapes are left out;
  * --real-weight multiplies their hard-loss weight, --kd-real the distillation terms on them (default 0:
    the teacher never saw real ads);
  * the val split is reported every epoch (real_brand@48: brand top-1 on positives, real_unk_ok@48: other
    branding taken for branding (any brand or unknown), real_foot_ok@48: background taken for not branding).
--rot (rotation training, FUTURE_WORK §3): `any` rotates every student view by U(0, 360) deg (the
classifier learns rotation itself); `deskew` rotates it by U(0, 360) deg, measures its skew with the
gradient-histogram rotater (cls_common.crop_skew) and undoes it, as at inference: the crop comes out level
but possibly at 90 / 180 / 270 deg. `none` (default): the usual +-10 deg only.
--teacher-view upright (default): the teacher sees the upright crop (distillation teaches one answer at every
rotation); same: it sees exactly the student's rotated / deskewed view, for a teacher trained on those views
(train_classifier.py --rot).
--init CKPT starts the student from a student checkpoint (fine-tuning) instead of from scratch.

Checkpoints are compatible with eval_classifier.py (load_checkpoint). Resumable after every epoch.

Usage: python train_student.py --pack P --teacher T.pt --arch s_plain --out C/ckpt/NAME.pt
           --library L --spend TSV --cache C [--epochs 40] [--kd 1] [--emb 1] [--T 4]
"""
import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dash import emit

from cls_common import (rotate_views, KIND_POS, MODELS, SOURCE_SEGMENT, Classifier, GpuUtil, Hierarchy, Labels, augment_128,
                        augment_small, augment_strong, embed_all, hier_loss, load_checkpoint, load_pack, load_shards, log, normalise,
                        to_float)


def build_store(crops_list, store, dev, chunk=4096):
    """uint8 [N,store,store,3] on the GPU, area-downscaled from the packs (concatenated; a pack already
    at `store` px, ml/pack_resize.py, is copied as is)."""
    n = sum(len(c) for c in crops_list)
    out = torch.empty((n, store, store, 3), dtype=torch.uint8, device=dev)
    o = 0
    for crops_np in crops_list:
        for i in range(0, len(crops_np), chunk):
            x = torch.from_numpy(np.ascontiguousarray(crops_np[i:i + chunk])).to(dev)
            x = F.interpolate(to_float(x), size=(store, store), mode="area")
            out[o:o + len(x)] = (x * 255).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
            o += len(x)
            if (o // chunk) % 20 == 0:
                log(f"  store {o}/{n}")
    assert o == n
    return out


class SplitStore:
    """The GPU crop store with an overflow part in pinned host memory (--store-gpu-gb): rows [0, n_gpu) live
    on the GPU, the rest on the host. store[idx] (idx: GPU int64 tensor) gathers a batch: GPU rows directly,
    host rows by an index_select into a pinned buffer and one copy (synchronous: the indices must reach the
    host first, and the buffer is reused by the next batch)."""

    def __init__(self, gpu, cpu):
        self.gpu, self.cpu = gpu, cpu
        self.n_gpu = len(gpu)
        self.shape = (len(gpu) + len(cpu),) + tuple(gpu.shape[1:])
        self.buf = None

    def __len__(self):
        return self.shape[0]

    def numel(self):
        return self.gpu.numel() + self.cpu.numel()

    def __getitem__(self, idx):
        out = torch.empty((len(idx),) + self.shape[1:], dtype=torch.uint8, device=self.gpu.device)
        on_gpu = idx < self.n_gpu
        out[on_gpu] = self.gpu[idx[on_gpu]]
        ci = (idx[~on_gpu] - self.n_gpu).cpu()
        if len(ci):
            if self.buf is None or len(self.buf) < len(ci):
                self.buf = torch.empty((max(len(ci), 1024),) + self.shape[1:], dtype=torch.uint8).pin_memory()
            b = self.buf[:len(ci)]
            torch.index_select(self.cpu, 0, ci, out=b)
            out[~on_gpu] = b.to(self.gpu.device, non_blocking=True)
            torch.cuda.current_stream().synchronize()
        return out


def build_split_store(crops_list, store, dev, gpu_gb, chunk=4096):
    """build_store with at most gpu_gb GB on the GPU and the remainder in pinned host memory (SplitStore)."""
    n = sum(len(c) for c in crops_list)
    n_gpu = min(n, int(gpu_gb * 1e9 // (store * store * 3)))
    gpu = torch.empty((n_gpu, store, store, 3), dtype=torch.uint8, device=dev)
    cpu = torch.empty((n - n_gpu, store, store, 3), dtype=torch.uint8).pin_memory()
    o = 0
    for crops_np in crops_list:
        for i in range(0, len(crops_np), chunk):
            x = torch.from_numpy(np.ascontiguousarray(crops_np[i:i + chunk])).to(dev)
            x = F.interpolate(to_float(x), size=(store, store), mode="area")
            x = (x * 255).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
            a, b = o, o + len(x)
            if a < n_gpu:
                gpu[a:min(b, n_gpu)] = x[:min(b, n_gpu) - a]
            if b > n_gpu:
                cpu[max(a, n_gpu) - n_gpu:b - n_gpu] = x[max(a, n_gpu) - a:].cpu()
            o = b
    assert o == n
    log(f"split store: {n_gpu} crops on the GPU ({gpu.numel() / 1e9:.2f} GB), {n - n_gpu} in pinned host memory "
        f"({cpu.numel() / 1e9:.2f} GB)")
    return SplitStore(gpu, cpu)


def load_views(d):
    """A rendered view set (ml/cls_refs.py: a directory with crops.npy + variant.npy, or an .npz)."""
    d = Path(d)
    if d.is_dir():
        return np.load(d / "crops.npy", mmap_mode="r"), np.load(d / "variant.npy").astype(np.int64)
    z = np.load(d)
    return z["crops"], z["variant"].astype(np.int64)


def add_views(crops_list, tr, dirs):
    """Append rendered view sets (--extra-views) to the packs' crops and meta: brand positives of their
    variant, src 1 (rendered view), source 0, segment fields -1, every other field 0."""
    for d in dirs:
        c, v = load_views(d)
        n = len(v)
        for k in list(tr):
            if k == "names":
                continue
            if k == "variant":
                col = v.astype(tr[k].dtype)
            else:
                col = np.full(n, {"kind": 0, "src": 1, "seg_cov": -1, "seg_frac": -1, "seg_prob": -1}.get(k, 0), tr[k].dtype)
            tr[k] = np.concatenate([tr[k], col])
        crops_list.append(c)
        tr["names"]["refs"] = tr["names"]["refs"] + [str(d)]
        log(f"extra views {d}: {n} crops of {len(np.unique(v))} variants")


def load_packs(paths):
    """Crops (list of memmaps) and the concatenated meta of several packs."""
    crops, metas = zip(*(load_pack(p) for p in paths))
    meta = {k: np.concatenate([m[k] for m in metas]) for k in metas[0] if k != "names"}
    meta["names"] = {"sets": sum((m["names"]["sets"] for m in metas), []), "refs": sum((m["names"]["refs"] for m in metas), [])}
    return list(crops), meta


def load_real(d, labels):
    """Real-ad crop export (ml/real_ads_cls_export.py): crops memmap uint8 [N,128,128,3] and meta, with
    the brand column re-indexed into labels.brands."""
    d = Path(d)
    crops = np.load(d / "crops.npy", mmap_mode="r")
    z = np.load(d / "meta.npz")
    meta = {k: z[k] for k in z.files if k != "names"}
    names = json.loads(str(z["names"]))
    bi = {b: i for i, b in enumerate(labels.brands)}
    remap = np.array([bi.get(b, -1) for b in names["brands"]] + [-1])
    meta["brand"] = remap[np.where(meta["brand"] >= 0, meta["brand"], len(names["brands"]))]
    meta["kind"] = meta["kind"].astype(np.int64)
    meta["kind"][(meta["kind"] == KIND_POS) & (meta["brand"] < 0)] = 1  # brand not in this library
    return crops, meta


def real_targets(labels, m, alpha):
    """(tv, td, tb, w) of real-ad crops: brand positives have only a brand target (variant / design
    -100 = ignored by cross_entropy; their brand term is doubled to carry the full weight), other branding
    -> unknown branding, background -> not branding at every level. w: spend ^ alpha over positives
    (mean 1), 1 otherwise."""
    kind, brand = m["kind"], m["brand"]
    pos = kind == KIND_POS
    rej = np.where(kind == 1, 0, 1)
    tv = np.where(pos, -100, labels.nv + rej)
    td = np.where(pos, -100, labels.nd + rej)
    tb = np.where(pos, brand, labels.nb + rej)
    w = np.ones(len(kind))
    if pos.any():
        ws = labels.spend[brand[pos]] ** alpha
        w[pos] = 2.0 * ws / ws.mean()
    return tv, td, tb, w


def student_view(x, n_in, g, sizes, probs):
    """x [B,3,S,S] in [0,1] (augmented) -> normalised [B,3,n_in,n_in]: area-downscale to a size
    drawn from `sizes` (with `probs`), blur / JPEG there, bilinear back up to n_in."""
    B = x.shape[0]
    pick = torch.multinomial(probs, B, replacement=True, generator=g)
    out = torch.empty(B, 3, n_in, n_in, device=x.device)
    for i, r in enumerate(sizes):
        m = pick == i
        if m.any():
            xs = F.interpolate(x[m], size=(r, r), mode="area")
            xs = augment_small(xs, g)
            if r != n_in:
                xs = F.interpolate(xs, size=(n_in, n_in), mode="bilinear", align_corners=False)
            out[m] = xs
    return normalise(out)


@torch.no_grad()
def validate(model, hier, val, n_in, sizes=(48, 32, 24), seg_val=None, nb=0, real_val=None):
    model.eval()
    res = {}
    clean = val["jit_t"] == 0
    for r in sizes:
        e = embed_all(model, val["crops"][clean], r, n_in)
        _, _, lb = hier.levels(model.proto_logits(e))
        pred = lb.argmax(1)
        tb = val["tb"][clean]
        pos = val["kind_t"][clean] == KIND_POS
        res[f"brand@{r}"] = (pred[pos] == tb[pos]).float().mean().item()
        res[f"reject@{r}"] = (pred[~pos] == tb[~pos]).float().mean().item()
    if seg_val is not None:
        e = embed_all(model, seg_val["crops"], 48, n_in)
        _, _, lb = hier.levels(model.proto_logits(e))
        pred = lb.argmax(1)
        pos = seg_val["kind_t"] == KIND_POS
        neg = seg_val["kind_t"] == 2
        res["seg_brand@48"] = (pred[pos] == seg_val["tb"][pos]).float().mean().item()
        res["seg_neg_as_brand@48"] = (pred[neg] < nb).float().mean().item()
    if real_val is not None:
        e = embed_all(model, real_val["crops"], 48, n_in)
        _, _, lb = hier.levels(model.proto_logits(e))
        pred = lb.argmax(1)
        k = real_val["kind_t"]
        res["real_brand@48"] = (pred[k == KIND_POS] == real_val["tb"][k == KIND_POS]).float().mean().item()
        res["real_unk_ok@48"] = (pred[k == 1] <= nb).float().mean().item()
        res["real_foot_ok@48"] = (pred[k == 2] == nb + 1).float().mean().item()
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--pack", required=True, nargs="+")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--arch", default="s_plain", choices=[k for k in MODELS if k.startswith("s_")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--kd", type=float, default=1.0, help="weight of the variant-logit KL term (times T^2)")
    ap.add_argument("--emb", type=float, default=1.0, help="weight of the embedding cosine term")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--init-protos", default="teacher", choices=["teacher", "random"])
    ap.add_argument("--store", type=int, default=80, help="px of the GPU-resident crops")
    ap.add_argument("--sizes", default="48:0.5,32:0.1667,24:0.1667,16:0.1666",
                    help="student working sizes and probabilities (below 48: upsampled back to 48)")
    ap.add_argument("--val-set", default="cls_val_fg")
    ap.add_argument("--seg-val-set", default="", help="segment-crop shard set in the cache for validation")
    ap.add_argument("--seg-weight", type=float, default=1.0, help="hard-loss weight multiplier, positive segment crops")
    ap.add_argument("--seg-neg-weight", type=float, default=-1.0,
                    help="hard-loss weight multiplier, non-positive segment crops (default: --seg-weight)")
    ap.add_argument("--seg-ambig", type=float, default=0.0,
                    help="drop not-branding segment crops overlapping a logo / distractor by >= this (0: keep all)")
    ap.add_argument("--seg-min-frac", type=float, default=0.0,
                    help="drop positive segment crops with less than this fraction of the segment on the logo")
    ap.add_argument("--kd-seg-neg", type=float, default=0.0,
                    help="distillation (KL + embedding) weight on non-positive segment crops")
    ap.add_argument("--real", default="", help="real-ad crop export dir (ml/real_ads_cls_export.py)")
    ap.add_argument("--real-weight", type=float, default=1.0, help="hard-loss weight multiplier, real-ad crops")
    ap.add_argument("--kd-real", type=float, default=0.0, help="distillation weight on real-ad crops")
    ap.add_argument("--init", default="", help="student checkpoint to start from (fine-tuning)")
    ap.add_argument("--rot", default="none", choices=["none", "any", "deskew"])
    ap.add_argument("--teacher-view", default="upright", choices=["upright", "same"])
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug-strong", action="store_true",
                    help="cls_common.augment_strong instead of augment_128 (perspective, gamma, saturation, hue, grayscale; "
                         "applied before --rot)")
    ap.add_argument("--extra-views", nargs="*", default=[],
                    help="rendered view sets (ml/cls_refs.py dirs: crops.npy + variant.npy) trained alongside the packs")
    ap.add_argument("--store-gpu-gb", type=float, default=0.0,
                    help="keep at most this many GB of the crop store on the GPU, the rest in pinned host memory (0: all on the GPU)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    n_in = MODELS[a.arch][1]
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)
    use_teacher = a.kd > 0 or a.emb > 0 or a.init_protos == "teacher"
    if use_teacher and not a.teacher:
        raise SystemExit("--teacher required unless --kd 0 --emb 0 --init-protos random")

    crops_list, tr = load_packs(a.pack)
    if a.extra_views:
        add_views(crops_list, tr, a.extra_views)
    tv, td, tb = labels.targets(tr["kind"], tr["variant"])
    w = labels.sample_weights(tr["kind"], tr["variant"], a.alpha)
    n = len(tv)
    counts = np.bincount(tr["kind"], minlength=4)
    seg = tr["source"] == SOURCE_SEGMENT
    seg_pos, seg_neg = seg & (tr["kind"] == KIND_POS), seg & (tr["kind"] != KIND_POS)
    neg_w = a.seg_weight if a.seg_neg_weight < 0 else a.seg_neg_weight
    w[seg_pos] *= a.seg_weight
    w[seg_neg] *= neg_w
    keep = np.ones(n, bool)
    if a.seg_ambig > 0:
        keep &= ~(seg & (tr["kind"] == 2) & (np.maximum(tr["seg_cov"], tr["seg_frac"]) >= a.seg_ambig))
    n_amb = int((~keep).sum())
    if a.seg_min_frac > 0:
        keep &= ~(seg_pos & (tr["seg_frac"] < a.seg_min_frac))
    kd_w = np.where(seg_neg, a.kd_seg_neg, 1.0).astype(np.float32)
    real_val = None
    if a.real:
        rc, rm = load_real(a.real, labels)
        tr_rows = (rm["split"] == 0) & np.isin(rm["kind"], [KIND_POS, 1, 2])
        rtv, rtd, rtb, rw = real_targets(labels, rm, a.alpha)
        crops_list.append(np.ascontiguousarray(rc[np.nonzero(tr_rows)[0]]))
        tv, td, tb = (np.concatenate([x, y[tr_rows]]) for x, y in ((tv, rtv), (td, rtd), (tb, rtb)))
        w = np.concatenate([w, rw[tr_rows] * a.real_weight])
        kd_w = np.concatenate([kd_w, np.full(int(tr_rows.sum()), a.kd_real, np.float32)])
        keep = np.concatenate([keep, np.ones(int(tr_rows.sum()), bool)])
        vr = (rm["split"] == 1) & np.isin(rm["kind"], [KIND_POS, 1, 2])
        real_val = {"crops": torch.from_numpy(np.ascontiguousarray(rc[np.nonzero(vr)[0]])).to(dev),
                    "tb": torch.from_numpy(rtb[vr]).to(dev), "kind_t": torch.from_numpy(rm["kind"][vr]).to(dev)}
        log(f"real-ad crops {a.real}: train {int(tr_rows.sum())} (kinds {np.bincount(rm['kind'][tr_rows], minlength=3)[:3].tolist()}, "
            f"weight x{a.real_weight}, distillation x{a.kd_real}), val {int(vr.sum())}")
    train_idx = torch.from_numpy(np.nonzero(keep)[0]).to(dev)
    log(f"segment crops: {int(seg_pos.sum())} positive (weight x{a.seg_weight}), {int(seg_neg.sum())} non-positive "
        f"(weight x{neg_w}, distillation x{a.kd_seg_neg}); dropped {n_amb} ambiguous not-branding segments "
        f"(overlap >= {a.seg_ambig}) and {int((~keep).sum()) - n_amb} positives with seg_frac < {a.seg_min_frac}; "
        f"training on {len(train_idx)} of {n} crops")
    pos = tr["kind"] == KIND_POS
    seen_v = np.unique(tr["variant"][(tr["src"] == 0) & pos])
    n_extra = int((tr["src"] == 1).sum())
    log(f"pack {a.pack}: {len(tr['kind'])} crops (pos {counts[0]}, unknown {counts[1]}, footage {counts[2]}, look-alike {counts[3]}; "
        f"{n_extra} rendered views); variants seen in synth clips {len(seen_v)}/{labels.nv}")
    t0 = time.time()
    if a.store_gpu_gb > 0:
        store = build_split_store(crops_list, a.store, dev, a.store_gpu_gb)
    else:
        store = build_store(crops_list, a.store, dev)
    # The packs are only read to build the GPU store: release the memory maps (otherwise their
    # pages stay in the process's working set, ~15 GB for r2, for the whole run).
    del crops_list
    gc.collect()
    log(f"GPU store {store.numel() / 1e9:.2f} GB at {a.store} px ({time.time() - t0:.0f}s)")
    tv_t, td_t, tb_t = (torch.from_numpy(t).to(dev) for t in (tv, td, tb))
    w_t = torch.from_numpy(w).float().to(dev)
    kd_w_t = torch.from_numpy(kd_w).to(dev)
    use_kd_w = bool((kd_w != 1.0).any())
    va = load_shards([Path(a.cache) / a.val_set])
    _, _, vtb = labels.targets(va["kind"], va["variant"])
    val = {"crops": torch.from_numpy(va["crops"]).to(dev), "tb": torch.from_numpy(vtb).to(dev),
           "kind_t": torch.from_numpy(va["kind"]).to(dev), "jit_t": torch.from_numpy(va["jit"]).to(dev)}
    seg_val = None
    if a.seg_val_set:
        sv = load_shards([Path(a.cache) / a.seg_val_set])
        _, _, stb = labels.targets(sv["kind"], sv["variant"])
        seg_val = {"crops": torch.from_numpy(sv["crops"]).to(dev), "tb": torch.from_numpy(stb).to(dev),
                   "kind_t": torch.from_numpy(sv["kind"]).to(dev)}
        log(f"segment validation set {a.seg_val_set}: {len(stb)} crops (kinds {np.bincount(sv['kind'], minlength=3).tolist()})")

    teacher, t_in = None, 0
    if use_teacher:
        teacher, tck = load_checkpoint(a.teacher, dev)
        teacher = teacher.to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_in = tck["input"]
        log(f"teacher {a.teacher} ({tck['arch']}, input {t_in})")

    model = Classifier(a.arch, labels.nv).to(dev).to(memory_format=torch.channels_last)
    if a.init_protos == "teacher":
        with torch.no_grad():
            model.protos.copy_(teacher.protos)
    if a.init:
        init, ick = load_checkpoint(a.init, dev)
        assert ick["arch"] == a.arch, f"--init is a {ick['arch']} student, not {a.arch}"
        model.load_state_dict(init.state_dict())
        del init
        log(f"student initialised from {a.init}")
    if not (a.kd > 0 or a.emb > 0):
        teacher = None  # only the prototypes were taken from it
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    n_train = len(train_idx)
    steps_per_epoch = math.ceil(n_train / a.batch)
    total = steps_per_epoch * a.epochs
    warm = steps_per_epoch
    n_params = sum(p.numel() for p in model.net.parameters())
    sizes = [int(s.split(":")[0]) for s in a.sizes.split(",")]
    probs = torch.tensor([float(s.split(":")[1]) for s in a.sizes.split(",")], device=dev)
    log(f"student {a.arch}: {n_params / 1e6:.3f} M embedding params; {steps_per_epoch} steps/epoch, {total} steps; "
        f"kd {a.kd} (T {a.T}) emb {a.emb} protos {a.init_protos}; sizes {sizes} p {probs.tolist()}")

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)
    step, hist, ep0 = 0, [], 0
    resume = Path(a.out + ".resume.pt")
    if resume.exists():
        r = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        g.set_state(r["g"].cpu())
        step, hist, ep0 = r["step"], r["hist"], r["epoch"]
        log(f"resumed from {resume} after epoch {ep0}")
    gpu = GpuUtil()
    T = a.T
    for ep in range(ep0, a.epochs):
        t0 = time.time()
        perm = train_idx[torch.randperm(n_train, device=dev, generator=g)]
        sums = torch.zeros(4, device=dev)
        cnt = 0
        for i in range(0, n_train, a.batch):
            idx = perm[i:i + a.batch]
            f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for pg in opt.param_groups:
                pg["lr"] = a.lr * f
            with torch.no_grad():
                x = (augment_strong if a.aug_strong else augment_128)(to_float(store[idx]), g)
                xr = rotate_views(x, a.rot, g)
                xs = student_view(xr, n_in, g, sizes, probs).contiguous(memory_format=torch.channels_last)
                if teacher is not None:
                    xt = normalise(F.interpolate(xr if a.teacher_view == "same" else x, size=(t_in, t_in), mode="bilinear", align_corners=False))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        et = teacher.embed(xt.contiguous(memory_format=torch.channels_last))
                    lt = teacher.proto_logits(et)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                es = model.embed(xs)
            ls = model.proto_logits(es)
            hard = hier_loss(ls, hier, tv_t[idx], td_t[idx], tb_t[idx], w_t[idx])
            loss = hard
            kd = emb = torch.zeros((), device=dev)
            if teacher is not None:
                kw = kd_w_t[idx] if use_kd_w else None
                if a.kd > 0:
                    if kw is None:
                        kd = F.kl_div(F.log_softmax(ls / T, 1), F.log_softmax(lt / T, 1), log_target=True,
                                      reduction="batchmean") * T * T
                    else:
                        kd = (F.kl_div(F.log_softmax(ls / T, 1), F.log_softmax(lt / T, 1), log_target=True,
                                       reduction="none").sum(1) * kw).mean() * T * T
                    loss = loss + a.kd * kd
                if a.emb > 0:
                    ce = 1 - (es * et).sum(1)
                    emb = ce.mean() if kw is None else (ce * kw).mean()
                    loss = loss + a.emb * emb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([loss.detach(), hard.detach(), kd.detach(), emb.detach()]) * len(idx)
            cnt += len(idx)
            step += 1
            if step % 100 == 0:
                emit(step=step, step_total=total, train_loss=loss.item())
            if a.max_steps and step >= a.max_steps:
                break
        torch.cuda.synchronize()
        util, ns = gpu.take()
        el = time.time() - t0
        v = validate(model, hier, val, n_in, seg_val=seg_val, nb=labels.nb, real_val=real_val)
        gpu.take()  # drop validation samples
        L = (sums / cnt).tolist()
        hist.append({"epoch": ep + 1, "loss": L[0], "hard": L[1], "kd": L[2], "emb": L[3], "gpu_util": util,
                     "seconds": el, **v})
        emit(epoch=ep + 1, epoch_total=a.epochs, step=step, step_total=total, loss=L[0], hard=L[1], kd=L[2], emb=L[3],
             gpu_util=util, epoch_s=el, **v)
        if a.max_steps and step >= a.max_steps:
            break
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "g": g.get_state(),
                    "step": step, "hist": hist, "epoch": ep + 1}, str(resume) + ".tmp")
        os.replace(str(resume) + ".tmp", resume)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": a.arch, "nv": labels.nv, "input": n_in, "alpha": a.alpha, "epochs": a.epochs, "rot": a.rot,
                "state": model.state_dict(), "history": hist, "n_params": n_params, "net_cfg": model.net.cfg,
                "train_counts": counts.tolist(), "seen_variants": seen_v.tolist(), "n_extra_refs": n_extra,
                "train_sets": tr["names"]["sets"] + tr["names"]["refs"],
                "distill": {"teacher": a.teacher if teacher is not None else "", "kd": a.kd, "emb": a.emb, "T": a.T,
                            "init_protos": a.init_protos, "store": a.store, "sizes": a.sizes, "lr": a.lr},
                "segments": {"weight": a.seg_weight, "neg_weight": neg_w, "ambig": a.seg_ambig, "kd_neg": a.kd_seg_neg,
                             "min_frac": a.seg_min_frac, "n_pos": int(seg_pos.sum()), "n_neg": int(seg_neg.sum()),
                             "n_dropped": int((~keep).sum())}}, out)
    json.dump(hist, open(out.with_suffix(".history.json"), "w"), indent=1)
    utils = [h["gpu_util"] for h in hist if not math.isnan(h["gpu_util"])]
    resume.unlink(missing_ok=True)
    log(f"saved {out}; mean training GPU utilisation {np.mean(utils):.0f}%")


if __name__ == "__main__":
    main()
