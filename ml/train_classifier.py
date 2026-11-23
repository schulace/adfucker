"""Trains a stage-2 brand classifier (embedding + prototypes, hierarchical loss) on the crop
shards of ml/cls_data.py. All crops live in GPU memory as uint8; resizing (mixed resolution)
and augmentation run on the GPU.

Usage: python train_classifier.py --cache C --arch dino|mnv3|resnet [--input N] [--alpha A]
           [--epochs 30] [--batch 512] [--out C/ckpt/NAME.pt] --library L --spend TSV
           [--pack C/packs/NAME]
--pack trains on a memory-mapped pack (ml/cls_pack.py) instead of --train-sets/--extra-refs; crops
that do not fit the GPU are gathered by background threads (cls_common.HostBatches).
--rot none|any|deskew: rotation training views (cls_common.rotate_views; teachers for train_student.py --rot).
--real DIR: the real-ad crop export's train split (ml/real_ads_cls_export.py; brand-only positives, as
train_student.py --real) joins training, kept on the GPU and mixed into every batch in proportion.
Resumable: the state after every epoch is kept in <out>.resume.pt until the run finishes.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from dash import emit

from cls_common import (KIND_POS, MODELS, SIZES, Classifier, GpuUtil, Hierarchy, HostBatches, Labels, embed_all,
                        hier_loss, load_pack, load_shards, log, train_batch)

TRAIN_SETS = ["cls_train_fg_a", "cls_train_fg_b", "cls_train_proc"]
VAL_SET = "cls_val_fg"


@torch.no_grad()
def validate(model, hier, val, n_in, sizes=(128, 64, 32)):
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
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--arch", required=True, choices=list(MODELS))
    ap.add_argument("--input", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-sets", nargs="+", default=TRAIN_SETS)
    ap.add_argument("--val-set", default=VAL_SET)
    ap.add_argument("--gpu-crops-gb", type=float, default=2.5,
                    help="keep training crops on the GPU up to this size; beyond it in pinned host memory")
    ap.add_argument("--extra-refs", default="", help="npz of rendered template views (cls_refs.py) added as clean positives")
    ap.add_argument("--pack", default="", help="packed training set (cls_pack.py); replaces --train-sets / --extra-refs")
    ap.add_argument("--rot", default="none", choices=["none", "any", "deskew"])
    ap.add_argument("--real", default="", help="real-ad crop export dir (ml/real_ads_cls_export.py)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    n_in = a.input or MODELS[a.arch][1]
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)

    cache = Path(a.cache)
    va = load_shards([cache / a.val_set])
    n_extra = 0
    if a.pack:
        crops_np, tr = load_pack(a.pack)
        n_extra = int((tr["src"] == 1).sum())
        a.train_sets = tr["names"]["sets"] + tr["names"]["refs"]
        log(f"pack {a.pack}: {len(crops_np)} crops ({n_extra} rendered views)")
    else:
        tr = load_shards([cache / s for s in a.train_sets])
        if a.extra_refs:
            rz = np.load(a.extra_refs)
            n_extra = len(rz["variant"])
            tr["crops"] = np.concatenate([tr["crops"], rz["crops"]])
            tr["variant"] = np.concatenate([tr["variant"], rz["variant"].astype(tr["variant"].dtype)])
            tr["kind"] = np.concatenate([tr["kind"], np.full(n_extra, KIND_POS, tr["kind"].dtype)])
            tr["src"] = np.concatenate([np.zeros(len(tr["kind"]) - n_extra, np.int8), np.ones(n_extra, np.int8)])
            log(f"+ {n_extra} rendered template views from {a.extra_refs}")
        crops_np = tr["crops"]
    tv, td, tb = labels.targets(tr["kind"], tr["variant"])
    w = labels.sample_weights(tr["kind"], tr["variant"], a.alpha)
    n = len(tv)
    counts = np.bincount(tr["kind"], minlength=4)
    pos = tr["kind"] == KIND_POS
    syn = tr["src"] == 0 if "src" in tr else np.ones(len(pos), bool)
    seen_v = np.unique(tr["variant"][syn & pos])  # variants seen in synth clips (rendered views cover all)
    log(f"train: {n} crops (pos {counts[0]}, unknown {counts[1]}, footage {counts[2]}, look-alike {counts[3]}); "
        f"variants seen {len(seen_v)}/{labels.nv}, designs {len(np.unique(labels.v2d[seen_v]))}/{labels.nd}, "
        f"brands {len(np.unique(labels.v2b[seen_v]))}/{labels.nb}; val {len(va['kind'])} crops")
    crops_on_gpu = crops_np.size / 1e9 <= a.gpu_crops_gb
    crops = torch.from_numpy(np.ascontiguousarray(crops_np)).to(dev) if crops_on_gpu else HostBatches(crops_np, dev)
    tv_t, td_t, tb_t = (torch.from_numpy(t).to(dev) for t in (tv, td, tb))
    w_t = torch.from_numpy(w).float().to(dev)
    _, _, vtb = labels.targets(va["kind"], va["variant"])
    val = {"crops": torch.from_numpy(va["crops"]).to(dev), "tb": torch.from_numpy(vtb).to(dev),
           "kind_t": torch.from_numpy(va["kind"]).to(dev), "jit_t": torch.from_numpy(va["jit"]).to(dev)}
    log(f"training crops {crops_np.size / 1e9:.2f} GB {'on the GPU' if crops_on_gpu else 'in host memory (background gather)'}, "
        f"val {val['crops'].numel() / 1e9:.2f} GB on the GPU; arch {a.arch} input {n_in} alpha {a.alpha}")

    model = Classifier(a.arch, labels.nv).to(dev)
    model = model.to(memory_format=torch.channels_last)
    prefix = MODELS[a.arch][2]
    bb = [p for k, p in model.named_parameters() if prefix and k.startswith("net." + prefix)]
    bb_ids = {id(p) for p in bb}
    head = [p for p in model.parameters() if id(p) not in bb_ids]
    groups = [{"params": head, "lr": a.lr}]
    if bb:
        groups.append({"params": bb, "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = math.ceil(n / a.batch)
    total = steps_per_epoch * a.epochs
    warm = steps_per_epoch
    n_params = sum(p.numel() for p in model.net.parameters())
    log(f"{n_params / 1e6:.2f} M embedding params; {steps_per_epoch} steps/epoch, {total} steps")
    real = None
    if a.real:
        from train_student import load_real, real_targets
        rc, rm = load_real(a.real, labels)
        sel = (rm["split"] == 0) & np.isin(rm["kind"], [KIND_POS, 1, 2])
        rtv, rtd, rtb, rw = real_targets(labels, rm, a.alpha)
        ii = np.nonzero(sel)[0]
        # crops stay in host memory (the flow export is several GB); each batch's share is copied over
        real = {"crops": torch.from_numpy(np.ascontiguousarray(rc[ii])).pin_memory(), "tv": torch.from_numpy(rtv[sel]).to(dev),
                "td": torch.from_numpy(rtd[sel]).to(dev), "tb": torch.from_numpy(rtb[sel]).to(dev),
                "w": torch.from_numpy(rw[sel]).float().to(dev)}
        log(f"real-ad crops {a.real}: {len(ii)} train crops mixed into every batch ({len(ii) / (n + len(ii)):.1%})")
    log(f"rotation views: {a.rot}")

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)
    gperm = torch.Generator()
    gperm.manual_seed(a.seed)
    step, hist, ep0 = 0, [], 0
    resume = Path(a.out + ".resume.pt")
    if resume.exists():
        r = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        g.set_state(r["g"].cpu())
        gperm.set_state(r["gperm"].cpu())
        step, hist, ep0 = r["step"], r["hist"], r["epoch"]
        log(f"resumed from {resume} after epoch {ep0}")
    gpu = GpuUtil()
    for ep in range(ep0, a.epochs):
        t0 = time.time()
        perm = torch.randperm(n, generator=gperm)
        batches = [perm[i:i + a.batch] for i in range(0, n, a.batch)]
        if crops_on_gpu:
            src = ((b.to(dev), crops[b.to(dev)]) for b in batches)
        else:
            src = crops.run(batches)
        tot, cnt = 0.0, 0
        for idx, cb in src:
            f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for pg, b0 in zip(opt.param_groups, base):
                pg["lr"] = b0 * f
            btv, btd, btb, bw = tv_t[idx], td_t[idx], tb_t[idx], w_t[idx]
            if real is not None:
                k = max(1, round(len(idx) * len(real["tb"]) / n))
                ri = torch.randint(0, len(real["tb"]), (k,), device=dev, generator=g)
                cb = torch.cat([cb, real["crops"][ri.cpu()].to(dev, non_blocking=True)])
                btv, btd, btb, bw = (torch.cat([u, real[key][ri]]) for u, key in ((btv, "tv"), (btd, "td"), (btb, "tb"), (bw, "w")))
            with torch.no_grad():
                x = train_batch(cb, n_in, g, rot=a.rot).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model.embed(x)
            lv = model.proto_logits(e)
            loss = hier_loss(lv, hier, btv, btd, btb, bw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(idx)
            cnt += len(idx)
            step += 1
            if step % 100 == 0:
                emit(step=step, step_total=total, train_loss=loss.item())
        torch.cuda.synchronize()
        tot = float(tot)
        util, ns = gpu.take()
        v = validate(model, hier, val, n_in)
        gpu.take()  # drop validation samples
        hist.append({"epoch": ep + 1, "loss": tot / cnt, "gpu_util": util, **v})
        log(f"epoch {ep + 1:3d} loss {tot / cnt:.4f} | " + " ".join(f"{k} {x:.3f}" for k, x in v.items())
            + f" | GPU {util:.0f}% ({ns} samples) {time.time() - t0:.1f}s")
        emit(epoch=ep + 1, epoch_total=a.epochs, step=step, step_total=total, loss=tot / cnt, gpu_util=util,
             epoch_s=time.time() - t0, **v)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "g": g.get_state(), "gperm": gperm.get_state(),
                    "step": step, "hist": hist, "epoch": ep + 1}, str(resume) + ".tmp")
        os.replace(str(resume) + ".tmp", resume)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": a.arch, "nv": labels.nv, "input": n_in, "alpha": a.alpha, "epochs": a.epochs,
                "state": model.state_dict(), "history": hist, "n_params": n_params,
                "train_counts": counts.tolist(), "seen_variants": seen_v.tolist(), "n_extra_refs": n_extra,
                "train_sets": a.train_sets, "rot": a.rot, "real": a.real}, out)
    json.dump(hist, open(out.with_suffix(".history.json"), "w"), indent=1)
    utils = [h["gpu_util"] for h in hist if not math.isnan(h["gpu_util"])]
    resume.unlink(missing_ok=True)
    log(f"saved {out}; mean training GPU utilisation {np.mean(utils):.0f}%")


if __name__ == "__main__":
    main()
