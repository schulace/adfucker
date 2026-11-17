"""Trains a stage-2 brand classifier (embedding + prototypes, hierarchical loss) on the crop
shards of ml/cls_data.py. All crops live in GPU memory as uint8; resizing (mixed resolution)
and augmentation run on the GPU.

Usage: python train_classifier.py --cache C --arch dino|mnv3|resnet [--input N] [--alpha A]
           [--epochs 30] [--batch 512] [--out C/ckpt/NAME.pt] --library L --spend TSV
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cls_common import (KIND_POS, MODELS, SIZES, Classifier, GpuUtil, Hierarchy, Labels, embed_all, hier_loss,
                        load_shards, log, train_batch)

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
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    n_in = a.input or MODELS[a.arch][1]
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)

    cache = Path(a.cache)
    tr = load_shards([cache / s for s in a.train_sets])
    va = load_shards([cache / a.val_set])
    n_extra = 0
    if a.extra_refs:
        rz = np.load(a.extra_refs)
        n_extra = len(rz["variant"])
        tr["crops"] = np.concatenate([tr["crops"], rz["crops"]])
        tr["variant"] = np.concatenate([tr["variant"], rz["variant"].astype(tr["variant"].dtype)])
        tr["kind"] = np.concatenate([tr["kind"], np.full(n_extra, KIND_POS, tr["kind"].dtype)])
        log(f"+ {n_extra} rendered template views from {a.extra_refs}")
    tv, td, tb = labels.targets(tr["kind"], tr["variant"])
    w = labels.sample_weights(tr["kind"], tr["variant"], a.alpha)
    n = len(tv)
    counts = np.bincount(tr["kind"], minlength=4)
    pos = tr["kind"] == KIND_POS
    n_syn = len(pos) - n_extra  # variants seen in synth clips (rendered views cover all)
    seen_v = np.unique(tr["variant"][:n_syn][pos[:n_syn]])
    log(f"train: {n} crops (pos {counts[0]}, unknown {counts[1]}, footage {counts[2]}, look-alike {counts[3]}); "
        f"variants seen {len(seen_v)}/{labels.nv}, designs {len(np.unique(labels.v2d[seen_v]))}/{labels.nd}, "
        f"brands {len(np.unique(labels.v2b[seen_v]))}/{labels.nb}; val {len(va['kind'])} crops")
    crops = torch.from_numpy(tr["crops"])
    crops_on_gpu = crops.numel() / 1e9 <= a.gpu_crops_gb
    crops = crops.to(dev) if crops_on_gpu else crops.pin_memory()
    tv_t, td_t, tb_t = (torch.from_numpy(t).to(dev) for t in (tv, td, tb))
    w_t = torch.from_numpy(w).float().to(dev)
    _, _, vtb = labels.targets(va["kind"], va["variant"])
    val = {"crops": torch.from_numpy(va["crops"]).to(dev), "tb": torch.from_numpy(vtb).to(dev),
           "kind_t": torch.from_numpy(va["kind"]).to(dev), "jit_t": torch.from_numpy(va["jit"]).to(dev)}
    log(f"training crops {crops.numel() / 1e9:.2f} GB {'on the GPU' if crops_on_gpu else 'in pinned host memory'}, "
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

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)
    gpu = GpuUtil()
    step = 0
    hist = []
    for ep in range(a.epochs):
        t0 = time.time()
        perm = torch.randperm(n, device=dev, generator=g)
        tot, cnt = 0.0, 0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for pg, b0 in zip(opt.param_groups, base):
                pg["lr"] = b0 * f
            with torch.no_grad():
                cb = crops[idx] if crops_on_gpu else crops[idx.cpu()].pin_memory().to(dev, non_blocking=True)
                x = train_batch(cb, n_in, g).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model.embed(x)
            lv = model.proto_logits(e)
            loss = hier_loss(lv, hier, tv_t[idx], td_t[idx], tb_t[idx], w_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            cnt += len(idx)
            step += 1
        torch.cuda.synchronize()
        util, ns = gpu.take()
        v = validate(model, hier, val, n_in)
        gpu.take()  # drop validation samples
        hist.append({"epoch": ep + 1, "loss": tot / cnt, "gpu_util": util, **v})
        log(f"epoch {ep + 1:3d} loss {tot / cnt:.4f} | " + " ".join(f"{k} {x:.3f}" for k, x in v.items())
            + f" | GPU {util:.0f}% ({ns} samples) {time.time() - t0:.1f}s")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": a.arch, "nv": labels.nv, "input": n_in, "alpha": a.alpha, "epochs": a.epochs,
                "state": model.state_dict(), "history": hist, "n_params": n_params,
                "train_counts": counts.tolist(), "seen_variants": seen_v.tolist(), "n_extra_refs": n_extra,
                "train_sets": a.train_sets}, out)
    json.dump(hist, open(out.with_suffix(".history.json"), "w"), indent=1)
    utils = [h["gpu_util"] for h in hist if not math.isnan(h["gpu_util"])]
    log(f"saved {out}; mean training GPU utilisation {np.mean(utils):.0f}%")


if __name__ == "__main__":
    main()
