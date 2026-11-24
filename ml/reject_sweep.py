"""Tunes a classifier's brand-vs-reject decision on real-ad crops: offsets subtracted from the
unknown-branding and not-branding brand-level logits (equivalently, a bias towards naming a brand).
Tuned on the val split's ads, reported on the test split's ads (ml/real_ads_cls_export.py splits; upright
crops, deskewed when --deskew).

For every (d_unk, d_nb) on the grid: brand right (positives of classifier brands), other branding taken
for branding (any brand or unknown: it is masked), other branding named as a brand (wrong for brand
rules), background taken for not branding. The chosen offsets maximise brand right on val while other
branding taken for branding and background taken for not branding each stay within --tol of the
untuned model on val.

Usage: python ml/reject_sweep.py --ckpt NAME=PATH [...] --real DIR --library L --spend TSV --out OUT.json
           [--deskew NAME ...] [--tol 0.01]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from cls_common import KIND_POS, Hierarchy, Labels, crop_skew, eval_batch, load_checkpoint, rotate_crops, to_float  # noqa: E402
from train_student import load_real, real_targets  # noqa: E402

GRID_UNK = np.arange(0, 8.01, 0.25)
GRID_NB = np.arange(0, 4.01, 0.5)


@torch.no_grad()
def brand_logits(model, crops, n_in, deskew):
    r = 48 if n_in == 48 else 128
    out = []
    for i in range(0, len(crops), 1024):
        x = crops[i:i + 1024]
        if deskew:
            xf = to_float(x)
            xf = rotate_crops(xf, crop_skew(xf))
            x = (xf * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.embed(eval_batch(x, r, n_in))
        out.append(HIER.levels(model.proto_logits(e.float()))[2])
    return torch.cat(out)


def metrics(lb, kind, tb, nb, d_unk, d_nb):
    l = lb.clone()
    l[:, nb] -= d_unk
    l[:, nb + 1] -= d_nb
    p = l.argmax(1)
    pos, unk, foot = kind == KIND_POS, kind == 1, kind == 2
    return {"brand_right": (p[pos] == tb[pos]).float().mean().item(),
            "brand_as_unknown": (p[pos] == nb).float().mean().item(),
            "brand_as_not_branding": (p[pos] == nb + 1).float().mean().item(),
            "other_masked": (p[unk] <= nb).float().mean().item(),
            "other_named_brand": (p[unk] < nb).float().mean().item(),
            "background_ok": (p[foot] == nb + 1).float().mean().item()}


def main():
    global HIER
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--deskew", nargs="*", default=[], help="names whose crops are deskewed first")
    ap.add_argument("--real", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    HIER = Hierarchy(labels, dev)
    nb = labels.nb
    rc, rm = load_real(a.real, labels)
    _, _, tb, _ = real_targets(labels, rm, 0.5)
    sets = {}
    for name, split in (("val", 1), ("test", 2)):
        sel = (rm["split"] == split) & np.isin(rm["kind"], [KIND_POS, 1, 2])
        ii = np.nonzero(sel)[0]
        sets[name] = (torch.from_numpy(np.ascontiguousarray(rc[ii])).to(dev), torch.from_numpy(rm["kind"][sel]).to(dev),
                      torch.from_numpy(tb[sel]).to(dev))
        k = rm["kind"][sel]
        print(f"{name}: {len(ii)} crops (brand {int((k == 0).sum())}, other branding {int((k == 1).sum())}, background {int((k == 2).sum())})")
    res = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        model, ck = load_checkpoint(path, dev)
        lbs = {s: brand_logits(model, d[0], ck["input"], name in a.deskew) for s, d in sets.items()}
        base = {s: metrics(lbs[s], sets[s][1], sets[s][2], nb, 0, 0) for s in sets}
        best = (base["val"]["brand_right"], 0.0, 0.0)
        for du in GRID_UNK:
            for dn in GRID_NB:
                m = metrics(lbs["val"], sets["val"][1], sets["val"][2], nb, du, dn)
                if m["other_masked"] >= base["val"]["other_masked"] - a.tol and m["background_ok"] >= base["val"]["background_ok"] - a.tol \
                        and m["brand_right"] > best[0]:
                    best = (m["brand_right"], float(du), float(dn))
        _, du, dn = best
        tuned = {s: metrics(lbs[s], sets[s][1], sets[s][2], nb, du, dn) for s in sets}
        curve = [{"d_unk": float(d), **metrics(lbs["test"], sets["test"][1], sets["test"][2], nb, d, dn)} for d in GRID_UNK]
        res[name] = {"d_unk": du, "d_nb": dn, "untuned": base, "tuned": tuned, "test_curve_over_d_unk": curve}
        print(f"\n{name}: chosen d_unk {du}, d_nb {dn} (on val)")
        for s in ("val", "test"):
            print(f"  {s:4s} untuned " + " ".join(f"{k} {v:.3f}" for k, v in base[s].items()))
            print(f"  {s:4s} tuned   " + " ".join(f"{k} {v:.3f}" for k, v in tuned[s].items()))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
