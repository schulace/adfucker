"""Rotation test of stage-2 classifiers (FUTURE_WORK §3): brand top-1 and reject accuracy on crops shown
upright and rotated by U(0, 360) deg (fixed seed), fed to the classifier directly or after the
gradient-histogram deskew (cls_common.crop_skew, as train_student.py --rot deskew).

Test crops: real-ad crops of the held-out ads (ml/real_ads_cls_export.py, splits val + test: brand
positives, other branding, background) and the synthetic validation crops (cls_val_fg shards, clean views).
Rotated results are also bucketed by the rotation's distance from upright (|angle| folded to 0-180 deg).

Usage: python ml/rot_cls_eval.py --ckpt NAME=PATH [NAME=PATH ...] --real DIR --cache C --library L
           --spend TSV --out OUT.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from cls_common import (KIND_POS, Hierarchy, Labels, crop_skew, eval_batch, load_checkpoint, load_shards,  # noqa: E402
                        rotate_crops, to_float)
from train_student import load_real, real_targets  # noqa: E402

BUCKETS = [(0, 30), (30, 60), (60, 120), (120, 150), (150, 181)]


@torch.no_grad()
def predict(model, hier, crops_u8, ang, deskew, n_in=48):
    r = 48 if n_in == 48 else 128  # students see 48 px crops; teachers (112 px input) the full 128 px crop
    """Brand-level argmax of crops (uint8 [N,S,S,3] on the GPU) rotated by ang (radians; None = upright),
    optionally deskewed."""
    out = []
    for i in range(0, len(crops_u8), 1024):
        x = to_float(crops_u8[i:i + 1024])
        a = torch.zeros(len(x), device=x.device) if ang is None else ang[i:i + 1024]
        if deskew:
            a = a + crop_skew(rotate_crops(x, a))
        if deskew or ang is not None:
            x = rotate_crops(x, a)
        x = (x * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.embed(eval_batch(x, r, n_in))
        _, _, lb = hier.levels(model.proto_logits(e.float()))
        out.append(lb.argmax(1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--val-set", default="cls_val_fg")
    ap.add_argument("--hand-only", action="store_true", help="only hand-masked crops (meta offset 0) of a flow export")
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)
    nb = labels.nb

    rc, rm = load_real(a.real, labels)
    sel = np.isin(rm["split"], [1, 2]) & np.isin(rm["kind"], [KIND_POS, 1, 2])
    if a.hand_only and "offset" in rm:
        sel &= rm["offset"] == 0
    _, _, rtb, _ = real_targets(labels, rm, 0.5)
    real = {"crops": torch.from_numpy(np.ascontiguousarray(rc[np.nonzero(sel)[0]])).to(dev),
            "tb": torch.from_numpy(rtb[sel]).to(dev), "kind": torch.from_numpy(rm["kind"][sel]).to(dev)}
    va = load_shards([Path(a.cache) / a.val_set])
    clean = va["jit"] == 0
    _, _, vtb = labels.targets(va["kind"], va["variant"])
    syn = {"crops": torch.from_numpy(va["crops"][clean]).to(dev), "tb": torch.from_numpy(vtb[clean]).to(dev),
           "kind": torch.from_numpy(va["kind"][clean]).to(dev)}
    g = torch.Generator(device=dev)
    g.manual_seed(2024)
    angs = {k: torch.rand(len(d["crops"]), device=dev, generator=g) * 2 * math.pi for k, d in (("real", real), ("syn", syn))}
    print(f"real held-out crops {len(real['crops'])} (pos {int((real['kind'] == 0).sum())}), synthetic val crops {len(syn['crops'])}", flush=True)

    res = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        model, ck = load_checkpoint(path, dev)
        n_in = ck["input"]
        r = {}
        for cond, rotated in (("upright", False), ("rotated", True)):
            for prep in ("direct", "deskew"):
                key = f"{cond}/{prep}"
                m = {}
                for set_name, d in (("real", real), ("syn", syn)):
                    ang = angs[set_name] if rotated else None
                    p = predict(model, hier, d["crops"], ang, prep == "deskew", n_in)
                    pos = d["kind"] == KIND_POS
                    m[f"{set_name}_brand"] = (p[pos] == d["tb"][pos]).float().mean().item()
                    if set_name == "real":
                        m["real_unk_ok"] = (p[d["kind"] == 1] <= nb).float().mean().item()
                        m["real_foot_ok"] = (p[d["kind"] == 2] == nb + 1).float().mean().item()
                    else:
                        m["syn_reject"] = (p[~pos] == d["tb"][~pos]).float().mean().item()
                    if rotated:
                        dist = (angs[set_name] * 180 / math.pi) % 360
                        dist = torch.minimum(dist, 360 - dist)
                        for lo, hi in BUCKETS:
                            b = pos & (dist >= lo) & (dist < hi)
                            m[f"{set_name}_brand_{lo}-{min(hi, 180)}"] = (p[b] == d["tb"][b]).float().mean().item()
                r[key] = m
                print(f"{name:18s} {key:16s} " + " ".join(f"{k} {v:.3f}" for k, v in m.items() if "-" not in k), flush=True)
        res[name] = r
    Path(a.out).write_text(json.dumps(res, indent=1))

    md = ["| classifier | condition | real brand | real other-branding ok | real background ok | synthetic brand | synthetic reject |",
          "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        for key, m in r.items():
            md.append(f"| {name} | {key} | {m['real_brand']:.3f} | {m['real_unk_ok']:.3f} | {m['real_foot_ok']:.3f} | {m['syn_brand']:.3f} | {m['syn_reject']:.3f} |")
    md += ["", "Rotated, real brand top-1 by rotation away from upright (deg):", "",
           "| classifier | prep | " + " | ".join(f"{lo}-{min(hi, 180)}" for lo, hi in BUCKETS) + " |", "|---|---" + "|---" * len(BUCKETS) + "|"]
    for name, r in res.items():
        for prep in ("direct", "deskew"):
            m = r[f"rotated/{prep}"]
            md.append(f"| {name} | {prep} | " + " | ".join(f"{m[f'real_brand_{lo}-{min(hi, 180)}']:.3f}" for lo, hi in BUCKETS) + " |")
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
