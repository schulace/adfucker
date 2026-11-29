"""Recall vs classifier budget for stage-1 segmenter checkpoints.

The classifier costs one call per proposed segment (crops are resized to a fixed size), so the
segmenter's useful "precision" is segments per frame, not pixel precision. For each checkpoint and
each probability threshold this: labels connected segments (8-connected, >= --min-area net px),
scores each by its max probability, keeps the top K per frame (K in --budgets, 0 = all), and
reports instance recall (>= 50 % of an instance's pixels inside kept segments) overall and by size,
plus the mean number of kept segments per frame (= classifier calls per frame).

Multi-logo segments (the classifier was trained on one logo per crop): a logo "belongs" to the
segment holding the most of its pixels, if that is >= 50 % of them. Reported: merged = share of kept
segments that hold >= 2 logos; solo recall = share of logos that belong to a kept segment holding no
other logo (the recall a one-logo-per-crop classifier can use); mean kept segment area (net px at
640x360) and share of the frame covered by kept segments.

Usage: python eval_budget.py --pack ../data/real_ads/packs/real_val_abl CKPT.pt [CKPT.pt ...]
           [--thresholds 0.1 0.2 0.3 0.4 0.5] [--budgets 1 2 4 8 16 32 0] [--out results.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from seg_model import branding_prob, load_segmenter
from train_segmenter import SIZE_BINS, load_pack, to_input

EIGHT = np.ones((3, 3), bool)


@torch.no_grad()
def probs(model, x, device):
    out = np.empty(x.shape[:3], np.float16)
    for i in range(0, len(x), 16):
        xb = torch.from_numpy(x[i : i + 16]).to(device)
        p = branding_prob(model(to_input(xb)).float())[:, 0, : x.shape[1]]  # router: 1 - P(not branding)
        out[i : i + 16] = p.cpu().numpy()
    return out


def evaluate(P, inst, meta, thresholds, budgets, min_area):
    sizes = {(f, j): size for f, j, size, *_ in meta["instances"]}
    tot = {(f, j): None for f, j, *_ in meta["instances"]}
    inst_area = {}
    for f in range(len(inst)):
        a = np.bincount(inst[f].ravel(), minlength=256)
        for j in np.nonzero(a[1:])[0] + 1:
            if (f, int(j)) in tot:
                inst_area[(f, int(j))] = int(a[j])
    keys = [k for k in tot if k in inst_area]
    fkeys = {}
    for k in keys:
        fkeys.setdefault(k[0], []).append(k)
    npx = P.shape[1] * P.shape[2]
    res = []
    for t in thresholds:
        hits = {b: {} for b in budgets}
        solo = {b: {} for b in budgets}
        nseg = {b: 0 for b in budgets}
        nmerged = {b: 0 for b in budgets}
        segarea = {b: 0 for b in budgets}
        for f in range(len(P)):
            on = P[f] >= t
            lab, n = ndimage.label(on, structure=EIGHT)
            if n:
                idx = np.arange(1, n + 1)
                area = ndimage.sum_labels(np.ones_like(lab), lab, idx)
                score = ndimage.maximum(P[f].astype(np.float32), lab, idx)
                keep = idx[area >= min_area]
                order = keep[np.argsort(-score[keep - 1])]
            else:
                area = np.zeros(0)
                order = np.zeros(0, int)
            ids = inst[f]
            fk = fkeys.get(f, [])
            # owner segment of each logo: the segment holding most of its pixels, if >= 50 %
            owner = {}
            if n and fk:
                m = (lab > 0) & (ids > 0)
                pair = np.bincount(lab[m].astype(np.int64) * 256 + ids[m], minlength=(n + 1) * 256).reshape(n + 1, 256)
                for k in fk:
                    s_ = int(pair[:, k[1]].argmax())
                    if pair[s_, k[1]] >= 0.5 * inst_area[k]:
                        owner[k] = s_
            for b in budgets:
                sel = order if b == 0 else order[:b]
                nseg[b] += len(sel)
                segarea[b] += float(area[sel - 1].sum()) if len(sel) else 0.0
                m = np.isin(lab, sel) if len(sel) else np.zeros_like(on)
                cov = np.bincount(ids[m].ravel(), minlength=256)
                selset = set(int(v) for v in sel)
                per_seg = {}
                for k, s_ in owner.items():
                    if s_ in selset:
                        per_seg[s_] = per_seg.get(s_, 0) + 1
                nmerged[b] += sum(c >= 2 for c in per_seg.values())
                for k in fk:
                    hits[b][k] = cov[k[1]] / inst_area[k] >= 0.5
                    solo[b][k] = k in owner and owner[k] in selset and per_seg[owner[k]] == 1
        for b in budgets:
            row = {"thr": t, "budget": b, "segs_per_frame": nseg[b] / len(P),
                   "recall50": float(np.mean([hits[b][k] for k in keys])),
                   "solo": float(np.mean([solo[b][k] for k in keys])),
                   "merged": nmerged[b] / max(nseg[b], 1),
                   "seg_area": segarea[b] / max(nseg[b], 1),
                   "coverage": segarea[b] / (len(P) * npx)}
            for lo, hi in SIZE_BINS:
                ks = [k for k in keys if lo <= sizes[k] < hi]
                key = f"{lo}-{hi}" if hi < 1e9 else f">={lo}"
                row[key] = (float(np.mean([hits[b][k] for k in ks])) if ks else None, len(ks))
                row["solo_" + key] = float(np.mean([solo[b][k] for k in ks])) if ks else None
            res.append(row)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--budgets", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 0])
    ap.add_argument("--min-area", type=int, default=4, help="net px (640x360); 64 full-frame px at 2560x1440")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    pack = Path(a.pack)
    x, y, inst, meta = load_pack(pack.parent, pack.name, inst=True)
    allres = {}
    for c in a.ckpts:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        model = load_segmenter(ck)
        model = model.to(a.device).eval()
        P = probs(model, x, a.device)
        res = evaluate(P, inst, meta, a.thresholds, a.budgets, a.min_area)
        allres[Path(c).stem] = {"epoch": ck.get("epoch"), "rows": res}
        print(f"\n{Path(c).stem} (epoch {ck.get('epoch')})")
        print("thr   K    seg/fr  recall  solo    merged  seg_px  cover   0-40 40-80 80-200 >=200 (solo)")
        for r in res:
            sz = " ".join(f"{r['solo_' + k]:5.0%}" if r["solo_" + k] is not None else "   - " for k in ("0-40", "40-80", "80-200", ">=200"))
            print(f"{r['thr']:.2f}  {r['budget'] or 'all':<4} {r['segs_per_frame']:6.1f}  {r['recall50']:5.1%}  {r['solo']:5.1%}  "
                  f"{r['merged']:5.1%}  {r['seg_area']:6.0f}  {r['coverage']:5.1%}  {sz}")
    if a.out:
        Path(a.out).write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
