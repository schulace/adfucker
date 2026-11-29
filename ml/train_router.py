"""Router segmenter for the mixture-of-experts classifier (reports/moe_plan.md P2b, reports/moe_format.md).

The 1-channel segmenter's head grows to N + 1 softmax channels (seg_model.grow_head: not branding + one per
expert group), initialised so that P(branding) = 1 - P(not branding) equals the old sigmoid exactly. It is
then fine-tuned on the hand-masked real ads with
    loss = L6 (BCE pos_weight 2 + per-logo focal Tversky, train_segmenter.loss_fn, unchanged) on P(branding)
         + --route-weight * routing CE (train_segmenter.router_loss: expert channels renormalised among the
           experts, on the pixels of logos whose brand is in a group, averaged per logo).
Logos of brands outside the groups (unknown branding) and unnamed logos get the branding term only.
Training mirrors the segmenter side of the shipped closed loop (ml/train_joint.py, data/runs/closed_hr_kd):
real-ad train split, batch 8, AdamW 3e-4 with 200 warm-up steps and a cosine decay, photometric jitter only
(no mirroring: logos must not be flipped).

Evaluation on the held-out ads (val_videos.txt + crc32 % 10 == 0, the closed loop's held-out set; neither the
segmenter nor the classifiers trained on them), every epoch and at step 0:
  solo@4 / solo@8 (ml/eval_budget.py evaluate, best threshold of --thresholds), solo@4 for logos < 80 px;
  routing (reports/moe_format.md): a kept region's route r_k = sum P(branding) P(expert k) / sum P(branding)
  over its pixels; for each logo of a grouped brand whose owner region (>= 50 % of the logo) is among the top
  --route-k regions at --route-thr, top-1 / top-2 = the logo's group is the region's first / one of its two
  best experts (route_top1 / route_top2, small = logos < 80 px, route_n = logos counted, route_found = share
  of grouped logos with a kept owner region); oracle_top1 / oracle_top2 route over the logo's own hand mask
  (routing without segmentation errors). Chance is 1/N top-1, 2/N top-2 for balanced groups.

Output dir: ckpt.pt (latest; atomic, .bak of the previous), best.pt (best solo@4 + route_top1), both
{arch, experts, model, groups, ...} (ml/seg_export.py reads them), history.json, previews/epNNN.png (4 held-out
frames: input + hand masks coloured by group | P(branding) | route argmax coloured by group where P(branding)
>= --route-thr | per-region route, top-1 right green / top-2 yellow / wrong red), key=value progress. Resumes.

Usage: python ml/train_router.py --seg SEG.pt --experts N --groups groups_N.json --out DIR
           [--epochs 20] [--steps 400] [--route-weight 0.25] [--eval-only]
       python ml/train_router.py --random-groups OUT.json --experts N [--seed S]
           (a random partition balanced by real-ad training logos, for testing before data/moe/groups_N.json)
       python ml/train_router.py --table OUT.md RUN_DIR [RUN_DIR ...]
           (sweep table, scripts/router_sweep.sh: per run its best epoch (best.pt rule) next to the shipped segmenter)
"""
import argparse
import io
import json
import math
import os
import queue
import random
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from dash import emit  # noqa: E402
from eval_budget import EIGHT, evaluate as budget_eval  # noqa: E402
from real_ads import H, W, labels as frame_labels  # noqa: E402
from real_ads_cls_export import ALIASES  # noqa: E402
from seg_model import branding_logit, load_segmenter  # noqa: E402
from train_segmenter import loss_fn, prep_one, router_loss, to_input  # noqa: E402

PALETTE = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
                    (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200),
                    (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128)], np.uint8)


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def split_of(video, val):
    return 1 if video in val else (2 if zlib.crc32(video.encode()) % 10 == 0 else 0)


def frame_jobs(root, want):
    val = set((root / "val_videos.txt").read_text().split())
    jobs = []
    for f in sorted((root / "ann").glob("*.json")):
        if split_of(f.stem, val) not in want:
            continue
        for fname, entry in sorted(json.loads(f.read_text()).items()):
            p = root / "frames" / f.stem / f"{fname}.png"
            if p.exists():
                jobs.append((f"{f.stem}/{fname}", p, entry))
    return jobs


def group_lut(entry, gob):
    """uint8-indexed int64 [256]: logo id -> group (-1: unknown brand, unnamed, background)."""
    lut = np.full(256, -1, np.int64)
    for j, s in enumerate(entry.get("brand_names", []), start=1):
        if s:
            lut[j] = gob.get(ALIASES.get(s, s), -1)
    return lut


def decode(png, entry, gob):
    """-> x uint8 [H,W,3], y, inst, cell uint8 [H,W], group lut, instance list [(id, size px at 2560, vis)]."""
    x = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    y, inst, insts = frame_labels(entry)
    cell, _, _ = prep_one(y.copy(), inst)
    return x, y, inst, cell if cell is not None else np.zeros_like(inst), group_lut(entry, gob), insts


def load_held(root, gob):
    jobs = frame_jobs(root, {1, 2})
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda j: decode(j[1].read_bytes(), j[2], gob), jobs))
    x, y, inst = (np.stack([g[i] for g in got]) for i in range(3))
    luts = np.stack([g[4] for g in got])
    meta = {"instances": [[f, j, size, "real", vis] for f, g in enumerate(got) for j, size, vis in g[5]]}
    return {"x": x, "y": y, "inst": inst, "lut": luts, "meta": meta, "names": [j[0] for j in jobs]}


class Batches:
    """Training batches decoded in a thread pool from the PNG bytes held in RAM (labels drawn per frame)."""

    def __init__(self, jobs, gob, batch, seed, workers=6, depth=8):
        t0 = time.time()
        self.pngs = [p.read_bytes() for _, p, _ in jobs]  # one sequential pass over the disk
        self.entries = [e for _, _, e in jobs]
        log(f"train frames: {len(jobs)} ({sum(map(len, self.pngs)) / 2**30:.2f} GB of PNG in RAM, {time.time() - t0:.0f} s)")
        self.gob, self.batch = gob, batch
        self.rng = np.random.default_rng(seed)
        self.pool = ThreadPoolExecutor(workers)
        self.q = queue.Queue(depth)
        self.stop = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def one(self, i):
        return decode(self.pngs[i], self.entries[i], self.gob)

    def run(self):
        while not self.stop.is_set():
            idx = self.rng.choice(len(self.pngs), self.batch, replace=False)
            got = list(self.pool.map(self.one, idx))
            x, y, inst, cell = (np.stack([g[i] for g in got]) for i in range(4))
            gt = np.stack([g[4][g[2]] for g in got])  # per-pixel group (-1 none)
            self.q.put((x, y, inst, cell, gt))

    def next(self, dev):
        return tuple(torch.from_numpy(a).to(dev, non_blocking=True) for a in self.q.get())


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def maps(model, x, dev, bs=16):
    """-> P(branding) float16 [F,H,W], expert shares float16 [F,N,H,W] (softmax renormalised over experts)."""
    model.eval()
    pb, ge = [], []
    for i in range(0, len(x), bs):
        lg = model(to_input(torch.from_numpy(x[i:i + bs]).to(dev))).float()[:, :, :H]
        pb.append(torch.sigmoid(branding_logit(lg))[:, 0].half().cpu())
        if lg.shape[1] > 1:
            ge.append(torch.softmax(lg[:, 1:], 1).half().cpu())
    model.train()
    return torch.cat(pb).numpy(), torch.cat(ge).numpy() if ge else None


def routing(pb, ge, held, thr, topk, n):
    """Region routing accuracy (see module docs), plus per-frame region verdicts for the previews."""
    inst, luts, meta = held["inst"], held["lut"], held["meta"]
    size = {(f, j): s for f, j, s, *_ in meta["instances"]}
    st = {k: 0 for k in ("n", "t1", "t2", "sn", "s1", "s2", "grouped", "on", "o1", "o2", "osn", "os1", "os2")}
    verdicts = {}
    for f in range(len(pb)):
        p = pb[f].astype(np.float32)
        g = ge[f].astype(np.float32)
        ids = inst[f]
        lut = luts[f]
        logos = [j for j in np.unique(ids[ids > 0]) if lut[j] >= 0 and (f, int(j)) in size]
        if not logos:
            continue
        lab, nreg = ndimage.label(p >= thr, structure=EIGHT)
        kept = []
        if nreg:
            idx = np.arange(1, nreg + 1)
            area = ndimage.sum_labels(np.ones_like(p), lab, idx)
            peak = ndimage.maximum(p, lab, idx)
            keep = idx[area >= 4]
            kept = keep[np.argsort(-peak[keep - 1])][:topk]
        route = {}
        if len(kept):
            den = ndimage.sum_labels(p, lab, kept)
            num = np.stack([ndimage.sum_labels(p * g[k], lab, kept) for k in range(n)], 1)
            r = num / np.maximum(den, 1e-9)[:, None]
            route = {int(rid): r[i] for i, rid in enumerate(kept)}
        vf = []
        for j in logos:
            grp = int(lut[j])
            small = size[(f, int(j))] < 80
            m = ids == j
            st["grouped"] += 1
            # oracle: route over the hand mask itself
            ro = (p[m][None] * g[:, m]).sum(1)
            o = np.argsort(-ro)
            st["on"] += 1
            st["o1"] += o[0] == grp
            st["o2"] += grp in o[:2]
            if small:
                st["osn"] += 1
                st["os1"] += o[0] == grp
                st["os2"] += grp in o[:2]
            if not route:
                continue
            ov = np.bincount(lab[m], minlength=nreg + 1)
            ov[0] = 0
            s_ = int(ov.argmax())
            if ov[s_] < 0.5 * m.sum() or s_ not in route:
                continue
            o = np.argsort(-route[s_])
            t1, t2 = o[0] == grp, grp in o[:2]
            st["n"] += 1
            st["t1"] += t1
            st["t2"] += t2
            if small:
                st["sn"] += 1
                st["s1"] += t1
                st["s2"] += t2
            vf.append((s_, 0 if t1 else 1 if t2 else 2))
        verdicts[f] = (lab, vf)
    d = lambda a, b: st[a] / max(st[b], 1)
    res = {"route_top1": d("t1", "n"), "route_top2": d("t2", "n"), "route_small_top1": d("s1", "sn"), "route_small_top2": d("s2", "sn"),
           "route_n": st["n"], "route_small_n": st["sn"], "route_found": d("n", "grouped"),
           "oracle_top1": d("o1", "on"), "oracle_top2": d("o2", "on"), "oracle_small_top1": d("os1", "osn"), "oracle_small_top2": d("os2", "osn"),
           "grouped_logos": st["grouped"]}
    return res, verdicts


def evaluate(model, held, a, dev):
    t0 = time.time()
    pb, ge = maps(model, held["x"], dev)
    rows = budget_eval(pb, held["inst"], held["meta"], a.thresholds, [4, 8], 4)
    res = {}
    for K in (4, 8):
        best = max((r for r in rows if r["budget"] == K), key=lambda r: r["solo"])
        res[f"solo{K}"] = best["solo"]
        res[f"solo{K}_thr"] = best["thr"]
        if K == 4:
            n1, n2 = best["0-40"][1], best["40-80"][1]
            res["solo4_small"] = ((best["solo_0-40"] or 0) * n1 + (best["solo_40-80"] or 0) * n2) / max(n1 + n2, 1)
            res["recall4"] = best["recall50"]
            res["segs4"] = best["segs_per_frame"]
    verdicts = {}
    if ge is not None:
        r, verdicts = routing(pb, ge, held, a.route_thr, a.route_k, a.experts)
        res.update(r)
    res["eval_s"] = time.time() - t0
    return res, (pb, ge, verdicts)


def preview(held, pb, ge, verdicts, picks, thr):
    rows = []
    for f in picks:
        x, ids, lut = held["x"][f], held["inst"][f], held["lut"][f]
        gt = lut[ids]
        a = x.copy()
        on = gt >= 0
        a[on] = (a[on] * 0.4 + PALETTE[gt[on] % len(PALETTE)] * 0.6).astype(np.uint8)
        unk = (ids > 0) & ~on
        a[unk] = (a[unk] * 0.4 + 255 * 0.6).astype(np.uint8)  # unknown brand: white
        p = (np.clip(pb[f].astype(np.float32), 0, 1) * 255).astype(np.uint8)
        b = np.repeat(p[..., None], 3, 2)
        am = ge[f].astype(np.float32).argmax(0)
        c = x // 3
        m = pb[f] >= thr
        c[m] = PALETTE[am[m] % len(PALETTE)]
        d = x // 2
        lab, vf = verdicts.get(f, (None, []))
        for s_, v in vf:
            d[lab == s_] = [(0, 220, 0), (255, 220, 0), (255, 0, 0)][v]
        row = np.concatenate([a, b, c, d], 1)
        im = Image.fromarray(row)
        ImageDraw.Draw(im).text((3, 2), held["names"][f], fill="white")
        rows.append(np.asarray(im))
    head = Image.new("RGB", (4 * W, 14), "black")
    ImageDraw.Draw(head).text((3, 1), "input + hand masks by group (white: unknown brand) | P(branding) | route argmax where P >= thr | "
                              "regions: top-1 right green, top-2 yellow, wrong red", fill="white")
    return Image.fromarray(np.concatenate([np.asarray(head)] + rows, 0))


# ---------------------------------------------------------------- groups

def random_groups(root, n, seed, out):
    """A random partition of the classifier's brands into n groups balanced by real-ad training logos."""
    brands = json.loads(Path("data/models/stage2_closed_hr_kd/head.json").read_text())["brands"]
    cnt = {b: 0 for b in brands}
    for _, _, e in frame_jobs(root, {0}):
        for s in e.get("brand_names", []):
            s = ALIASES.get(s, s) if s else None
            if s in cnt:
                cnt[s] += 1
    rng = random.Random(seed)
    order = brands[:]
    rng.shuffle(order)
    order.sort(key=lambda b: -cnt[b])  # stable: random among equal counts
    load = [0] * n
    gob = {}
    for b in order:
        k = min(range(n), key=lambda i: (load[i], rng.random()))
        gob[b] = k
        load[k] += max(cnt[b], 1)
    doc = {"n_groups": n, "brands": brands, "group_of_brand": {b: gob[b] for b in brands},
           "method": f"TEMPORARY random partition (seed {seed}), balanced by real-ad training logos; for testing the router "
                     "before ml/moe_partition.py writes data/moe/groups_N.json", "stats": {"train_logos_per_group": load}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1))
    log(f"{out}: {n} groups, train logos per group {load}")


# ---------------------------------------------------------------- training

def table(out, runs):
    """Markdown table: per run dir, the shipped segmenter (init/eval_source_1ch.json) and the best epoch of
    history.json by the best.pt rule (solo@4 + route top-1); runs without a finished epoch are listed as pending."""
    pct = lambda v: f"{100 * v:.1f}" if isinstance(v, (int, float)) else "-"
    lines = ["| N | groups | epoch | solo@4 (shipped) | solo@8 (shipped) | solo@4 <80 px (shipped) | route top-1 | top-2 | "
             "top-1 <80 px | top-2 <80 px | oracle top-1 / top-2 | chance top-1 / top-2 |", "|" + "---|" * 12]
    for d in map(Path, runs):
        hp = d / "history.json"
        ref = json.loads((d / "init" / "eval_source_1ch.json").read_text()) if (d / "init" / "eval_source_1ch.json").exists() else {}
        hist = [h for h in json.loads(hp.read_text()) if h["epoch"] > 0] if hp.exists() else []
        ck = d / "ckpt.pt"
        n, gname = "?", "?"
        args = None
        if ck.exists():
            args = torch.load(ck, map_location="cpu", weights_only=False)["args"]
        elif (d / "init" / "eval.json").exists():
            args = json.loads((d / "init" / "eval.json").read_text())["args"]
        if args:
            n, gname = args["experts"], Path(args["groups"]).name
        if not hist:
            lines.append(f"| {n} | {gname} | pending | {pct(ref.get('solo4'))} | {pct(ref.get('solo8'))} | {pct(ref.get('solo4_small'))} |" + " - |" * 6)
            continue
        b = max(hist, key=lambda h: h["solo4"] + h["route_top1"])
        lines.append(f"| {n} | {gname} | {b['epoch']}/{len(hist)} | {pct(b['solo4'])} ({pct(ref.get('solo4'))}) | {pct(b['solo8'])} ({pct(ref.get('solo8'))}) | "
                     f"{pct(b['solo4_small'])} ({pct(ref.get('solo4_small'))}) | {pct(b['route_top1'])} | {pct(b['route_top2'])} | "
                     f"{pct(b['route_small_top1'])} | {pct(b['route_small_top2'])} | {pct(b['oracle_top1'])} / {pct(b['oracle_top2'])} | "
                     f"{pct(1 / n) if isinstance(n, int) else '-'} / {pct(min(1, 2 / n)) if isinstance(n, int) else '-'} |")
    doc = ("Router segmenter sweep (ml/train_router.py; routing per reports/moe_format.md, held-out real ads, "
           "logos of grouped brands whose region is among the top-8 at threshold 0.3; solo@K at the best threshold). "
           "Chance assumes balanced groups.\n\n" + "\n".join(lines) + "\n")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(doc)
    print(doc)


def save_atomic(obj, path, bak=False):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    if bak and Path(path).exists():
        os.replace(path, str(path) + ".bak")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--seg", help="1-channel segmenter (grown) or router checkpoint")
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--table", nargs="+", metavar=("OUT.md", "RUN_DIR"), help="write the sweep table of RUN_DIRs and exit")
    ap.add_argument("--groups", help="groups_N.json (reports/moe_format.md)")
    ap.add_argument("--out")
    ap.add_argument("--random-groups", help="write a random balanced groups file here and exit")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--route-tap", type=int, default=0, choices=[0, 2, 4, 8, 16],
                    help="> 0: extra zero-initialised routing head on the decoder at 1/T resolution (seg_model.Segmenter)")
    ap.add_argument("--head-lr-mult", type=float, default=10.0, help="lr multiplier for the head (the new expert rows)")
    ap.add_argument("--route-weight", type=float, default=0.25, help="lambda: loss = L6 + lambda * routing CE")
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--route-thr", type=float, default=0.3, help="region threshold for routing (run2: --seg-threshold 0.3)")
    ap.add_argument("--route-k", type=int, default=8, help="regions kept per frame for routing (run2: --top-segments 8)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    if a.table:
        table(a.table[0], a.table[1:])
        return
    assert a.experts >= 2, "--experts N (>= 2)"
    if a.random_groups:
        random_groups(root, a.experts, a.seed, a.random_groups)
        return
    # segmenter loss settings of seg_l6_aug / the closed loop (L6: per-logo focal Tversky)
    a.tversky, a.tversky_weight, a.alpha, a.beta, a.inst_gamma, a.focal_gamma = "instance", 1.0, 0.3, 0.7, 0.75, 0.0
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    groups = json.loads(Path(a.groups).read_text())
    assert groups["n_groups"] == a.experts, f"{a.groups} has {groups['n_groups']} groups, --experts {a.experts}"
    gob = groups["group_of_brand"]
    log(f"groups {a.groups}: {groups.get('method', '')[:120]}")

    t0 = time.time()
    held = load_held(root, gob)
    log(f"held-out frames: {len(held['x'])}, logos {len(held['meta']['instances'])} ({time.time() - t0:.0f} s)")
    grouped = [f for f in range(len(held["x"])) if (held["lut"][f][held["inst"][f]] >= 0).any()]  # previews: frames with grouped logos
    picks = [grouped[i] for i in np.linspace(0, len(grouped) - 1, 4).astype(int)]

    ck0 = torch.load(a.seg, map_location="cpu", weights_only=False)
    model = load_segmenter(ck0, a.experts, a.route_tap).to(dev)
    log(f"segmenter {a.seg} -> router with {a.experts} experts ({sum(p.numel() for p in model.parameters())} parameters)")

    def state(extra):
        return {"arch": model.arch, "experts": a.experts, "route_tap": model.route_tap, "model": model.state_dict(), "groups": groups, "source": a.seg, "args": vars(a), **extra}

    if a.eval_only:
        if not load_segmenter(ck0).experts:  # the 1-channel source as it ships, for the sanity check
            r1, _ = evaluate(load_segmenter(ck0).to(dev), held, a, dev)
            emit(model="source_1ch", **r1)
            (out / "eval_source_1ch.json").write_text(json.dumps(r1, indent=1))
        res, (pb, ge, vd) = evaluate(model, held, a, dev)
        emit(**res)
        (out / "eval.json").write_text(json.dumps({"args": vars(a), **res}, indent=1))
        preview(held, pb, ge, vd, picks, a.route_thr).save(out / "previews" / "eval.png")
        return

    head = [p for n, p in model.named_parameters() if n.startswith(("head.", "route."))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("head.", "route."))]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * a.head_lr_mult}], weight_decay=0.01)
    base = [a.lr, a.lr * a.head_lr_mult]
    total = a.epochs * a.steps
    pos_weight = torch.tensor(a.pos_weight, device=dev)
    hist, ep0, step, best = [], 0, 0, -1.0
    ck = out / "ckpt.pt"
    if ck.exists():
        r = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        hist, ep0, step, best = r["hist"], r["epoch"], r["step"], r["best"]
        torch.set_rng_state(r["rng"].cpu())  # loaded onto the GPU with the checkpoint; set_rng_state takes a CPU ByteTensor
        log(f"resumed after epoch {ep0} (step {step})")
    else:
        res, (pb, ge, vd) = evaluate(model, held, a, dev)
        emit(epoch=0, epoch_total=a.epochs, step=0, step_total=total, **res)
        preview(held, pb, ge, vd, picks, a.route_thr).save(out / "previews" / "ep000.png")
        hist.append({"epoch": 0, "step": 0, **res})
    if ep0 >= a.epochs:
        log("already done")
        return
    batches = Batches(frame_jobs(root, {0}), gob, a.batch, a.seed + ep0)
    for ep in range(ep0, a.epochs):
        te = time.time()
        sums = np.zeros(5)
        wait = 0.0
        for _ in range(a.steps):
            f = min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * f
            tw = time.time()
            xb, yb, ib, cb8, gt = batches.next(dev)
            wait += time.time() - tw
            B = xb.shape[0]
            img = xb.permute(0, 3, 1, 2).float() / 255
            u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)
            fc, fg, fch = u(0.75, 1.25), u(0.8, 1.2), torch.empty(B, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
            m = img.mean((1, 2, 3), keepdim=True)
            img = (((img - m) * fc + m) * fg * fch).clamp(0, 1)
            logits = model(torch.nn.functional.pad(img - 0.5, (0, 0, 0, 384 - H)))[:, :, :H]
            cover = (yb.float() / 250.0).clamp(max=1.0)[:, None]
            valid = (yb != 255).float()[:, None]
            seg_loss, bce, tv = loss_fn(branding_logit(logits), cover, valid, pos_weight, a, None, cb8.long()[:, None])
            rl, nlog = router_loss(logits, gt, ib.long())
            loss = seg_loss + a.route_weight * rl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            sums += [loss.item(), bce.item(), tv.item(), rl.item(), nlog]
            if step % 50 == 0:
                emit(step=step, step_total=total, train_loss=loss.item(), train_route=rl.item())
        L = sums / a.steps
        el = time.time() - te
        res, (pb, ge, vd) = evaluate(model, held, a, dev)
        score = res["solo4"] + res["route_top1"]
        rec = {"epoch": ep + 1, "step": step, "loss": L[0], "bce": L[1], "tversky": L[2], "route_ce": L[3], "route_logos_per_step": L[4],
               "seconds": el, "step_ms": 1000 * el / a.steps, "data_wait_ms": 1000 * wait / a.steps, **res}
        hist.append(rec)
        emit(epoch=ep + 1, epoch_total=a.epochs, **{k: v for k, v in rec.items() if k != "epoch"})
        preview(held, pb, ge, vd, picks, a.route_thr).save(out / "previews" / f"ep{ep + 1:03d}.png")
        st = state({"opt": opt.state_dict(), "hist": hist, "epoch": ep + 1, "step": step, "best": max(best, score), "rng": torch.get_rng_state(), "val": res})
        if score > best:
            best = score
            save_atomic(st, out / "best.pt")
        save_atomic(st, ck, bak=True)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
    batches.stop.set()
    log(f"done; best solo@4 + route top-1 {best:.3f}")


if __name__ == "__main__":
    main()
