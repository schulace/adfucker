"""Routable brand groups for the mixture-of-experts classifier: brands partitioned by what the crop router
(ml/train_crop_router.py) confuses, so that brands it cannot tell apart share a group (and an expert).

The stand-in groups (data/moe/standin, ml/moe_partition.py) cluster brands by the *classifier teacher's*
confusion: they put brands the 1.6 M classifier confuses together. Here the affinity comes from the *router*
instead, i.e. from what a cheap 48 px CNN finds similar, which is what routing accuracy depends on:
  1. a crop router on the partition crops: --router-n 133 = the brand-level router (r16 kd trained on the identity
     partition, one group per brand, --identity; a 48 px brand classifier at router capacity), used for every N.
     (A router of a coarser partition is NOT usable: its confusion is constant within each of its groups, and the
     clustering then just reproduces the partition it was trained on, which is what the first attempt did.) Crops (as moe_partition.py: real flow crops of the train split + a rendered view set;
     never the held-out ads), deskewed and area-downscaled to 48 px as at run time;
  2. route confusion lifted to brands: Cr[b, c] = mean route probability of brand b's crops to c's source group,
     shared over that group's brands (so a row sums to 1; with the identity source it is the brand confusion itself);
     symmetrised;
  3. router-embedding similarity: cosine of the brands' mean embeddings, clipped at 0 and squared;
  4. A = mix * Cr / mean + (1 - mix) * E / mean (off the diagonal), then the spectral embedding and the balanced
     k-means of moe_partition.py, with the same balance weights (partition-crop counts x spend ^ alpha, cap
     1 + slack, floor min-load), keeping the restart with the most within-group affinity.
Stats per N: the teacher's (stand-in classifier's) between-brand errors that stay within a group, for these
groups and for the source groups (and random groups of the same sizes): routable groups pack confusable brands
into one expert, which this share measures; the router's own within-group confusion share.

--table: the comparison table (regions + clean, top-1 / top-2, < 80 px, 2nd-expert share, oracle, teacher errors
within group) of several partitions' crop-router runs (ml/train_crop_router.py --eval outputs).

Usage: python ml/moe_partition_routable.py --identity data/moe/brands      (groups_133.json, one group per brand)
       python ml/moe_partition_routable.py --runs-dir data/runs/crop_router_brand --source data/moe/brands --router-n 133
           --out-dir data/moe/routable [--n 2 4 8 16 32] [--router r16_kd]
       python ml/moe_partition_routable.py --table OUT.md --runs LABEL=RUN_DIR=GROUPS_DIR ...
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cls_common import Hierarchy, Labels, log
from moe_common import brand_logits, load_classifier, load_groups
from moe_partition import balanced_kmeans, collect, sample_counts, share_within, spectral_embedding, within
from train_crop_router import ORACLE, deskew48, load_router

PART = {"real": "data/real_ads/cls_export_flow", "real_splits": "0", "real_hand_only": False,
        "views": ["brandmask-ml/moe_smoke/views_val4"], "cache": "", "val_set": ""}


def teacher_hard_confusion(labels, crops, brands, dev, oracle=ORACLE):
    """Hard brand confusion counts [nb, nb] of the stand-in classifier on the partition crops."""
    teacher, info = load_classifier(oracle, dev)
    hier = Hierarchy(labels, dev)
    pred = torch.cat([brand_logits(teacher, hier, torch.from_numpy(crops[i:i + 8192]).to(dev), info["input"],
                                   info["rot"] == "deskew").argmax(1).cpu() for i in range(0, len(crops), 8192)]).numpy()
    C = np.zeros((labels.nb, labels.nb + 2))
    np.add.at(C, (brands, pred), 1)
    return C[:, :labels.nb], float((pred == brands).mean())


def random_share(M, lab, k, rng, reps=200):
    sizes = np.bincount(lab, minlength=k)
    return float(np.mean([share_within(M, rng.permutation(np.repeat(np.arange(k), sizes))) for _ in range(reps)]))


def partition(a):
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    nb = labels.nb
    pa = argparse.Namespace(**PART)
    pa.real, pa.views = a.real, a.views
    crops, brands, src = collect(pa, labels, dev)
    log(f"partition crops {len(crops)}: " + "; ".join(src))
    x = torch.cat([deskew48(torch.from_numpy(np.ascontiguousarray(crops[i:i + 4096])).to(dev)) for i in range(0, len(crops), 4096)])
    Chard, t_top1 = teacher_hard_confusion(labels, crops, brands, dev)
    log(f"stand-in classifier top-1 on the partition crops {t_top1:.3f}")
    counts, csrc = sample_counts(argparse.Namespace(count_pack=[]), labels, brands)
    w = np.maximum(counts, 1) * labels.spend ** a.alpha
    w = w / w.sum()
    off = ~np.eye(nb, dtype=bool)
    n_b = np.maximum(np.bincount(brands, minlength=nb), 1)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for k in a.n:
        rn = a.router_n or k  # --router-n: one router (e.g. the brand-level one, N = 133) for every target N
        mp = Path(a.runs_dir) / "models" / f"{a.router}_n{rn}.pt"
        m, ck = load_router(mp, dev)
        n_src, src_gob = load_groups(Path(a.source) / f"groups_{rn}.json", labels)
        _, ref_gob = load_groups(Path(a.compare) / f"groups_{k}.json", labels)  # the partition compared with (stand-in)
        R, E = [], []
        with torch.no_grad():
            for i in range(0, len(x), 4096):
                e = m.embed(x[i:i + 4096])
                R.append(torch.softmax(m.head(e), 1).double().cpu())
                E.append(e.double().cpu())
        R, E = torch.cat(R).numpy(), torch.cat(E).numpy()
        route_acc = float((R.argmax(1) == src_gob[brands]).mean())
        Cg = np.zeros((nb, n_src))
        np.add.at(Cg, brands, R)
        Cg /= n_b[:, None]
        gsize = np.bincount(src_gob, minlength=n_src)
        Cr = Cg[:, src_gob] / gsize[src_gob][None]  # [b, c]: b's route mass to c's group, shared over its brands
        mu = np.zeros((nb, E.shape[1]))
        np.add.at(mu, brands, E)
        mu /= np.linalg.norm(mu, axis=1, keepdims=True).clip(1e-12)
        Es = np.clip(mu @ mu.T, 0, None) ** 2
        Crs = Cr + Cr.T
        A = a.mix * Crs / Crs[off].mean() + (1 - a.mix) * Es / Es[off].mean()
        A[~off] = 0
        A += 1e-3 * off
        X, ev = spectral_embedding(A, max(k, 2))
        best, best_v = None, -1
        for _ in range(a.restarts):
            lab = balanced_kmeans(X, A, w, k, a.slack, rng, a.min_load)
            v = within(A, lab)
            if v > best_v:
                best, best_v = lab, v
        lab = best
        load = np.bincount(lab, weights=w, minlength=k)
        # router confusion at brand level, for the within-group share: Cr (row-normalised mass)
        stats = {
            "router": str(mp), "router_route_top1_on_partition_crops": route_acc, "source_groups": str(Path(a.source) / f"groups_{rn}.json"),
            "crops": src, "n_crops": int(len(crops)), "counts_from": csrc, "alpha": a.alpha, "mix": a.mix, "slack": a.slack,
            "laplacian_eigenvalues": [round(float(v), 5) for v in ev],
            "teacher": ORACLE, "teacher_top1": t_top1, "hard_errors_between_brands": int(Chard[off].sum()),
            "hard_errors_within_share": share_within(Chard, lab),
            "hard_errors_within_share_compare": share_within(Chard, ref_gob), "compare_groups": str(Path(a.compare) / f"groups_{k}.json"),
            "hard_errors_within_share_random": random_share(Chard, lab, k, rng),
            "router_confusion_within_share": share_within(Cr, lab),
            "router_confusion_within_share_compare": share_within(Cr, ref_gob),
            "brands_kept_with_compare_group_share": float(np.mean([(lab[ref_gob == ref_gob[b]] == lab[b]).mean() for b in range(nb)])),
            "load_max_over_mean": float(load.max() * k), "load_min_over_mean": float(load.min() * k),
            "groups": [{"group": g, "n_brands": int((lab == g).sum()), "load_share": round(float(load[g]), 4),
                        "spend_share": round(float(labels.share[lab == g].sum()), 4),
                        "brands": [labels.brands[b] for b in np.nonzero(lab == g)[0]]} for g in range(k)],
        }
        doc = {"n_groups": k, "brands": labels.brands, "group_of_brand": {labels.brands[b]: int(lab[b]) for b in range(nb)},
               "method": f"crop-router confusion ({a.router} on {a.source}) + router-embedding cosine, spectral, balanced by "
                         "spend-weighted samples (ml/moe_partition_routable.py)", "stats": stats}
        p = out_dir / f"groups_{k}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(p)
        log(f"N={k}: wrote {p}; brands per group {np.bincount(lab, minlength=k).tolist()}; load max/mean {stats['load_max_over_mean']:.2f}; "
            f"router conf. within {stats['router_confusion_within_share']:.3f} (compare {stats['router_confusion_within_share_compare']:.3f}); "
            f"kept together {stats['brands_kept_with_compare_group_share']:.3f}; "
            f"teacher errors within {stats['hard_errors_within_share']:.3f} (compare {stats['hard_errors_within_share_compare']:.3f}, "
            f"random {stats['hard_errors_within_share_random']:.3f})")
        print(f"n_groups={k} router_within={stats['router_confusion_within_share']:.4f} teacher_errors_within="
              f"{stats['hard_errors_within_share']:.4f} teacher_errors_within_compare={stats['hard_errors_within_share_compare']:.4f} "
              f"kept_together={stats['brands_kept_with_compare_group_share']:.4f}", flush=True)


def table(a):
    pct = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}"
    order = {"oracle": 0, "r12": 1, "r16": 2, "r24": 3, "s32": 4}
    runs = []
    for spec in a.runs:
        label, run, gd = spec.split("=")
        runs.append((label, Path(run), Path(gd)))
    sizes = sorted({json.loads(p.read_text())["n"] for _, r, _ in runs for p in (r / "eval").glob("*.json")})
    L = ["| N | groups | router | regions top-1 | top-2 | top-1 <80 | top-2 <80 | clean top-1 | top-2 | top-1 <80 | top-2 <80 | "
         "2nd expert logos / all regions | teacher errors within group | brands / expert (max) |", "|" + "---|" * 14]
    for n in sizes:
        for label, run, gd in runs:
            gp = gd / f"groups_{n}.json"
            if not gp.exists():
                continue
            g = json.loads(gp.read_text())
            st = g.get("stats", {})
            tew = st.get("hard_errors_within_share")
            per = np.bincount(list(g["group_of_brand"].values()), minlength=n)
            rows = []
            for p in (run / "eval").glob("*.json"):
                r = json.loads(p.read_text())
                if r["n"] == n and (r["kind"] == "oracle" or r["size"] in a.sizes) and r.get("finished", True):
                    rows.append(r)
            rows.sort(key=lambda r: (order.get(r["size"], 9), r["loss"]))
            for r in rows:
                name = "oracle (stand-in classifier)" if r["kind"] == "oracle" else f"{r['size']} {r['loss']}"
                gg, c = r["regions"], r["clean"]
                L.append(f"| {n} | {label} | {name} | {pct(gg['top1'])} | {pct(gg['top2'])} | {pct(gg['small_top1'])} | {pct(gg['small_top2'])} | "
                         f"{pct(c['top1'])} | {pct(c['top2'])} | {pct(c['small_top1'])} | {pct(c['small_top2'])} | "
                         f"{pct(gg['second'])} / {pct(r['regions_all_second'])} | {pct(tew)} | {per.mean():.1f} ({per.max()}) |")
    doc = ("Crop router on routable groups (ml/moe_partition_routable.py) vs the stand-in groups (teacher confusion). Evaluation as "
           "data/runs/crop_router/table.md: held-out real ads (val + test), regions = the shipped segmenter's top-8 at 0.3 cropped as at "
           "run time, clean = hand-masked crops; 2nd expert = share with top route < 0.6. oracle = the stand-in classifier's group-summed "
           "brand posterior (its ceiling on that partition). teacher errors within group = share of the stand-in classifier's "
           "between-brand errors (partition crops: real train split + rendered views) whose two brands share a group: "
           "the confusable brands an expert must separate.\n\n" + "\n".join(L) + "\n")
    Path(a.table).parent.mkdir(parents=True, exist_ok=True)
    Path(a.table).write_text(doc)
    print(doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="data/runs/crop_router")
    ap.add_argument("--router", default="r16_kd")
    ap.add_argument("--source", default="data/moe/standin", help="groups the router was trained on")
    ap.add_argument("--router-n", type=int, default=0, help="use the router of this N for every target N (0: the same N)")
    ap.add_argument("--compare", default="data/moe/standin", help="partition the stats compare with")
    ap.add_argument("--identity", default="", help="write an identity partition (one group per brand) here and exit")
    ap.add_argument("--out-dir", default="data/moe/routable")
    ap.add_argument("--n", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--library", default="data/library_bench")
    ap.add_argument("--spend", default="ml/brand_spend.tsv")
    ap.add_argument("--real", default=PART["real"])
    ap.add_argument("--views", nargs="*", default=PART["views"])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--slack", type=float, default=0.15)
    ap.add_argument("--min-load", type=float, default=0.5)
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table", default="")
    ap.add_argument("--runs", nargs="*", default=[], help="LABEL=RUN_DIR=GROUPS_DIR")
    ap.add_argument("--sizes", nargs="*", default=["r12", "r16"])
    a = ap.parse_args()
    if a.identity:
        labels = Labels(a.library, a.spend)
        nb = labels.nb
        p = Path(a.identity) / f"groups_{nb}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"n_groups": nb, "brands": labels.brands, "group_of_brand": {b: i for i, b in enumerate(labels.brands)},
                                 "method": "identity: one group per brand (a brand-level crop router)", "stats": {}}, indent=1))
        log(f"wrote {p}")
    elif a.table:
        table(a)
    else:
        partition(a)


if __name__ == "__main__":
    main()
