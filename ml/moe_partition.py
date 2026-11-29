"""Brand partition for the mixture-of-experts classifier (reports/moe_plan.md P1): brands clustered by how
confusable the teacher finds them, into N groups balanced by spend-weighted sample count; writes
data/moe/groups_N.json (reports/moe_format.md).

  1. Teacher brand logits on validation crops (any of: synthetic cache shards --val-set, real-ad crops --real
     of --real-splits, rendered view sets --views), deskewed first if the teacher was trained on deskewed
     views. Soft confusion C[b, c] = mean softmax_T(brand logits)[c] over crops of brand b (T = --T), plus the
     hard confusion counts for the stats.
  2. Prototype similarity S[b, c] = max cosine between the teacher's variant prototypes of b and of c.
  3. Affinity A = mix * Cs / mean(Cs) + (1 - mix) * S+^2 / mean(S+^2) (Cs = C + C^T, off-diagonal; S+ = max(S, 0);
     each part scaled to mean 1 off the diagonal, so --mix weighs them comparably), + 1e-3 (connected graph).
  4. Spectral embedding: the N smallest eigenvectors of the symmetric normalised Laplacian, rows normalised
     (Ng-Jordan-Weiss).
  5. Balanced k-means there (--restarts runs): greedy capacity-constrained assignment, each group's load
     (sum of brand weights w_b = n_b * spend_b^alpha, n_b = training sample count: --count-pack metas, else
     the crops of step 1) at most (1 + --slack) * total / N; then single-brand moves that raise the
     within-group affinity under the same cap; groups below --min-load x mean take brands from groups that stay
     above it (single heavy brands can make the floor unreachable at large N). The run with the most within-group affinity is kept.

Stats in the JSON: per group brands / variants / load share; share of the teacher's soft and hard
confusion mass between different brands that stays within a group (and the same for random partitions of
the same group sizes); mean within- vs between-group soft confusion; teacher top-1 on the crops.

Usage: python ml/moe_partition.py --teacher T.pt --library L --spend TSV [--n 1 2 4 8 16 32] [--real DIR]
           [--views V ...] [--cache C --val-set cls_val_fg] [--count-pack P ...] [--out-dir data/moe]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cls_common import KIND_POS, Hierarchy, Labels, load_shards, log
from moe_common import brand_logits, load_classifier
from train_student import load_real, load_views


def collect(a, labels, dev):
    """(crops uint8 GPU [N,128,128,3], brand index [N]) of brand positives from the chosen sources."""
    crops, brands, src = [], [], []
    if a.real:
        rc, rm = load_real(a.real, labels)
        splits = [int(s) for s in a.real_splits.split(",")]
        sel = np.isin(rm["split"], splits) & (rm["kind"] == KIND_POS)
        if a.real_hand_only and "offset" in rm:
            sel &= rm["offset"] == 0
        ii = np.nonzero(sel)[0]
        crops.append(np.ascontiguousarray(rc[ii]))
        brands.append(rm["brand"][ii])
        src.append(f"real {a.real} splits {splits}: {len(ii)}")
    for v in a.views:
        c, var = load_views(v)
        crops.append(np.ascontiguousarray(c))
        brands.append(labels.v2b[var])
        src.append(f"views {v}: {len(var)}")
    if a.cache and a.val_set:
        va = load_shards([Path(a.cache) / a.val_set])
        sel = (va["kind"] == KIND_POS) & (va["jit"] == 0)
        crops.append(va["crops"][sel])
        brands.append(labels.v2b[va["variant"][sel]])
        src.append(f"shards {a.val_set}: {int(sel.sum())}")
    assert crops, "no crops: give --real, --views and/or --cache --val-set"
    return np.concatenate(crops), np.concatenate(brands).astype(np.int64), src


def sample_counts(a, labels, brands_crops):
    if a.count_pack:
        n = np.zeros(labels.nb)
        for p in a.count_pack:
            z = np.load(Path(p) / "meta.npz")
            pos = z["kind"] == KIND_POS
            n += np.bincount(labels.v2b[z["variant"][pos].astype(np.int64)], minlength=labels.nb)
        return n, f"packs {a.count_pack}"
    return np.bincount(brands_crops, minlength=labels.nb).astype(float), "the partition crops"


def spectral_embedding(A, k):
    d = A.sum(1)
    Dm = 1 / np.sqrt(d)
    L = np.eye(len(A)) - Dm[:, None] * A * Dm[None]
    w, v = np.linalg.eigh(L)
    X = v[:, :k]
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12), w[:k + 1]


def within(A, lab):
    return float(sum(A[np.ix_(lab == k, lab == k)].sum() for k in np.unique(lab)))


def balanced_kmeans(X, A, w, k, slack, rng, min_load=0.5, iters=30):
    n = len(X)
    cap = (1 + slack) * w.sum() / k
    # k-means++ init
    c = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None] - np.array(c)[None]) ** 2).sum(-1), 1)
        c.append(X[rng.choice(n, p=d2 / d2.sum())])
    C = np.array(c)
    lab = np.zeros(n, int)
    for _ in range(iters):
        D = ((X[:, None] - C[None]) ** 2).sum(-1)
        load = np.zeros(k)
        new = np.full(n, -1)
        for flat in np.argsort(D, axis=None):
            b, g = divmod(int(flat), k)
            if new[b] >= 0 or load[g] + w[b] > cap:
                continue
            new[b] = g
            load[g] += w[b]
        for b in np.nonzero(new < 0)[0]:  # heavier than any remaining capacity
            g = int(np.argmin(load))
            new[b] = g
            load[g] += w[b]
        for g in range(k):
            if (new == g).any():
                C[g] = X[new == g].mean(0)
        if (new == lab).all():
            break
        lab = new
    # fill: groups under the floor take the brand with the most affinity to them from groups that stay above it
    load = np.bincount(lab, weights=w, minlength=k)
    floor = min_load * w.sum() / k
    for _ in range(4 * n):
        low = int(np.argmin(load))
        if load[low] >= floor:
            break
        cand = [b for b in range(n) if lab[b] != low and load[lab[b]] - w[b] >= floor and load[low] + w[b] <= cap]
        if not cand:
            break
        b = max(cand, key=lambda b: A[b, lab == low].sum() - A[b, lab == lab[b]].sum())
        load[lab[b]] -= w[b]
        load[low] += w[b]
        lab[b] = low
    # refinement: single-brand moves that raise the within-group affinity, within the cap and the floor
    for _ in range(10):
        moved = 0
        for b in rng.permutation(n):
            gain = np.array([A[b, lab == g].sum() - (A[b, b] if lab[b] == g else 0) for g in range(k)])
            cur = lab[b]
            best = int(np.argmax(np.where(load + w[b] <= cap, gain, -np.inf)))
            if best != cur and gain[best] > gain[cur] + 1e-12 and (lab == cur).sum() > 1 and load[cur] - w[b] >= floor:
                load[cur] -= w[b]
                load[best] += w[b]
                lab[b] = best
                moved += 1
        if not moved:
            break
    return lab


def share_within(M, lab):
    off = M.copy()
    np.fill_diagonal(off, 0)
    same = lab[:, None] == lab[None]
    return float(off[same].sum() / max(off.sum(), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--real", default="")
    ap.add_argument("--real-splits", default="0", help="splits of the real crops (0 train, 1 val, 2 test); keep the "
                                                       "held-out ones out for an honest oracle evaluation")
    ap.add_argument("--real-hand-only", action="store_true")
    ap.add_argument("--views", nargs="*", default=[])
    ap.add_argument("--cache", default="")
    ap.add_argument("--val-set", default="")
    ap.add_argument("--count-pack", nargs="*", default=[])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--slack", type=float, default=0.15, help="group load cap: (1 + slack) x mean")
    ap.add_argument("--min-load", type=float, default=0.5, help="group load floor: min-load x mean (where brand weights allow)")
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="data/moe")
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    nb = labels.nb
    crops, brands, src = collect(a, labels, dev)
    teacher, info = load_classifier(a.teacher, dev)
    deskew = info["rot"] == "deskew"
    log(f"teacher {a.teacher} ({info['kind']}, {info['arch']}, rot {info['rot']}); crops {len(crops)}: " + "; ".join(src))
    hier = Hierarchy(labels, dev)
    lb = []
    for i in range(0, len(crops), 8192):
        lb.append(brand_logits(teacher, hier, torch.from_numpy(crops[i:i + 8192]).to(dev), info["input"], deskew).cpu())
    lb = torch.cat(lb)
    bt = torch.from_numpy(brands)
    P = F.softmax(lb / a.T, 1)[:, :nb].double().numpy()
    pred = lb.argmax(1).numpy()
    Csoft = np.zeros((nb, nb))
    np.add.at(Csoft, brands, P)
    Chard = np.zeros((nb, nb + 2))
    np.add.at(Chard, (brands, pred), 1)
    Chard = Chard[:, :nb]
    n_b = np.bincount(brands, minlength=nb)
    Csoft = Csoft / np.maximum(n_b, 1)[:, None]  # row b: mean probability given to each brand
    top1 = float((pred == brands).mean())
    log(f"teacher top-1 on the partition crops {top1:.3f}; brands with crops {(n_b > 0).sum()}/{nb}")

    Pr = F.normalize(teacher.protos.detach().float()[:labels.nv], dim=1).cpu().numpy()
    cv = Pr @ Pr.T
    S = np.full((nb, nb), -1.0)
    for b in range(nb):
        vb = np.nonzero(labels.v2b == b)[0]
        S[b] = np.array([cv[np.ix_(vb, labels.v2b == c)].max() for c in range(nb)])
    off = ~np.eye(nb, dtype=bool)
    Cs = Csoft + Csoft.T
    Sp = np.clip(S, 0, None) ** 2
    A = a.mix * Cs / Cs[off].mean() + (1 - a.mix) * Sp / Sp[off].mean()
    A[~off] = 0
    A += 1e-3 * off

    counts, csrc = sample_counts(a, labels, brands)
    counts = np.maximum(counts, 1)  # a brand without samples still occupies a slot
    w = counts * labels.spend ** a.alpha
    w = w / w.sum()
    log(f"balance weights: sample counts from {csrc} x spend^{a.alpha}; heaviest brand {labels.brands[int(w.argmax())]} "
        f"{w.max():.3f} of the total")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for k in a.n:
        X, ev = spectral_embedding(A, max(k, 2))
        best, best_v = (np.zeros(nb, int), within(A, np.zeros(nb, int))) if k == 1 else (None, -1)
        for r in range(a.restarts if k > 1 else 0):
            lab = balanced_kmeans(X, A, w, k, a.slack, rng, a.min_load)
            v = within(A, lab)
            if v > best_v:
                best, best_v = lab, v
        lab = best
        # random partitions with the same group sizes, for scale
        sizes = np.bincount(lab, minlength=k)
        rnd_soft, rnd_hard = [], []
        for _ in range(200):
            rl = rng.permutation(np.repeat(np.arange(k), sizes))
            rnd_soft.append(share_within(Csoft, rl))
            rnd_hard.append(share_within(Chard, rl))
        same = (lab[:, None] == lab[None]) & off
        load = np.bincount(lab, weights=w, minlength=k)
        groups = []
        for g in range(k):
            bs = np.nonzero(lab == g)[0]
            Cg = Csoft[np.ix_(bs, bs)]
            groups.append({"group": g, "n_brands": int(len(bs)), "n_variants": int(np.isin(labels.v2b, bs).sum()),
                           "load_share": round(float(load[g]), 4), "spend_share": round(float(labels.share[bs].sum()), 4),
                           "mean_within_confusion": float(Cg[~np.eye(len(bs), dtype=bool)].mean()) if len(bs) > 1 else 0.0,
                           "brands": [labels.brands[b] for b in bs]})
        stats = {
            "teacher": a.teacher, "teacher_kind": info["kind"], "crops": src, "n_crops": int(len(crops)),
            "teacher_top1": top1, "counts_from": csrc, "alpha": a.alpha, "T": a.T, "mix": a.mix, "slack": a.slack,
            "laplacian_eigenvalues": [round(float(x), 5) for x in ev],
            "soft_confusion_within_share": share_within(Csoft, lab),
            "soft_confusion_within_share_random": float(np.mean(rnd_soft)),
            "hard_errors_within_share": share_within(Chard, lab),
            "hard_errors_within_share_random": float(np.mean(rnd_hard)),
            "hard_errors_between_brands": int(Chard[off].sum()),
            "mean_within_group_confusion": float(Csoft[same].mean()),
            "mean_between_group_confusion": float(Csoft[~same & off].mean()),
            "load_max_over_mean": float(load.max() * k), "load_min_over_mean": float(load.min() * k),
            "groups": groups,
        }
        doc = {"n_groups": k, "brands": labels.brands, "group_of_brand": {labels.brands[b]: int(lab[b]) for b in range(nb)},
               "method": "teacher confusion + prototype cosine, spectral, balanced by spend-weighted samples", "stats": stats}
        p = out_dir / f"groups_{k}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(p)
        log(f"N={k}: wrote {p}; brands per group {sizes.tolist()}; load max/mean {stats['load_max_over_mean']:.2f} "
            f"min/mean {stats['load_min_over_mean']:.2f}; teacher errors within group {stats['hard_errors_within_share']:.3f} "
            f"(random {stats['hard_errors_within_share_random']:.3f}); soft confusion within {stats['soft_confusion_within_share']:.3f} "
            f"(random {stats['soft_confusion_within_share_random']:.3f})")
        print(f"n_groups={k} errors_within={stats['hard_errors_within_share']:.4f} errors_within_random="
              f"{stats['hard_errors_within_share_random']:.4f} load_max={stats['load_max_over_mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
