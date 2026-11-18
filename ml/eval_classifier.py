"""Evaluates stage-2 classifier checkpoints on the test crops at every crop size, with learned
prototypes and with rendered-reference prototypes (embedded by the evaluated model), at tau = 0
and at the tau maximising spend-weighted brand accuracy on the val set.
Writes one JSON per checkpoint (<out_dir>/<ckpt stem>.json).

Test groups (--groups): by default only "old" = eval2_fg, eval2_proc, eval_curved_fg (the first
round's test set). With --groups "new=cls_test_fg old=eval2_fg,eval2_proc,eval_curved_fg" each
group is evaluated separately: JSON["groups"][name]["modes"][proto|refs]...; JSON["modes"] is the
first group (backward compatible with ml/cls_report.py). Each metrics block also has the brand
confusion of the clean positives ("confusion": [[true brand, predicted brand, count], ...]
for errors only; predicted = n_brands means unknown branding, n_brands + 1 not branding).

Usage: python eval_classifier.py --cache C --library L --spend TSV --refs REFS.npz --out-dir D
           [--groups "NAME=SET,SET ..."] CKPT...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from cls_common import (KIND_FOOT, KIND_LOOK, KIND_POS, KIND_UNK, N_NB_PROTO, N_UNK_PROTO, SIZES, Hierarchy,
                        Labels, embed_all, load_checkpoint, load_shards, log)

TEST_SETS = ["eval2_fg", "eval2_proc", "eval_curved_fg"]
VAL_SET = "cls_val_fg"
VIS_BINS = [(0, 40), (40, 80), (80, 200), (200, 1e9)]
KEEP = [0.99, 0.97, 0.95]
TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]


def auroc(pos, neg):
    """P(score_pos > score_neg) (+0.5 ties)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = sums[inv] / cnt[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def topk_correct(logits, target, k):
    return (logits.topk(k, 1).indices == target[:, None]).any(1)


def confusion(t, p):
    """[[true, predicted, count], ...] of the errors, most frequent first."""
    err = t != p
    if not err.any():
        return []
    pairs, cnt = np.unique(np.stack([t[err], p[err]], 1), axis=0, return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    return [[int(pairs[i, 0]), int(pairs[i, 1]), int(cnt[i])] for i in order]


class Metrics:
    def __init__(self, labels, hier, d, dev, set_names=TEST_SETS):
        self.L, self.H, self.d = labels, hier, d
        self.set_names = set_names
        tv, td, tb = labels.targets(d["kind"], d["variant"])
        self.tv, self.td, self.tb = (torch.from_numpy(t).to(dev) for t in (tv, td, tb))
        self.share = np.zeros(len(tb))
        pos = d["kind"] == KIND_POS
        self.share[pos] = labels.share[tb[pos]]

    def compute(self, lv, tau):
        L, d = self.L, self.d
        v, de, b = self.H.levels(lv, tau)
        nb = L.nb
        pb = torch.softmax(b, 1)
        conf = pb[:, :nb].max(1).values.cpu().numpy()
        c = {}
        for name, lg, t in (("variant", v, self.tv), ("design", de, self.td), ("brand", b, self.tb)):
            c[name + "1"] = topk_correct(lg, t, 1).cpu().numpy()
            c[name + "5"] = topk_correct(lg, t, 5).cpu().numpy()
        pos = d["kind"] == KIND_POS
        clean = d["jit"] == 0
        P = pos & clean
        big = d["vis"] >= 80
        out = {}

        def acc(mask, key="brand1"):
            n = int(mask.sum())
            return {"n": n, "acc": float(c[key][mask].mean()) if n else float("nan")}

        def sw(mask):
            w = self.share[mask]
            return float((c["brand1"][mask] * w).sum() / w.sum()) if mask.any() else float("nan")

        sets = {"all": np.ones(len(pos), bool)}
        if len(self.set_names) > 1:
            sets |= {s: d["set"] == i for i, s in enumerate(self.set_names)}
        for sname, sm in sets.items():
            for jname, jm in (("clean", clean), ("jitter", d["jit"] == 1), ("partial", d["jit"] == 2)):
                m = pos & sm & jm
                r = {k: acc(m, k)["acc"] for k in c}
                r["n"] = int(m.sum())
                r["brand1_spend"] = sw(m)
                m80 = m & big
                r["n_ge80"] = int(m80.sum())
                r["brand1_ge80"] = acc(m80)["acc"]
                r["brand1_spend_ge80"] = sw(m80)
                out[f"{sname}/{jname}"] = r
        out["vis_bins"] = {f"{lo}-{hi if hi < 1e8 else 'inf'}": acc(P & (d["vis"] >= lo) & (d["vis"] < hi)) for lo, hi in VIS_BINS}
        out["surface"] = {s: acc(P & (d["surface"] == i)) for i, s in enumerate(["flat", "cylinder", "cloth"])}
        out["surface_ge80"] = {s: acc(P & big & (d["surface"] == i)) for i, s in enumerate(["flat", "cylinder", "cloth"])}
        out["bg"] = {name: acc(P & (d["bg"] == f)) for name, f in (("train_bg", 1), ("unseen_bg", 0), ("procedural", 2))}
        seen = np.zeros(L.nv, bool)
        seen[self.seen_variants] = True
        vs = seen[np.clip(d["variant"], 0, None)]
        out["variant_seen"] = {"seen": acc(P & vs), "unseen": acc(P & ~vs)}
        # Rejection: thresholds on max brand probability keeping KEEP of the true brand crops.
        look = (d["kind"] == KIND_LOOK) & (d["font_split"] == 1)
        foot = d["kind"] == KIND_FOOT
        unk = (d["kind"] == KIND_UNK) & clean
        rej = {}
        for sub, pm, lm, fm, um in (("all", P, look, foot, unk), ("ge80", P & big, look & big, foot & big, unk & big)):
            if not pm.any():
                continue
            r = {"n_pos": int(pm.sum()), "n_look": int(lm.sum()), "n_foot": int(fm.sum()), "n_unk": int(um.sum()),
                 "auroc_brand_vs_not": auroc(conf[pm], conf[lm | fm]), "auroc_brand_vs_look": auroc(conf[pm], conf[lm])}
            for keep in KEEP:
                t = float(np.quantile(conf[pm], 1 - keep))
                acc_kept = c["brand1"][pm & (conf >= t)].mean()
                r[f"keep{int(keep * 100)}"] = {
                    "thr": t, "brand1_kept": float(acc_kept),
                    "far_look": float((conf[lm] >= t).mean()) if lm.any() else float("nan"),
                    "far_foot": float((conf[fm] >= t).mean()) if fm.any() else float("nan"),
                    "unk_as_brand": float((conf[um] >= t).mean()) if um.any() else float("nan")}
            rej[sub] = r
        out["reject"] = rej
        # Per brand (clean positives, all test sets).
        tbn = self.tb.cpu().numpy()
        nb_cnt = np.bincount(tbn[P], minlength=nb + 2)[:nb]
        nb_ok = np.bincount(tbn[P], weights=c["brand1"][P].astype(float), minlength=nb + 2)[:nb]
        out["per_brand"] = {"n": nb_cnt.tolist(), "correct": nb_ok.tolist()}
        pb_ = b.argmax(1).cpu().numpy()
        out["confusion"] = confusion(tbn[P], pb_[P])
        out["confusion_ge80"] = confusion(tbn[P & big], pb_[P & big])
        return out


def val_tau(labels, hier, lv, d):
    """tau maximising spend-weighted brand top-1 on clean val positives (all sizes pooled)."""
    tv, td, tb = labels.targets(d["kind"], d["variant"])
    pos = (d["kind"] == KIND_POS) & (d["jit"] == 0)
    tb_t = torch.from_numpy(tb).to(lv[0].device)
    w = np.tile(labels.share[tb[pos]], len(lv))
    res = {}
    for tau in TAUS:
        ok = []
        for l in lv:
            _, _, b = hier.levels(l, tau)
            ok.append((b.argmax(1) == tb_t).cpu().numpy()[pos])
        ok = np.concatenate(ok)
        res[tau] = (float((ok * w).sum() / w.sum()), float(ok.mean()))
    best = max(res, key=lambda t: res[t][0])
    return best, {str(k): v for k, v in res.items()}


def flops(model, n_in, dev):
    x = torch.zeros(1, 3, n_in, n_in, device=dev)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model.net(x)
    return fc.get_total_flops()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-set", default=VAL_SET)
    ap.add_argument("--groups", default="old=" + ",".join(TEST_SETS))
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)
    cache = Path(a.cache)
    groups = {}
    for gs in a.groups.split():
        gname, sets = gs.split("=")
        sets = sets.split(",")
        te = load_shards([cache / s for s in sets])
        crops = torch.from_numpy(te.pop("crops")).to(dev)
        groups[gname] = (sets, te, crops)
        log(f"test group {gname} ({', '.join(sets)}): {len(te['kind'])} crops (kinds {np.bincount(te['kind'], minlength=4).tolist()})")
    va = load_shards([cache / a.val_set])
    rz = np.load(a.refs)
    va_crops = torch.from_numpy(va.pop("crops")).to(dev)
    ref_crops = torch.from_numpy(rz["crops"]).to(dev)
    ref_var = torch.from_numpy(rz["variant"].astype(np.int64)).to(dev)
    log(f"val {len(va['kind'])}, refs {len(ref_var)}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ck_path in a.ckpts:
        model, ck = load_checkpoint(ck_path, dev)
        n_in = ck["input"]
        res = {"ckpt": str(ck_path), "arch": ck["arch"], "input": n_in, "alpha": ck["alpha"], "epochs": ck["epochs"],
               "n_params": ck["n_params"], "flops": flops(model, n_in, dev), "train_counts": ck["train_counts"],
               "n_seen_variants": len(ck["seen_variants"]), "train_sets": ck.get("train_sets"),
               "n_extra_refs": ck.get("n_extra_refs"), "distill": ck.get("distill"), "net_cfg": ck.get("net_cfg"),
               "gpu_util": [h["gpu_util"] for h in ck["history"]], "history_last": ck["history"][-1], "groups": {}}
        lv = {"proto": {"val": {}}, "refs": {"val": {}}}
        lt = {gname: {"proto": {}, "refs": {}} for gname in groups}
        learned = model.protos.detach()
        for r in SIZES:
            ev = embed_all(model, va_crops, r, n_in)
            er = embed_all(model, ref_crops, r, n_in)
            rp = torch.zeros(labels.nv, er.shape[1], device=dev).index_add_(0, ref_var, er)
            refp = torch.cat([torch.nn.functional.normalize(rp, dim=1), learned[labels.nv:]], 0)
            ets = {gname: embed_all(model, crops, r, n_in) for gname, (_, _, crops) in groups.items()}
            with torch.no_grad():
                for mode, P in (("proto", None), ("refs", refp)):
                    lv[mode]["val"][r] = model.proto_logits(ev, P)
                    for gname, et in ets.items():
                        lt[gname][mode][r] = model.proto_logits(et, P)
        best_tau = {}
        for mode in lv:
            best_tau[mode] = val_tau(labels, hier, list(lv[mode]["val"].values()), va)
        for gname, (sets, te, _) in groups.items():
            metr = Metrics(labels, hier, te, dev, sets)
            metr.seen_variants = np.array(ck["seen_variants"], int)
            gres = {"sets": sets, "modes": {}}
            for mode in lv:
                best, curve = best_tau[mode]
                m = {"val_tau_curve": curve, "tau_best": best}
                for tl, tau in (("tau0", 0.0), ("taubest", best)):
                    m[tl] = {str(r): metr.compute(lt[gname][mode][r], tau) for r in SIZES}
                gres["modes"][mode] = m
                b = m["tau0"]
                log(f"{Path(ck_path).stem} [{gname}] {mode}: brand top-1 clean "
                    + " ".join(f"{r}:{b[str(r)]['all/clean']['brand1']:.3f}" for r in SIZES)
                    + f" | >=80 @48 {b['48']['all/clean']['brand1_ge80']:.3f} | tau* {best}")
            res["groups"][gname] = gres
        res["modes"] = res["groups"][next(iter(groups))]["modes"]
        out = out_dir / (Path(ck_path).stem + ".json")
        json.dump(res, open(out, "w"))
        log(f"wrote {out}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
