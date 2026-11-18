"""Evaluates stage-2 checkpoints on stage-1 SEGMENT crops (brandmask seg-crops shards): what the
classifier gets in brandmask run2, at the run2 crop size (48 px, learned prototypes, tau 0).

Per checkpoint, on every --sets group (cache dirs of segment shards):
  * brand top-1 of positive segments (kind 0): all, whole logos (segment covers >= 50% of the
    instance), fragments (< 50% of the instance but >= 50% of the segment on it), >= 80 px, and
    "clear" (>= 10% of the segment on the logo; the rest are large stage-1 regions that contain a
    small logo);
  * run2 decisions at a reject threshold t (accept = argmax is a brand with probability >= t;
    masked = accepted brand, or argmax = unknown branding, which the default profile masks):
    positives: right brand accepted / wrong brand accepted / masked; not-branding segments
    (stage-1 false positives): taken for a brand / masked; unknown-branding segments: masked;
  * thresholds: "gt" = the checkpoint's keep-97% threshold on clean ground-truth crops (from
    --gt-results/<ckpt>.json, as exported to head.json), "seg" = keep-97% of the positive segments
    of --fit-set (fit on validation segments, not on the test sets), plus any --thresholds.
Not-branding segments of synth clips that partly overlap a logo / distractor (max(seg_cov,
seg_frac) >= 0.25) are reported separately ("ambiguous"), the rest are "clean" false positives.

Writes <out-dir>/<ckpt stem>.json and prints a table.

Usage: python eval_segments.py --cache C --library L --spend TSV --out-dir D --sets "NAME=SET,SET ..."
           [--fit-set cl_val_fg] [--gt-results C/results2] [--thresholds 0.5,0.7] CKPT...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cls_common import KIND_POS, KIND_UNK, Hierarchy, Labels, embed_all, load_checkpoint, load_shards, log

KIND_NOT = 2
AMBIG = 0.25
SIZE = 48


@torch.no_grad()
def brand_scores(model, crops, n_in, hier, nb):
    """(argmax over brand + reject columns, max brand probability) per crop."""
    e = embed_all(model, crops, SIZE, n_in)
    _, _, b = hier.levels(model.proto_logits(e))
    p = torch.softmax(b, 1)
    return b.argmax(1).cpu().numpy(), p[:, :nb].max(1).values.cpu().numpy()


def rate(m):
    return float(m.mean()) if len(m) else float("nan")


def metrics(d, tb, pred, conf, nb, thresholds):
    kind = d["kind"]
    pos = kind == KIND_POS
    whole = pos & (d["seg_cov"] >= 0.5)
    frag = pos & (d["seg_cov"] < 0.5)
    big = pos & (d["vis"] >= 80)
    clear = pos & (d["seg_frac"] >= 0.1)
    ovl = np.maximum(d["seg_cov"], d["seg_frac"])
    neg = kind == KIND_NOT
    neg_clean, neg_amb = neg & (ovl < AMBIG), neg & (ovl >= AMBIG)
    unk = kind == KIND_UNK
    ok = pred == tb
    out = {"n": {"pos": int(pos.sum()), "whole": int(whole.sum()), "fragment": int(frag.sum()), "pos_ge80": int(big.sum()),
                 "pos_clear": int(clear.sum()), "not_branding": int(neg.sum()), "not_branding_clean": int(neg_clean.sum()),
                 "not_branding_ambiguous": int(neg_amb.sum()), "unknown": int(unk.sum())},
           "top1": {"pos": rate(ok[pos]), "whole": rate(ok[whole]), "fragment": rate(ok[frag]), "pos_ge80": rate(ok[big]),
                    "pos_clear": rate(ok[clear])},
           "argmax_brand": {"not_branding": rate(pred[neg] < nb), "not_branding_clean": rate(pred[neg_clean] < nb),
                            "unknown": rate(pred[unk] < nb)},
           "at": {}}
    for name, t in thresholds.items():
        acc = (pred < nb) & (conf >= t)
        masked = acc | (pred == nb)
        r = {"thr": float(t)}
        for g, m in (("pos", pos), ("whole", whole), ("fragment", frag), ("pos_ge80", big), ("pos_clear", clear)):
            r[g] = {"right_accepted": rate((acc & ok)[m]), "wrong_accepted": rate((acc & ~ok)[m]), "masked": rate(masked[m])}
        for g, m in (("not_branding", neg), ("not_branding_clean", neg_clean), ("not_branding_ambiguous", neg_amb),
                     ("unknown", unk)):
            r[g] = {"as_brand": rate(acc[m]), "masked": rate(masked[m])}
        out["at"][name] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sets", required=True, help='"NAME=SET,SET ..." groups of segment shard sets')
    ap.add_argument("--fit-set", default="cl_val_fg")
    ap.add_argument("--gt-results", default="")
    ap.add_argument("--thresholds", default="")
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)
    nb = labels.nb
    cache = Path(a.cache)
    groups = {}
    for gs in a.sets.split():
        gname, sets = gs.split("=")
        d = load_shards([cache / s for s in sets.split(",")])
        crops = torch.from_numpy(d.pop("crops")).to(dev)
        _, _, tb = labels.targets(d["kind"], d["variant"])
        groups[gname] = (d, tb, crops)
        log(f"group {gname} ({sets}): {len(tb)} segment crops, kinds {np.bincount(d['kind'], minlength=3).tolist()}")
    fit = load_shards([cache / a.fit_set])
    fit_crops = torch.from_numpy(fit.pop("crops")).to(dev)
    fit_pos = fit["kind"] == KIND_POS
    log(f"fit set {a.fit_set}: {len(fit_pos)} crops, {int(fit_pos.sum())} positive segments")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ck in a.ckpts:
        model, info = load_checkpoint(ck, dev)
        n_in = info["input"]
        _, fconf = brand_scores(model, fit_crops, n_in, hier, nb)
        thresholds = {"seg": float(np.quantile(fconf[fit_pos], 0.03))}
        gt_json = Path(a.gt_results) / (Path(ck).stem + ".json") if a.gt_results else None
        if gt_json and gt_json.exists():
            g = json.load(open(gt_json))["groups"]["new"]["modes"]["proto"]["tau0"][str(n_in)]
            thresholds["gt"] = g["reject"]["all"]["keep97"]["thr"]
        for t in filter(None, a.thresholds.split(",")):
            thresholds[f"t{t}"] = float(t)
        res = {"ckpt": str(ck), "thresholds": thresholds, "groups": {}}
        for gname, (d, tb, crops) in groups.items():
            pred, conf = brand_scores(model, crops, n_in, hier, nb)
            res["groups"][gname] = metrics(d, tb, pred, conf, nb, thresholds)
        json.dump(res, open(out_dir / (Path(ck).stem + ".json"), "w"), indent=1)
        log(f"{Path(ck).stem}: thresholds " + ", ".join(f"{k} {v:.4f}" for k, v in thresholds.items()))
        for gname, m in res["groups"].items():
            t1 = m["top1"]
            log(f"  [{gname}] n {m['n']} | top-1 pos {t1['pos']:.3f} whole {t1['whole']:.3f} fragment {t1['fragment']:.3f} "
                f">=80 {t1['pos_ge80']:.3f} clear {t1['pos_clear']:.3f} | not-branding argmax brand {m['argmax_brand']['not_branding']:.3f}")
            for tn, r in m["at"].items():
                log(f"    @{tn} {r['thr']:.4f}: pos right {r['pos']['right_accepted']:.3f} wrong {r['pos']['wrong_accepted']:.3f} "
                    f"masked {r['pos']['masked']:.3f} | whole right {r['whole']['right_accepted']:.3f} | "
                    f"not-branding as brand {r['not_branding']['as_brand']:.3f} masked {r['not_branding']['masked']:.3f} "
                    f"(clean {r['not_branding_clean']['masked']:.3f}) | unknown masked {r['unknown']['masked']:.3f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
