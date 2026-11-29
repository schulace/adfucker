"""Mixture-of-experts classifier scored with a real crop router (reports/moe_plan.md, before P3): the oracle
evaluation (ml/moe_eval.py) gives each crop its true group; here the trained crop router (ml/train_crop_router.py)
picks the expert, and the run-time decision rule of reports/moe_format.md decides:

  1. route r = softmax(router logits); expert k1 = argmax r; if r_k1 < tau the second expert k2 also runs.
  2. each expert that runs answers with today's rule (not-branding bias, argmax), after an optional penalty on its
     "other group" logit (--other-bias, as moe_eval.py).
  3. k1 says "other group" -> k2 runs (even when r_k1 >= tau); if k2 also says it -> unknown branding (masked).
     Both ran and neither said "other group" -> the more confident answer (softmax probability) wins.

Crops: the held-out hand-masked real crops of moe_eval.py's "hand" set (splits 1 + 2, offset 0): known-brand logos,
other branding (unknown brands), background. Reported, with the dense student under the same rule (bias 2):
  brand        known-brand logos named correctly;
  unk_masked   other branding not called not branding (masked as branding: unknown or a brand);
  bg_ok        background called not branding;
  bg_brand     background given some brand (a false brand-specific mask);
  experts_per_crop, second_share: experts run per crop, and how often a second one runs.

Usage: python ml/moe_route_eval.py --groups data/moe/routable/groups_8.json --router R.pt --experts E0.pt ...
           --dense S.pt --real DIR --library L --spend TSV [--other-bias 0 2 5] [--tau 0.6] --out OUT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cls_common import KIND_POS, Hierarchy, Labels, log
from moe_common import REJ_NB, REJ_OTHER, REJ_UNK, GroupLabels, brand_logits, load_classifier, load_groups, nb_biased
from train_crop_router import deskew48, load_router
from train_student import load_real

UNK, NB = -1, -2  # final answers besides global brand ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--router", required=True)
    ap.add_argument("--experts", nargs="+", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--nb-bias", type=float, default=2.0)
    ap.add_argument("--other-bias", type=float, nargs="+", default=[0.0])
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    nb = labels.nb
    n, gob = load_groups(a.groups, labels)
    gls = [GroupLabels(labels, gob, k) for k in range(n)]

    rc, rm = load_real(a.real, labels)
    sel = np.isin(rm["split"], [1, 2]) & (rm["offset"] == 0) & np.isin(rm["kind"], [KIND_POS, 1, 2])
    ii = np.nonzero(sel)[0]
    crops = torch.from_numpy(np.ascontiguousarray(rc[ii])).to(dev)
    kind, brand = rm["kind"][ii], rm["brand"][ii]
    pos = (kind == KIND_POS) & (brand >= 0)
    log(f"hand-masked held-out crops {len(ii)}: known-brand logos {int(pos.sum())}, other branding {int((kind == 1).sum())}, "
        f"background {int((kind == 2).sum())}")

    # router
    router, ck = load_router(a.router, dev)
    assert ck["n"] == n, f"router has {ck['n']} routes, groups {n}"
    _, rgob = load_groups(ck["groups"], labels)
    assert np.array_equal(rgob, gob), f"router {a.router} was trained on another partition ({ck['groups']})"
    with torch.no_grad():
        xs = torch.cat([deskew48(crops[k:k + 1024]) for k in range(0, len(crops), 1024)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = torch.cat([torch.softmax(router(xs[k:k + 2048]).float(), 1) for k in range(0, len(xs), 2048)]).cpu()
    del xs, router
    order = r.argsort(1, descending=True).numpy()
    k1 = order[:, 0]
    k2 = order[:, 1] if n > 1 else order[:, 0]
    rtop = r.max(1).values.numpy()
    route_ok = np.where(pos, k1 == np.where(pos, gob[np.clip(brand, 0, None)], -1), False)
    log(f"router top-1 on known-brand logos {route_ok[pos].mean():.3f}; r_top < tau on {np.mean(rtop < a.tau):.3f} of crops")

    # experts (brand-level logits, today's not-branding bias)
    raw = {}
    for p in a.experts:
        m, info = load_classifier(p, dev)
        k = info["ck"]["expert"]
        assert info["ck"]["groups_json"]["group_of_brand"] == json.load(open(a.groups))["group_of_brand"], p
        lb = brand_logits(m, Hierarchy(gls[k], dev), crops, info["input"], info["rot"] == "deskew").cpu()
        raw[k] = nb_biased(lb, gls[k].nb + REJ_NB, a.nb_bias)
        del m
    assert sorted(raw) == list(range(n)), f"experts {sorted(raw)} of {n}"

    dense, dinfo = load_classifier(a.dense, dev)
    ld = nb_biased(brand_logits(dense, Hierarchy(labels, dev), crops, dinfo["input"], dinfo["rot"] == "deskew").cpu(), nb + 1, a.nb_bias)
    del dense
    pdn = ld.argmax(1).numpy()
    dense_ans = np.where(pdn < nb, pdn, np.where(pdn == nb + 1, NB, UNK))

    def score(ans, experts_run=None):
        bg, unk = kind == 2, kind == 1
        s = {"brand": float((ans[pos] == brand[pos]).mean()), "unk_masked": float((ans[unk] != NB).mean()),
             "bg_ok": float((ans[bg] == NB).mean()), "bg_brand": float((ans[bg] >= 0).mean())}
        if experts_run is not None:
            s["experts_per_crop"] = float(experts_run.mean())
            s["second_share"] = float((experts_run > 1).mean())
        return s

    res = {"groups": a.groups, "router": a.router, "experts": a.experts, "dense_ckpt": a.dense, "tau": a.tau, "nb_bias": a.nb_bias,
           "router_top1": float(route_ok[pos].mean()), "dense": score(dense_ans), "moe": {}}
    log("dense: " + " ".join(f"{k} {v:.4f}" for k, v in res["dense"].items()))
    for ob in a.other_bias:
        # per expert: answer (global brand / UNK / NB / other) and its confidence, for every crop
        ans_k, conf_k, other_k = {}, {}, {}
        for k, lb in raw.items():
            l = lb.clone()
            if ob:
                l[:, gls[k].nb + REJ_OTHER] -= ob
            p = torch.softmax(l, 1)
            c, am = p.max(1)
            am = am.numpy()
            gl = gls[k]
            g = np.where(am < gl.nb, gl.brand_ids[np.clip(am, 0, gl.nb - 1)], np.where(am == gl.nb + REJ_UNK, UNK, NB))
            ans_k[k], conf_k[k], other_k[k] = g, c.numpy(), am == gl.nb + REJ_OTHER
        idx = np.arange(len(ii))
        A1 = np.stack([ans_k[k] for k in range(n)])[k1, idx]
        C1 = np.stack([conf_k[k] for k in range(n)])[k1, idx]
        O1 = np.stack([other_k[k] for k in range(n)])[k1, idx]
        A2 = np.stack([ans_k[k] for k in range(n)])[k2, idx]
        C2 = np.stack([conf_k[k] for k in range(n)])[k2, idx]
        O2 = np.stack([other_k[k] for k in range(n)])[k2, idx]
        second = (rtop < a.tau) | O1
        ans = np.where(~second, A1,
              np.where(O1 & O2, UNK,
              np.where(O1, A2,
              np.where(O2, A1,
              np.where(C1 >= C2, A1, A2)))))
        run = 1 + second.astype(int)
        s = score(ans, run)
        res["moe"][f"{ob:g}"] = s
        log(f"other bias {ob:g}: " + " ".join(f"{k} {v:.4f}" for k, v in s.items()))
        print(" ".join(f"ob{ob:g}_{k}={v:.5g}" for k, v in s.items()), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
