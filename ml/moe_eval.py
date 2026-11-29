"""Oracle-routing evaluation of the mixture-of-experts classifier (reports/moe_plan.md P2a check): each
held-out real crop goes to its true group's expert; compared with the single (dense) student.

Crops: the real-ad export (--real, ml/real_ads_flow_export.py), splits val + test (the held-out ads, as
train_joint.py's end-to-end evaluation and rot_cls_eval.py), brand positives, other branding, background.
Two sets: "hand" = hand-masked frames only (offset 0; rot_cls_eval.py --hand-only, 707 brand logos) and
"all" = with the flow-carried neighbours. Each model sees the crop as it was trained: deskewed if its rot is
deskew.

Per not-branding bias (--nb-bias, today's decision rule subtracts it from the not-branding logit):
  dense_brand          brand top-1 of the dense student (global argmax);
  dense_group_brand    the dense student restricted to the true group (brand logits of other groups collapsed
                       into one "other group" column, moe_common.collapse_brand_logits): what oracle routing
                       gives without any training, so the experts' own gain is moe_brand - dense_group_brand;
  moe_brand            the true group's expert (a crop it calls "other group" or a reject counts as wrong);
  moe_other_fr         share of positives the true expert calls "other group" (false reject: at run time
                       the second expert runs);
  moe_reject           share it calls unknown / not branding;
  unk_ok / foot_ok     other branding taken for branding (anything but not branding) / background taken for
                       not branding: dense, and for the experts the mean over experts (no true route);
  moe_any_brand_on_bg  background crops some expert calls a brand of its group (all experts run on them).
Also per group: n, dense, dense restricted, expert.

Usage: python ml/moe_eval.py --groups data/moe/groups_4.json --dense S.pt [--experts E0.pt E1.pt ...]
           --real DIR --library L --spend TSV --out OUT.json [--nb-bias 0 2]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cls_common import KIND_POS, Hierarchy, Labels, log
from moe_common import (REJ_NB, REJ_OTHER, REJ_UNK, GroupLabels, brand_logits, collapse_brand_logits, load_classifier,
                        load_groups, nb_biased)
from train_student import load_real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--dense", required=True, help="the single student to compare with (student or closed-loop checkpoint)")
    ap.add_argument("--experts", nargs="*", default=[], help="expert checkpoints, one per group (any order)")
    ap.add_argument("--real", required=True)
    ap.add_argument("--splits", default="1,2")
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--nb-bias", type=float, nargs="+", default=[0.0, 2.0])
    ap.add_argument("--other-bias", type=float, default=0.0,
                    help="subtracted from each expert's other-group logit before the argmax (decision-time trade-off: "
                         "background falls through to not branding more often, true logos call other group less)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    nb = labels.nb
    n_groups, gob = load_groups(a.groups, labels)
    gls = [GroupLabels(labels, gob, k) for k in range(n_groups)]
    hier = Hierarchy(labels, dev)

    rc, rm = load_real(a.real, labels)
    sel = np.isin(rm["split"], [int(s) for s in a.splits.split(",")]) & np.isin(rm["kind"], [KIND_POS, 1, 2])
    ii = np.nonzero(sel)[0]
    crops = torch.from_numpy(np.ascontiguousarray(rc[ii])).to(dev)
    kind = rm["kind"][ii]
    brand = rm["brand"][ii]
    hand = rm["offset"][ii] == 0 if "offset" in rm else np.ones(len(ii), bool)
    pos = (kind == KIND_POS) & (brand >= 0)
    grp = np.where(pos, gob[np.clip(brand, 0, None)], -1)
    log(f"held-out crops {len(ii)}: positives {int(pos.sum())} (hand-masked {int((pos & hand).sum())}), other branding "
        f"{int((kind == 1).sum())}, background {int((kind == 2).sum())}")

    dense, dinfo = load_classifier(a.dense, dev)
    lb_dense = brand_logits(dense, hier, crops, dinfo["input"], dinfo["rot"] == "deskew").cpu()
    n_params = lambda m: int(sum(p.numel() for p in m.parameters()))
    params = {"dense": n_params(dense), "experts": {}}
    del dense
    experts = {}
    exp_stats = {}
    for p in a.experts:
        m, info = load_classifier(p, dev)
        assert info["kind"] == "expert", p
        k = info["ck"]["expert"]
        assert info["ck"]["groups_json"]["group_of_brand"] == json.load(open(a.groups))["group_of_brand"], \
            f"{p} was trained on a different partition"
        lb = brand_logits(m, Hierarchy(gls[k], dev), crops, info["input"], info["rot"] == "deskew").cpu()
        experts[k] = lb
        params["experts"][k] = n_params(m)
        h = info["ck"].get("history") or [{}]
        exp_stats[k] = {"steps": info["ck"].get("steps"), "n_brands": len(info["ck"]["brand_ids"]),
                        "n_variants": info["ck"]["nv"], "seconds": float(sum(x.get("seconds", 0) for x in h)),
                        "step_s": h[-1].get("step_s"), "last_val": {kk: v for kk, v in h[-1].items() if kk.startswith(("real_", "syn_"))}}
        del m
    have = sorted(experts)
    log(f"experts: {have} of {n_groups}")

    params["experts_total"] = int(sum(params["experts"].values()))
    res = {"groups": a.groups, "dense": a.dense, "experts": a.experts, "n_groups": n_groups, "params": params,
           "expert_stats": exp_stats, "sets": {}}
    for set_name, smask in (("hand", hand), ("all", np.ones(len(ii), bool))):
        R = {}
        for bias in a.nb_bias:
            r = {}
            ld = nb_biased(lb_dense, nb + 1, bias)
            pd = ld.argmax(1).numpy()
            P = pos & smask
            r["n_pos"] = int(P.sum())
            r["dense_brand"] = float((pd[P] == brand[P]).mean())
            r["dense_unk_ok"] = float((pd[(kind == 1) & smask] != nb + 1).mean())
            r["dense_foot_ok"] = float((pd[(kind == 2) & smask] == nb + 1).mean())
            ok_r = np.zeros(len(ii), bool)
            ok_e = np.zeros(len(ii), bool)
            fr = np.zeros(len(ii), bool)
            rj = np.zeros(len(ii), bool)
            covered = np.zeros(len(ii), bool)
            per_group = []
            unk_ok, foot_ok = [], []
            any_brand_bg = np.zeros(len(ii), bool)
            for k, gl in enumerate(gls):
                m = P & (grp == k)
                lr = collapse_brand_logits(ld, gl, nb)
                pr = lr.argmax(1).numpy()
                bl = gl.b_local[np.clip(brand, 0, None)]
                ok_r[m] = pr[m] == bl[m]
                g = {"group": k, "n": int(m.sum()), "dense": float((pd[m] == brand[m]).mean()) if m.any() else None,
                     "dense_group": float(ok_r[m].mean()) if m.any() else None}
                if k in experts:
                    le = nb_biased(experts[k], gl.nb + REJ_NB, bias)
                    if a.other_bias:
                        le = le.clone(); le[:, gl.nb + REJ_OTHER] -= a.other_bias
                    pe = le.argmax(1).numpy()
                    covered |= m
                    ok_e[m] = pe[m] == bl[m]
                    fr[m] = pe[m] == gl.nb + REJ_OTHER
                    rj[m] = (pe[m] == gl.nb) | (pe[m] == gl.nb + REJ_NB)
                    g["expert"] = float(ok_e[m].mean()) if m.any() else None
                    g["expert_other_fr"] = float(fr[m].mean()) if m.any() else None
                    unk_ok.append(float((pe[(kind == 1) & smask] != gl.nb + REJ_NB).mean()))
                    foot_ok.append(float((pe[(kind == 2) & smask] == gl.nb + REJ_NB).mean()))
                    # what this expert calls background (all experts see it: no true route)
                    pb = pe[(kind == 2) & smask]
                    g["bg_calls"] = {"brand": float((pb < gl.nb).mean()), "unknown": float((pb == gl.nb + REJ_UNK).mean()),
                                     "not_branding": float((pb == gl.nb + REJ_NB).mean()),
                                     "other_group": float((pb == gl.nb + REJ_OTHER).mean())}
                    any_brand_bg |= pe < gl.nb
                per_group.append(g)
            r["dense_group_brand"] = float(ok_r[P].mean())
            if have:
                C = P & covered
                r["n_pos_covered"] = int(C.sum())
                r["dense_brand_covered"] = float((pd[C] == brand[C]).mean())
                r["dense_group_brand_covered"] = float(ok_r[C].mean())
                r["moe_brand"] = float(ok_e[C].mean())
                r["moe_other_fr"] = float(fr[C].mean())
                r["moe_reject"] = float(rj[C].mean())
                r["moe_unk_ok_mean"] = float(np.mean(unk_ok))
                r["moe_foot_ok_mean"] = float(np.mean(foot_ok))
                bg = (kind == 2) & smask
                r["moe_any_brand_on_bg"] = float(any_brand_bg[bg].mean())
            r["per_group"] = per_group
            R[f"bias{bias:g}"] = r
            log(f"{set_name} bias {bias:g}: " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in r.items() if k != "per_group"))
            print(" ".join(f"{set_name}_b{bias:g}_{k}={v:.5g}" if isinstance(v, float) else f"{set_name}_b{bias:g}_{k}={v}"
                           for k, v in r.items() if k != "per_group"), flush=True)
        res["sets"][set_name] = R
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
