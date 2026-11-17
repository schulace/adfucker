"""Crop counts of stage-2 shard sets and packs (for the report): per set the crops by kind, and for
test sets the per-brand coverage (clean positive crops, distinct instances, crops >= 80 px).

Usage: python cls_data_stats.py --cache C --library L --spend TSV --out F.json [--sets S ...]
           [--test-sets S ...] [--packs NAME ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cls_common import KIND_POS, Labels, load_shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", default=[])
    ap.add_argument("--test-sets", nargs="*", default=[])
    ap.add_argument("--packs", nargs="*", default=[])
    a = ap.parse_args()
    L = Labels(a.library, a.spend)
    cache = Path(a.cache)
    res = {"sets": {}, "test": {}, "packs": {}, "brands": L.brands}
    for s in a.sets + a.test_sets:
        d = load_shards([cache / s], with_crops=False)
        pos = d["kind"] == KIND_POS
        clips = len(list((cache / s).glob("clip_*.npz")))
        r = {"clips": clips, "crops": int(len(d["kind"])), "kinds": np.bincount(d["kind"], minlength=4).tolist(),
             "pos_clean": int((pos & (d["jit"] == 0)).sum()),
             "variants": int(len(np.unique(d["variant"][pos]))), "brands": int(len(np.unique(L.v2b[d["variant"][pos]])))}
        res["sets"][s] = r
        print(s, r, flush=True)
    if a.test_sets:
        d = load_shards([cache / s for s in a.test_sets], with_crops=False)
        P = (d["kind"] == KIND_POS) & (d["jit"] == 0)
        b = L.v2b[d["variant"][P]]
        inst = d["set"][P].astype(np.int64) * 10**8 + d["clip"][P].astype(np.int64) * 1000 + d["inst"][P]
        big = d["vis"][P] >= 80
        per = []
        for bi in range(L.nb):
            m = b == bi
            per.append({"brand": L.brands[bi], "crops": int(m.sum()), "instances": int(len(np.unique(inst[m]))),
                        "crops_ge80": int((m & big).sum()), "variants": int(len(np.unique(d["variant"][P][m])))})
        res["test"] = {"sets": a.test_sets, "per_brand": per, "pos_clean": int(P.sum()), "pos_clean_ge80": int(big.sum()),
                       "instances": int(len(np.unique(inst))),
                       "look_heldout": int(((d["kind"] == 3) & (d["font_split"] == 1)).sum()),
                       "footage": int((d["kind"] == 2).sum()), "unknown_clean": int(((d["kind"] == 1) & (d["jit"] == 0)).sum()),
                       "jit": np.bincount(d["jit"][d["kind"] == KIND_POS], minlength=3).tolist(),
                       "vis_bins": {k: int(((d["vis"][P] >= lo) & (d["vis"][P] < hi)).sum())
                                    for k, lo, hi in (("0-40", 0, 40), ("40-80", 40, 80), ("80-200", 80, 200), ("200-inf", 200, 1e9))},
                       "surface": np.bincount(d["surface"][P], minlength=3).tolist()}
        c = np.array([p["crops"] for p in per])
        print(f"test: {P.sum()} clean positive crops, brands covered {(c > 0).sum()}/{L.nb}, min {c.min()} median {np.median(c)}", flush=True)
    for p in a.packs:
        z = np.load(cache / "packs" / p / "meta.npz")
        kind, src, var = z["kind"], z["src"], z["variant"]
        pos = kind == KIND_POS
        res["packs"][p] = {"crops": int(len(kind)), "kinds": np.bincount(kind, minlength=4).tolist(),
                           "rendered": int((src == 1).sum()), "synth": int((src == 0).sum()),
                           "synth_pos": int((pos & (src == 0)).sum()),
                           "variants_synth": int(len(np.unique(var[pos & (src == 0)]))),
                           "variants_all": int(len(np.unique(var[pos]))),
                           "names": json.loads(str(z["names"]))}
        print(p, res["packs"][p], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
