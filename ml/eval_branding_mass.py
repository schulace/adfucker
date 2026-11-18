"""Sweeps a "branding mass" masking rule for stage-2 on stage-1 SEGMENT crops (as eval_segments.py).

run2 masks a segment when stage 2's argmax is a brand with probability >= t (accepted), or the
argmax is unknown branding. A brand guess that loses to the not-branding column is left alone,
even when most of the probability is spread over brands. The rule here also masks a segment when
the branding mass 1 - P(not branding) >= m:

    masked = (argmax brand and p >= t) or argmax == unknown or 1 - P(not branding) >= m

Per checkpoint (with its own reject threshold t, --thr CKPT=T) and per m in --mass, on every
--sets group: positives masked, not-branding segments (stage-1 false positives) masked, unknown
branding masked. m = 1.01 is the plain run2 rule.

Usage: python eval_branding_mass.py --cache C --library L --spend TSV --sets "NAME=SET,SET ..."
           [--mass 1.01,0.7,0.5,0.4,0.3,0.2] [--thr ckpt_stem=0.3]... CKPT...
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from cls_common import KIND_POS, KIND_UNK, Hierarchy, Labels, embed_all, load_checkpoint, load_shards, log

KIND_NOT = 2
SIZE = 48


@torch.no_grad()
def probs(model, crops, n_in, hier):
    e = embed_all(model, crops, SIZE, n_in)
    _, _, b = hier.levels(model.proto_logits(e))
    return torch.softmax(b, 1).cpu().numpy()


def rate(m):
    return float(m.mean()) if len(m) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--mass", default="1.01,0.7,0.5,0.4,0.3,0.2")
    ap.add_argument("--thr", action="append", default=[], help="ckpt_stem=T reject threshold per checkpoint (repeatable; default 0.06)")
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    hier = Hierarchy(labels, dev)
    nb = labels.nb
    thr = {k: float(v) for k, v in (s.split("=") for s in a.thr)}
    masses = [float(m) for m in a.mass.split(",")]
    cache = Path(a.cache)
    groups = {}
    for gs in a.sets.split():
        gname, sets = gs.split("=")
        d = load_shards([cache / s for s in sets.split(",")])
        crops = torch.from_numpy(d.pop("crops")).to(dev)
        _, _, tb = labels.targets(d["kind"], d["variant"])
        groups[gname] = (d, tb, crops)
        log(f"group {gname}: {len(tb)} crops, kinds {np.bincount(d['kind'], minlength=3).tolist()}")
    for ck in a.ckpts:
        model, info = load_checkpoint(ck, dev)
        stem = Path(ck).stem
        t = thr.get(stem, 0.06)
        for gname, (d, tb, crops) in groups.items():
            p = probs(model, crops, info["input"], hier)
            pred = p.argmax(1)
            conf = p[:, :nb].max(1)
            p_not = p[:, nb + 1]
            kind = d["kind"]
            pos, neg, unk = kind == KIND_POS, kind == KIND_NOT, kind == KIND_UNK
            # sanity: the not-branding column is the target of not-branding segments
            log(f"{stem} [{gname}] t {t}: argmax not-branding on not-branding segments {rate(pred[neg] == nb + 1):.3f}, "
                f"on unknown {rate(pred[unk] == nb + 1):.3f}, on positives {rate(pred[pos] == nb + 1):.3f}")
            for m in masses:
                masked = ((pred < nb) & (conf >= t)) | (pred == nb) | (1 - p_not >= m)
                right = masked & (pred == tb)
                log(f"  mass {m:.2f}: positives masked {rate(masked[pos]):.3f} (right brand {rate(right[pos]):.3f}) | "
                    f"not-branding masked {rate(masked[neg]):.3f} | unknown masked {rate(masked[unk]):.3f}")


if __name__ == "__main__":
    main()
