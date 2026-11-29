"""Shared pieces of the mixture-of-experts classifier (reports/moe_plan.md, reports/moe_format.md): brand
groups, the per-group label hierarchy, the expert model (today's student with an "other group" reject
column), loading any classifier checkpoint, knowledge distillation restricted to a group, and crop prep.

Expert logits: variant level [B, nvg + 3] = [group variants (global order), LSE(unknown protos),
LSE(not-branding protos), LSE(other-group protos)]; design / brand levels group the variant columns by
logsumexp and pass the three reject columns through (cls_common.Hierarchy does that unchanged).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cls_common import (MODELS, N_NB_PROTO, N_UNK_PROTO, Classifier, Hierarchy, crop_skew, eval_batch, load_checkpoint,
                        rotate_crops, to_float)

N_OTHER_PROTO = 4
REJ_UNK, REJ_NB, REJ_OTHER = 0, 1, 2  # offsets after the group's brands / designs / variants


def load_groups(path, labels):
    """groups_N.json -> (n_groups, group_of_brand int array over labels.brands). Checks the brand list."""
    g = json.load(open(path))
    assert g["brands"] == labels.brands, f"{path}: brand list differs from the library's"
    gob = np.array([g["group_of_brand"][b] for b in labels.brands])
    assert gob.min() >= 0 and gob.max() < g["n_groups"]
    return g["n_groups"], gob


class GroupLabels:
    """The slice of cls_common.Labels belonging to one group: group variants / designs / brands in global
    order, local maps v2d / v2b, the group's spend share (for Hierarchy), and global -> local index maps
    (-1 = outside the group)."""

    def __init__(self, labels, gob, k):
        self.k = k
        self.brand_ids = np.nonzero(gob == k)[0]
        in_g = np.isin(labels.v2b, self.brand_ids)
        self.variant_ids = np.nonzero(in_g)[0]
        self.design_ids = np.unique(labels.v2d[self.variant_ids])
        self.nv, self.nd, self.nb = len(self.variant_ids), len(self.design_ids), len(self.brand_ids)
        self.v_local = np.full(labels.nv, -1)
        self.v_local[self.variant_ids] = np.arange(self.nv)
        self.d_local = np.full(labels.nd, -1)
        self.d_local[self.design_ids] = np.arange(self.nd)
        self.b_local = np.full(labels.nb, -1)
        self.b_local[self.brand_ids] = np.arange(self.nb)
        self.v2d = self.d_local[labels.v2d[self.variant_ids]]
        self.v2b = self.b_local[labels.v2b[self.variant_ids]]
        sp = labels.spend[self.brand_ids]
        self.share = sp / sp.sum()
        self.variants = [labels.variants[i] for i in self.variant_ids]
        self.designs = [labels.designs[i] for i in self.design_ids]
        self.brands = [labels.brands[i] for i in self.brand_ids]
        self.other_variant_ids = np.nonzero(~in_g)[0]

    def targets(self, labels, kind, variant):
        """Local (tv, td, tb) of pack crops: group positives -> their local classes, other-group positives
        -> other group, unknown -> unknown, footage / look-alike -> not branding (at every level)."""
        kind = np.asarray(kind)
        variant = np.asarray(variant).astype(np.int64)
        pos = kind == 0
        vl = self.v_local[np.clip(variant, 0, None)]
        mine = pos & (vl >= 0)
        rej = np.where(pos, REJ_OTHER, np.where(kind == 1, REJ_UNK, REJ_NB))
        vv = np.clip(vl, 0, None)
        tv = np.where(mine, vl, self.nv + rej)
        td = np.where(mine, self.v2d[vv], self.nd + rej)
        tb = np.where(mine, self.v2b[vv], self.nb + rej)
        return tv, td, tb, mine, pos & ~mine


class ExpertClassifier(Classifier):
    """cls_common.Classifier over a group's variants plus N_OTHER_PROTO "other group" prototypes."""

    def __init__(self, arch, nv, n_other=N_OTHER_PROTO, dim=128, s=16.0):
        nn.Module.__init__(self)
        self.arch = arch
        self.net = MODELS[arch][0](dim)
        self.nv = nv
        self.n_other = n_other
        self.protos = nn.Parameter(F.normalize(torch.randn(nv + N_UNK_PROTO + N_NB_PROTO + n_other, dim), dim=1))
        self.s = s

    def proto_logits(self, emb, protos=None):
        p = F.normalize(self.protos if protos is None else protos, dim=1)
        l = self.s * emb @ p.T
        nv, a, b = self.nv, self.nv + N_UNK_PROTO, self.nv + N_UNK_PROTO + N_NB_PROTO
        lse = lambda x: torch.logsumexp(x, 1, keepdim=True)
        return torch.cat([l[:, :nv], lse(l[:, nv:a]), lse(l[:, a:b]), lse(l[:, b:])], 1)


def expert_from_student(student, gl, n_other, seed=0):
    """An expert initialised from a student: the same embedding net, the group's variant prototypes and the
    unknown / not-branding prototypes copied; each other-group prototype starts at the normalised mean of a
    random quarter-share of the other groups' variant prototypes."""
    e = ExpertClassifier(student.arch, gl.nv, n_other, s=student.s)
    e.net.load_state_dict(student.net.state_dict())
    P = student.protos.detach().cpu()
    nv = student.nv
    rng = np.random.default_rng(seed)
    ov = gl.other_variant_ids
    other = []
    for j in range(n_other):
        if len(ov):
            pick = rng.choice(ov, size=max(1, len(ov) // n_other), replace=False)
            other.append(F.normalize(F.normalize(P[pick], dim=1).mean(0), dim=0))
        else:  # one group (N = 1): nothing is "other group"; random rows, never trained towards
            other.append(F.normalize(torch.from_numpy(rng.standard_normal(P.shape[1])).float(), dim=0))
    with torch.no_grad():
        e.protos.copy_(torch.cat([P[gl.variant_ids], P[nv:nv + N_UNK_PROTO + N_NB_PROTO], torch.stack(other)]))
    return e


def load_classifier(path, device):
    """Any classifier checkpoint: a student / teacher (cls_common.load_checkpoint), a closed-loop joint
    checkpoint (train_joint.py, its classifier), or an expert (train_expert.py). -> (model on device, eval,
    info dict with arch / input / rot / kind / ck)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") == "moe_expert":
        m = ExpertClassifier(ck["arch"], ck["nv"], ck["n_other"])
        m.load_state_dict(ck["state"])
        info = {"arch": ck["arch"], "input": ck["input"], "rot": ck["rot"], "kind": "expert", "ck": ck}
    elif "cls" in ck:
        from cls_export_burn import load_student
        m, c = load_student(path)
        info = {"arch": c["arch"], "input": 48, "rot": c["rot"], "kind": "joint", "ck": c}
    else:
        del ck
        m, c = load_checkpoint(path, torch.device("cpu"))
        info = {"arch": c["arch"], "input": c["input"], "rot": c.get("rot", "none"), "kind": "student", "ck": c}
    return m.to(device).eval(), info


def collapse_logits(lv, gl, nv):
    """Global variant logits [B, nv + 2] -> the group's [B, nvg + 3]: group variants, unknown, not branding,
    LSE of the other groups' variants. Softmax over the result = the global softmax with the other groups'
    mass collapsed into one column (no renormalisation needed)."""
    gv = torch.as_tensor(gl.variant_ids, device=lv.device)
    ov = torch.as_tensor(gl.other_variant_ids, device=lv.device)
    if len(ov) == 0:  # N = 1: no other group (a large negative logit, not -inf: KL stays finite)
        return torch.cat([lv[:, gv], lv[:, nv:nv + 2], torch.full_like(lv[:, :1], -1e4)], 1)
    return torch.cat([lv[:, gv], lv[:, nv:nv + 2], torch.logsumexp(lv[:, ov], 1, keepdim=True)], 1)


def collapse_brand_logits(lb, gl, nb):
    """Global brand logits [B, nb + 2] -> [B, nbg + 3] (group brands, unknown, not branding, LSE(other brands)):
    the dense student's decision restricted to a group (the oracle-routing control without training)."""
    gb = torch.as_tensor(gl.brand_ids, device=lb.device)
    m = torch.ones(nb, dtype=torch.bool, device=lb.device)
    m[gb] = False
    rest = torch.logsumexp(lb[:, :nb][:, m], 1, keepdim=True) if m.any() else torch.full_like(lb[:, :1], -1e4)
    return torch.cat([lb[:, gb], lb[:, nb:nb + 2], rest], 1)


def group_hierarchy(gl, device):
    return Hierarchy(gl, device)


@torch.no_grad()
def brand_logits(model, hier, crops_u8, n_in, deskew, batch=1024):
    """Brand-level logits of 128 px crops (uint8 [N,S,S,3] on the GPU), optionally deskewed first (as
    rot_cls_eval.py / train_student.py --rot deskew): students see the 48 px area-downscaled crop, teachers
    (input 112) the whole crop resized."""
    r = 48 if n_in == 48 else crops_u8.shape[1]
    out = []
    for i in range(0, len(crops_u8), batch):
        x = crops_u8[i:i + batch]
        if deskew:
            f = to_float(x)
            f = rotate_crops(f, crop_skew(f))
            x = (f * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.embed(eval_batch(x, r, n_in))
        _, _, lb = hier.levels(model.proto_logits(e.float()))
        out.append(lb.float())
    return torch.cat(out)


def nb_biased(lb, nb_col, bias):
    """Today's decision rule: subtract the not-branding bias from the not-branding column."""
    if not bias:
        return lb
    lb = lb.clone()
    lb[:, nb_col] -= bias
    return lb


def default_groups_path(n):
    return Path("data/moe") / f"groups_{n}.json"
