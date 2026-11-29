"""Trains the experts of the mixture-of-experts classifier (reports/moe_plan.md P2a): each is today's 48 px
student, started from an initial student (the P0 student, or the closed-loop classifier), with its head
restricted to one brand group (data/moe/groups_N.json, ml/moe_partition.py) plus the reject outputs.

All experts given (--experts K ... or all) train in one process, one after another, on one crop store built
once (the packs are read once per N, not once per expert). Each expert keeps its own atomic checkpoint and
resumes on its own; a finished expert (OUT_DIR/expert_K.pt without a resume file) is skipped.

Head (moe_common.ExpertClassifier): the group's variant prototypes (copied from --init), the 4 unknown-branding
and 8 not-branding prototypes (copied), and --n-other "other group" prototypes. Variant logits [nvg + 3] =
[group variants, LSE(unknown), LSE(not branding), LSE(other group)]; design / brand levels by logsumexp,
the three reject columns passed through.

Data, as train_student.py (same packs, rendered views, real flow crops, augmentation, deskew view):
  * group positives: their variant / design / brand (real crops: brand only, as train_student.py);
  * other groups' positives: "other group" at every level;
  * unknown branding / footage / look-alikes / segment negatives: unknown / not branding, as today.
Compute per N stays about constant (the expert-count sweep, scripts/moe_sweep.sh): an epoch is every group
positive once plus a fresh random sample of the shared negatives, stratified by class (unknown, not branding,
other group): --neg-frac of each class (default 1 / N), but at least --neg-floor crops per class (default 2048;
all of them if fewer). So N experts together see about one dense-student epoch per epoch. N = 1 (one group
holding every brand, no other-group crops) is the dense control: the same recipe continued from --init.
Loss = spend-weighted hierarchical CE (weights normalised over all positives as in the dense student, so a
crop weighs the same in its expert as in the dense student; other-group crops x --other-weight)
     + --kd * T^2 KL on the teacher's variant logits collapsed to the group (moe_common.collapse_logits: group
       variants, unknown, not branding, and the other groups' mass summed into the "other group" column)
     + --emb * (1 - cos(student embedding, teacher embedding)).
The teacher is the DINOv2 teacher (or, until it exists, a stand-in student / closed-loop checkpoint). As for
the P0 student: --rot deskew --teacher-view same (the teacher sees exactly the student's deskewed view).

Order of the per-crop views (as train_student.py): augment (augment_128, or augment_strong with --aug-strong:
perspective + colour) on the upright crop -> rotate_views (--rot deskew: random rotation, then levelled by the
crop's gradient skew, as at run time) -> student degradation to 48 px; the teacher sees the rotated/deskewed
view (--teacher-view same) or the upright augmented one.

Validation per epoch on the real val split (split 1): ex_real_brand (group positives, brand top-1 within the
group), ex_real_other_fr (group positives called "other group"), ex_real_other_ok (other groups' positives
called "other group"), ex_real_unk_ok (other branding taken for branding: anything but not branding),
ex_real_foot_ok (background taken for not branding); with --val-views, the same on synthetic views (ex_syn_*).

Checkpoints: OUT_DIR/expert_K.pt.resume.pt (atomic, .bak of the previous) every --ckpt-steps steps and at every
epoch end, with the epoch's sample order, so a rerun of the same command resumes mid-epoch. --max-steps (smoke
tests) stops each expert there but keeps its resume file (a rerun without it continues). Final: expert_K.pt.

Usage: python ml/train_expert.py --groups data/moe/groups_10.json --experts all --init P0.pt --teacher T.pt
           --library L --spend TSV [--pack P ...] [--extra-views V ...] [--real DIR] --out-dir RUN/n10
"""
import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dash import emit

from cls_common import (KIND_POS, SOURCE_SEGMENT, GpuUtil, Hierarchy, Labels, augment_128, augment_strong,
                        hier_loss, log, normalise, rotate_views, to_float)
from moe_common import (N_OTHER_PROTO, REJ_NB, REJ_OTHER, REJ_UNK, GroupLabels, brand_logits, collapse_logits,
                        expert_from_student, load_classifier, load_groups)
from train_student import add_views, build_split_store, build_store, load_packs, load_real, load_views, student_view


def group_targets(gl, rows):
    """Local (tv, td, tb, w multiplier, role) of every training row for group gl. rows: global per-row arrays
    kind, variant (-1 for real crops), brand (-1 = none), real (bool). Pack / view rows: group positives their
    local classes; real rows: group brand positives brand-only (variant / design -100, brand weight x2, as
    train_student.real_targets); other groups' positives -> other group; unknown -> unknown; the rest -> not
    branding. role: 0 group positive, 1 other-group positive, 2 unknown, 3 not branding."""
    kind, variant, brand, real = rows["kind"], rows["variant"], rows["brand"], rows["real"]
    pos = (kind == KIND_POS) & (brand >= 0)
    bl = gl.b_local[np.clip(brand, 0, None)]
    mine = pos & (bl >= 0)
    other = pos & ~mine
    vl = gl.v_local[np.clip(variant, 0, None)]
    vv = np.clip(vl, 0, None)
    rej = np.where(other, REJ_OTHER, np.where(kind == 1, REJ_UNK, REJ_NB))
    brand_only = mine & real
    tv = np.where(brand_only, -100, np.where(mine, vl, gl.nv + rej))
    td = np.where(brand_only, -100, np.where(mine, gl.v2d[vv], gl.nd + rej))
    tb = np.where(mine, bl, gl.nb + rej)
    wm = np.where(brand_only, 2.0, 1.0)
    role = np.where(mine, 0, np.where(other, 1, np.where(kind == 1, 2, 3)))
    return tv, td, tb, wm, role


@torch.no_grad()
def validate(model, hier, gl, sets, n_in, deskew):
    model.eval()
    res = {}
    nbg = gl.nb
    for name, d in sets.items():
        _, _, tb, _, role = group_targets(gl, d["rows"])
        tb, role = torch.from_numpy(tb).to(d["crops"].device), torch.from_numpy(role).to(d["crops"].device)
        pred = brand_logits(model, hier, d["crops"], n_in, deskew).argmax(1)
        if (role == 0).any():
            res[f"{name}_brand"] = (pred[role == 0] == tb[role == 0]).float().mean().item()
            res[f"{name}_other_fr"] = (pred[role == 0] == nbg + REJ_OTHER).float().mean().item()
        if (role == 1).any():
            res[f"{name}_other_ok"] = (pred[role == 1] == nbg + REJ_OTHER).float().mean().item()
        if (role == 2).any():
            res[f"{name}_unk_ok"] = (pred[role == 2] != nbg + REJ_NB).float().mean().item()
        if (role == 3).any():
            res[f"{name}_foot_ok"] = (pred[role == 3] == nbg + REJ_NB).float().mean().item()
    model.train()
    return res


def load_data(a, labels, dev):
    """Training crops (list of arrays, in store order) and global per-row arrays, plus validation sets."""
    crops_list, cols = [], {k: [] for k in ("kind", "variant", "brand", "real", "w", "kd_w", "keep")}

    def add(c, **kv):
        crops_list.append(c)
        for k in cols:
            cols[k].append(np.asarray(kv[k]))

    if a.pack or a.extra_views:
        if a.pack:
            pc, tr = load_packs(a.pack)
        else:  # views only: an empty meta to append to
            pc, tr = [], {k: np.zeros(0, dt) for k, dt in (("kind", np.int8), ("variant", np.int16), ("src", np.int8),
                                                           ("source", np.int8), ("seg_cov", np.float32), ("seg_frac", np.float32))}
            tr["names"] = {"sets": [], "refs": []}
        if a.extra_views:
            add_views(pc, tr, a.extra_views)
        kind = tr["kind"].astype(np.int64)
        variant = tr["variant"].astype(np.int64)
        pos = kind == KIND_POS
        brand = np.where(pos, labels.v2b[np.clip(variant, 0, None)], -1)
        w = labels.sample_weights(kind, variant, a.alpha)
        seg = tr["source"] == SOURCE_SEGMENT
        seg_pos, seg_neg = seg & pos, seg & ~pos
        keep = np.ones(len(kind), bool)
        if a.seg_ambig > 0:
            keep &= ~(seg & (kind == 2) & (np.maximum(tr["seg_cov"], tr["seg_frac"]) >= a.seg_ambig))
        if a.seg_min_frac > 0:
            keep &= ~(seg_pos & (tr["seg_frac"] < a.seg_min_frac))
        kd_w = np.where(seg_neg, a.kd_seg_neg, 1.0).astype(np.float32)
        o0 = 0
        for c in pc:  # rows of each memmap
            sl = slice(o0, o0 + len(c))
            add(c, kind=kind[sl], variant=variant[sl], brand=brand[sl], real=np.zeros(len(c), bool), w=w[sl], kd_w=kd_w[sl],
                keep=keep[sl])
            o0 += len(c)
        log(f"packs {a.pack} + views {a.extra_views}: {len(kind)} crops ({int(pos.sum())} positives)")
    val_sets = {}
    if a.real:
        rc, rm = load_real(a.real, labels)
        kind, brand = rm["kind"].astype(np.int64), rm["brand"].astype(np.int64)
        pos = kind == KIND_POS
        w = np.ones(len(kind))
        if pos.any():
            ws = labels.spend[brand[pos]] ** a.alpha
            w[pos] = ws / ws.mean()
        ok = np.isin(kind, [KIND_POS, 1, 2])
        ii = np.nonzero((rm["split"] == 0) & ok)[0]
        add(np.ascontiguousarray(rc[ii]), kind=kind[ii], variant=np.full(len(ii), -1), brand=brand[ii],
            real=np.ones(len(ii), bool), w=w[ii] * a.real_weight, kd_w=np.full(len(ii), a.kd_real, np.float32),
            keep=np.ones(len(ii), bool))
        vi = np.nonzero((rm["split"] == 1) & ok)[0]
        val_sets["real"] = {"crops": torch.from_numpy(np.ascontiguousarray(rc[vi])).to(dev),
                            "rows": {"kind": kind[vi], "variant": np.full(len(vi), -1), "brand": brand[vi],
                                     "real": np.ones(len(vi), bool)}}
        log(f"real crops {a.real}: train {len(ii)} ({int(pos[ii].sum())} positives), val {len(vi)}")
    if a.val_views:
        vc, vv = load_views(a.val_views)
        val_sets["syn"] = {"crops": torch.from_numpy(np.ascontiguousarray(vc)).to(dev),
                           "rows": {"kind": np.zeros(len(vv), np.int64), "variant": vv, "brand": labels.v2b[vv],
                                    "real": np.zeros(len(vv), bool)}}
    assert crops_list, "no training data: give --pack, --extra-views and/or --real"
    rows = {k: np.concatenate(v) for k, v in cols.items()}
    return crops_list, rows, val_sets


def train_one(a, k, ctx):
    """Trains expert k on the shared store; resumable from OUT_DIR/expert_k.pt.resume.pt."""
    dev, labels, n_groups, gob, rows, store = ctx["dev"], ctx["labels"], ctx["n_groups"], ctx["gob"], ctx["rows"], ctx["store"]
    teacher, t_in, n_in = ctx["teacher"], ctx["t_in"], ctx["n_in"]
    out = Path(a.out_dir) / f"expert_{k}.pt"
    resume = Path(str(out) + ".resume.pt")
    if out.exists() and not resume.exists():
        log(f"expert {k}: {out} exists, skipped")
        return
    gl = GroupLabels(labels, gob, k)
    hier = Hierarchy(gl, dev)
    tv, td, tb, wm, role = group_targets(gl, rows)
    w = rows["w"] * wm * np.where(role == 1, a.other_weight, 1.0)
    T_ = {"tv": torch.from_numpy(tv).to(dev), "td": torch.from_numpy(td).to(dev), "tb": torch.from_numpy(tb).to(dev)}
    w_t = torch.from_numpy(w).float().to(dev)
    kd_w_t = torch.from_numpy(rows["kd_w"]).float().to(dev)
    use_kd_w = bool((rows["kd_w"] != 1.0).any())
    keep = rows["keep"]
    pos_idx = torch.from_numpy(np.nonzero(keep & (role == 0))[0]).to(dev)
    neg_frac = a.neg_frac or 1.0 / n_groups
    neg = []  # (indices, per-epoch count) per negative class: other group, unknown, not branding
    for r, name in ((1, "other group"), (2, "unknown"), (3, "not branding")):
        ix = torch.from_numpy(np.nonzero(keep & (role == r))[0]).to(dev)
        neg.append((ix, min(len(ix), max(a.neg_floor, int(round(neg_frac * len(ix)))))))
    n_epoch = len(pos_idx) + sum(n for _, n in neg)
    log(f"expert {k}/{n_groups}: {gl.nb} brands, {gl.nd} designs, {gl.nv} variants; per epoch {len(pos_idx)} group positives + "
        + ", ".join(f"{n} of {len(ix)} {nm}" for (ix, n), nm in zip(neg, ("other group", "unknown", "not branding")))
        + f" (frac {neg_frac:.4f}, floor {a.neg_floor})")

    torch.manual_seed(a.seed * 1000 + k)
    model = expert_from_student(ctx["init"], gl, a.n_other, a.seed * 1000 + k).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(n_epoch / a.batch)
    total = total_full = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = min(steps_per_epoch, max(1, total_full // 10))
    sizes, probs = ctx["sizes"], ctx["probs"]
    g = torch.Generator(device=dev)
    g.manual_seed(a.seed * 1000 + k)
    step, hist, ep0, pos0, order = 0, [], 0, 0, None
    out.parent.mkdir(parents=True, exist_ok=True)
    if resume.exists():
        r = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        g.set_state(r["g"].cpu())
        step, hist, ep0, pos0, order = r["step"], r["hist"], r["epoch"], r["pos"], r["order"]
        log(f"expert {k}: resumed from {resume}: epoch {ep0 + 1}, position {pos0}, step {step}")
    log(f"expert {k}: {steps_per_epoch} steps/epoch, {total_full} steps")

    def save_resume(ep, pos, order):
        tmp = str(resume) + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "g": g.get_state(), "step": step, "hist": hist,
                    "epoch": ep, "pos": pos, "order": order}, tmp)
        if resume.exists():
            shutil.copyfile(resume, str(resume) + ".bak")
        os.replace(tmp, resume)

    aug = augment_strong if a.aug_strong else augment_128
    gpu = ctx["gpu"]
    gpu.take()
    T = a.T
    done = step >= total
    for ep in range(ep0, a.epochs):
        if done:
            break
        t0 = time.time()
        if order is None:
            ids = torch.cat([pos_idx] + [ix[torch.randperm(len(ix), device=dev, generator=g)[:n]] for ix, n in neg])
            order = ids[torch.randperm(len(ids), device=dev, generator=g)]
            pos0 = 0
        sums = torch.zeros(4, device=dev)
        cnt, t_steps, n_steps = 0, 0.0, 0
        for i in range(pos0, len(order), a.batch):
            ts = time.time()
            idx = order[i:i + a.batch]
            f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_full)))
            for pg in opt.param_groups:
                pg["lr"] = a.lr * f
            with torch.no_grad():
                x = aug(to_float(store[idx]), g)
                xr = rotate_views(x, a.rot, g)
                xs = student_view(xr, n_in, g, sizes, probs).contiguous(memory_format=torch.channels_last)
                if teacher is not None:
                    xt = normalise(F.interpolate(xr if a.teacher_view == "same" else x, size=(t_in, t_in), mode="bilinear",
                                                 align_corners=False))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        et = teacher.embed(xt.contiguous(memory_format=torch.channels_last))
                    lt = collapse_logits(teacher.proto_logits(et), gl, labels.nv)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                es = model.embed(xs)
            ls = model.proto_logits(es)
            hard = hier_loss(ls, hier, T_["tv"][idx], T_["td"][idx], T_["tb"][idx], w_t[idx])
            loss = hard
            kd = emb = torch.zeros((), device=dev)
            if teacher is not None:
                kw = kd_w_t[idx] if use_kd_w else None
                if a.kd > 0:
                    kl = F.kl_div(F.log_softmax(ls / T, 1), F.log_softmax(lt / T, 1), log_target=True, reduction="none").sum(1)
                    kd = (kl.mean() if kw is None else (kl * kw).mean()) * T * T
                    loss = loss + a.kd * kd
                if a.emb > 0:
                    ce = 1 - (es * et).sum(1)
                    emb = ce.mean() if kw is None else (ce * kw).mean()
                    loss = loss + a.emb * emb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([loss.detach(), hard.detach(), kd.detach(), emb.detach()]) * len(idx)
            cnt += len(idx)
            step += 1
            if step % 50 == 0:
                torch.cuda.synchronize()
                emit(expert=k, step=step, step_total=total, train_loss=loss.item())
            t_steps += time.time() - ts
            n_steps += 1
            if a.max_steps and step >= a.max_steps:
                done = True
                if step < total_full:  # stopped early: a rerun without --max-steps (or a larger one) continues here
                    save_resume(ep, i + a.batch, order)
                break
            if step % a.ckpt_steps == 0 and i + a.batch < len(order):  # (the epoch end saves anyway)
                save_resume(ep, i + a.batch, order)
        torch.cuda.synchronize()
        util, _ = gpu.take()
        el = time.time() - t0
        v = validate(model, hier, gl, ctx["val_sets"], n_in, a.rot == "deskew")
        gpu.take()
        L = (sums / max(cnt, 1)).tolist()
        hist.append({"epoch": ep + 1, "loss": L[0], "hard": L[1], "kd": L[2], "emb": L[3], "gpu_util": util, "seconds": el,
                     "step_s": t_steps / max(n_steps, 1), "steps": n_steps, **v})
        emit(expert=k, epoch=ep + 1, epoch_total=a.epochs, step=step, step_total=total, loss=L[0], hard=L[1], kd=L[2], emb=L[3],
             gpu_util=util, epoch_s=el, step_s=t_steps / max(n_steps, 1), **{f"ex_{n}": x for n, x in v.items()})
        order = None
        if not done:
            save_resume(ep + 1, 0, None)
    tmp = str(out) + ".tmp"
    torch.save({"kind": "moe_expert", "arch": model.arch, "nv": gl.nv, "n_other": a.n_other, "input": n_in, "rot": a.rot,
                "expert": k, "n_groups": n_groups, "groups": str(a.groups), "groups_json": ctx["groups_json"],
                "variant_ids": gl.variant_ids.tolist(), "brand_ids": gl.brand_ids.tolist(), "design_ids": gl.design_ids.tolist(),
                "state": model.state_dict(), "history": hist, "steps": step, "steps_total": total_full, "init": a.init,
                "teacher": a.teacher, "args": vars(a)}, tmp)
    os.replace(tmp, out)
    json.dump(hist, open(out.with_suffix(".history.json"), "w"), indent=1)
    if step >= total_full:
        resume.unlink(missing_ok=True)
        Path(str(resume) + ".bak").unlink(missing_ok=True)
    ss = [h["step_s"] for h in hist if h.get("steps")]
    log(f"expert {k}: saved {out} ({step}/{total_full} steps; "
        f"{1000 * float(np.mean(ss)) if ss else float('nan'):.0f} ms/step)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="data/moe/groups_N.json (ml/moe_partition.py)")
    ap.add_argument("--experts", nargs="+", default=["all"], help="expert indices, or all")
    ap.add_argument("--init", required=True, help="initial student: student / closed-loop checkpoint")
    ap.add_argument("--teacher", default="", help="DINOv2 teacher (or a stand-in student / closed-loop checkpoint)")
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--pack", nargs="*", default=[])
    ap.add_argument("--extra-views", nargs="*", default=[], help="rendered view sets (ml/cls_refs.py dirs)")
    ap.add_argument("--real", default="", help="real-ad crop export dir (train split trains, val split validates)")
    ap.add_argument("--val-views", default="", help="rendered view set for synthetic validation (e.g. a small cls_refs.py set)")
    ap.add_argument("--out-dir", required=True, help="writes expert_K.pt (+ .resume.pt while training) here")
    ap.add_argument("--n-other", type=int, default=N_OTHER_PROTO)
    ap.add_argument("--neg-frac", type=float, default=0.0,
                    help="share of each negative class (unknown, not branding, other group) drawn per epoch (0: 1 / N)")
    ap.add_argument("--neg-floor", type=int, default=2048, help="at least this many crops per negative class per epoch")
    ap.add_argument("--other-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--emb", type=float, default=4.0)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--store", type=int, default=80)
    ap.add_argument("--store-gpu-gb", type=float, default=0.0, help="cap of the GPU store, rest in pinned host memory (0: all GPU)")
    ap.add_argument("--sizes", default="48:0.5,32:0.1667,24:0.1667,16:0.1666")
    ap.add_argument("--seg-ambig", type=float, default=0.25)
    ap.add_argument("--seg-min-frac", type=float, default=0.1)
    ap.add_argument("--kd-seg-neg", type=float, default=0.0)
    ap.add_argument("--real-weight", type=float, default=3.0)
    ap.add_argument("--kd-real", type=float, default=1.0)
    ap.add_argument("--rot", default="deskew", choices=["none", "any", "deskew"])
    ap.add_argument("--teacher-view", default="same", choices=["upright", "same"])
    ap.add_argument("--aug-strong", action="store_true", help="cls_common.augment_strong (before --rot)")
    ap.add_argument("--ckpt-steps", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=0, help="per expert (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    labels = Labels(a.library, a.spend)
    n_groups, gob = load_groups(a.groups, labels)
    ks = list(range(n_groups)) if a.experts == ["all"] else [int(x) for x in a.experts]
    assert all(0 <= k < n_groups for k in ks), ks
    out_dir = Path(a.out_dir)
    todo = [k for k in ks if not (out_dir / f"expert_{k}.pt").exists() or (out_dir / f"expert_{k}.pt.resume.pt").exists()]
    log(f"{a.groups}: {n_groups} groups; experts {ks}, to train {todo}")
    if not todo:
        return
    crops_list, rows, val_sets = load_data(a, labels, dev)
    t0 = time.time()
    store = build_split_store(crops_list, a.store, dev, a.store_gpu_gb) if a.store_gpu_gb > 0 else build_store(crops_list, a.store, dev)
    del crops_list
    gc.collect()
    log(f"store built once for {len(todo)} experts: {store.numel() / 1e9:.2f} GB at {a.store} px ({time.time() - t0:.0f}s)")
    emit(store_builds=1, store_s=time.time() - t0)
    init, iinfo = load_classifier(a.init, torch.device("cpu"))
    assert iinfo["kind"] != "expert", "--init is a student, not an expert"
    log(f"experts initialised from {a.init} ({iinfo['kind']}, {iinfo['arch']}, rot {iinfo['rot']})")
    teacher, t_in = None, 0
    if a.kd > 0 or a.emb > 0:
        assert a.teacher, "--teacher required unless --kd 0 --emb 0"
        teacher, tinfo = load_classifier(a.teacher, dev)
        teacher = teacher.to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_in = tinfo["input"]
        log(f"teacher {a.teacher} ({tinfo['kind']}, {tinfo['arch']}, input {t_in}, rot {tinfo['rot']})")
    log(f"kd {a.kd} (T {a.T}) emb {a.emb}; rot {a.rot}, teacher view {a.teacher_view}, aug {'strong' if a.aug_strong else '128'}")
    ctx = {"dev": dev, "labels": labels, "n_groups": n_groups, "gob": gob, "rows": rows, "store": store, "val_sets": val_sets,
           "init": init, "teacher": teacher, "t_in": t_in, "n_in": iinfo["input"], "gpu": GpuUtil(),
           "groups_json": json.load(open(a.groups)),
           "sizes": [int(s.split(":")[0]) for s in a.sizes.split(",")],
           "probs": torch.tensor([float(s.split(":")[1]) for s in a.sizes.split(",")], device=dev)}
    for j, k in enumerate(todo):
        emit(experts_done=j, experts_total=len(todo))
        train_one(a, k, ctx)
        gc.collect()  # the expert's model, optimiser and per-row targets
        torch.cuda.empty_cache()
    emit(experts_done=len(todo), experts_total=len(todo))
    log("all experts done")


if __name__ == "__main__":
    main()
