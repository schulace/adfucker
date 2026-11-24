"""Exports a stage-2 student checkpoint (ml/train_student.py, arch s_plain / s_ds) for the Burn port,
and optionally the DINO teacher's weights. Writes into --out DIR:

  student.onnx                 opset 17. Input "image" float32 [N,3,48,48]: RGB, planar NCHW, values
                               u8 / 255 (the 48 px crop: the 128 px crop area-downscaled, as in
                               evaluation). The graph does the ImageNet normalisation itself (Sub, Div),
                               then the CNN; output "embedding" float32 [N,128], L2-normalised
                               (e / sqrt(max(sum e^2, 1e-24))). Batch axis dynamic. BatchNorm is folded
                               into the convs by the exporter (eval mode). Ops are checked against
                               ALLOWED_OPS (all in burn-onnx's supported list).
  student.safetensors          raw fp32 weights of the embedding net (PyTorch names, BatchNorm unfolded:
                               weight / bias / running_mean / running_var), for a hand port.
  student_arch.json            architecture description referring to those tensor names (below).
  head.safetensors             "prototypes" float32 [P,128] unit rows (P = n_variants + n_unknown +
                               n_not_branding), "variant_design" / "variant_brand" int32 [n_variants].
  head.json                    head semantics, scale, label names, reject threshold (with --result).
  reference.safetensors        fixed test inputs and fp32 CPU outputs for verifying the port:
                               "input_u8" uint8 [K,3,48,48], "input" float32 [K,3,48,48] (= u8 / 255),
                               "embedding" [K,128], "proto_logits" [K,P] (= scale * cos),
                               "variant_logits" [K,n_variants+2], "brand_logits" [K,n_brands+2],
                               "brand_prob" [K,n_brands+2]. reference.json describes the inputs.
  teacher.safetensors + teacher.json   (with --teacher) DINO teacher weights, not to be ported.

student_arch.json: {"input": {...}, "normalize": {"mean", "std"}, "bn_eps", "layers": [...]}, layers
executed in order on named tensors ("x" = normalised input):
  {"op": "conv_bn", "in", "out", "conv": NAME.weight [cout, cin/groups, k, k] (no bias),
   "bn": NAME (NAME.weight / .bias / .running_mean / .running_var), "k", "stride", "pad", "groups",
   "relu"}   y = BN(conv(x)) with zero padding `pad`; then ReLU if "relu"
  {"op": "add", "a", "b", "out", "relu"}
  {"op": "global_avg_pool", "in", "out"}   [N,C,H,W] -> [N,C]
  {"op": "linear", "in", "out", "weight": "fc.weight" [128,C], "bias": "fc.bias"}
  {"op": "l2_normalize", "in", "out", "eps": 1e-12}   e / max(|e|, eps)

Usage: python cls_export_burn.py --ckpt S.pt --library L --spend TSV --cache C --out DIR
           [--result R.json] [--teacher T.pt] [--ref-set cls_test_fg] [--reject-threshold T --reject-note TEXT] [--not-branding-bias B]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from cls_common import (KIND_POS, MEAN, N_NB_PROTO, N_UNK_PROTO, STD, ConvBN, DSBlock, Hierarchy, Labels, PlainBlock,
                        load_checkpoint, log, resize_to, to_float)

ALLOWED_OPS = {"Conv", "BatchNormalization", "Relu", "Add", "Sub", "Div", "Mul", "GlobalAveragePool", "Flatten",
               "Gemm", "MatMul", "ReduceSum", "Sqrt", "Clip", "Max", "Constant", "Reshape"}
OPSET = 17


class OnnxEmbedding(nn.Module):
    """u8/255 RGB NCHW -> L2-normalised embedding, written with ONNX-friendly ops."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    def forward(self, image):
        x = (image - self.mean) / self.std
        n = self.net
        f = n.body(F.relu(n.stem(x)))
        f = torch.flatten(F.adaptive_avg_pool2d(f, 1), 1)
        e = n.fc(f)
        return e / torch.sqrt(torch.clamp((e * e).sum(dim=1, keepdim=True), min=1e-24))


def arch_layers(net):
    layers, k = [], [0]

    def name():
        k[0] += 1
        return f"t{k[0]}"

    def conv(prefix, cb: ConvBN, src, relu):
        c = cb[0]
        out = name()
        layers.append({"op": "conv_bn", "in": src, "out": out, "conv": f"{prefix}.0.weight", "bn": f"{prefix}.1",
                       "cin": c.in_channels, "cout": c.out_channels, "k": c.kernel_size[0], "stride": c.stride[0],
                       "pad": c.padding[0], "groups": c.groups, "relu": relu})
        return out

    x = conv("stem", net.stem, "x", True)
    for i, blk in enumerate(net.body):
        p = f"body.{i}"
        if isinstance(blk, PlainBlock):
            y = conv(f"{p}.a", blk.a, x, True)
            y = conv(f"{p}.b", blk.b, y, False)
        elif isinstance(blk, DSBlock):
            y = conv(f"{p}.a_dw", blk.a_dw, x, True)
            y = conv(f"{p}.a_pw", blk.a_pw, y, True)
            y = conv(f"{p}.b_dw", blk.b_dw, y, True)
            y = conv(f"{p}.b_pw", blk.b_pw, y, False)
        else:
            raise TypeError(type(blk))
        s = x if blk.short is None else conv(f"{p}.short", blk.short, x, False)
        out = name()
        layers.append({"op": "add", "a": y, "b": s, "out": out, "relu": True})
        x = out
    layers.append({"op": "global_avg_pool", "in": x, "out": "pooled"})
    layers.append({"op": "linear", "in": "pooled", "out": "raw", "weight": "fc.weight", "bias": "fc.bias",
                   "cin": net.fc.in_features, "cout": net.fc.out_features})
    layers.append({"op": "l2_normalize", "in": "raw", "out": "embedding", "eps": 1e-12})
    return layers


def run_arch(arch, sd, x01):
    """Reference interpreter of student_arch.json + student.safetensors (fp32 CPU)."""
    mean = torch.tensor(arch["normalize"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(arch["normalize"]["std"]).view(1, 3, 1, 1)
    t = {"x": (x01 - mean) / std}
    for L in arch["layers"]:
        if L["op"] == "conv_bn":
            y = F.conv2d(t[L["in"]], sd[L["conv"]], None, L["stride"], L["pad"], 1, L["groups"])
            b = L["bn"]
            y = F.batch_norm(y, sd[f"{b}.running_mean"], sd[f"{b}.running_var"], sd[f"{b}.weight"], sd[f"{b}.bias"],
                             False, 0.0, arch["bn_eps"])
            y = F.relu(y) if L["relu"] else y
        elif L["op"] == "add":
            y = t[L["a"]] + t[L["b"]]
            y = F.relu(y) if L["relu"] else y
        elif L["op"] == "global_avg_pool":
            y = t[L["in"]].mean(dim=(2, 3))
        elif L["op"] == "linear":
            y = t[L["in"]] @ sd[L["weight"]].T + sd[L["bias"]]
        elif L["op"] == "l2_normalize":
            y = F.normalize(t[L["in"]], dim=1, eps=L["eps"])
        else:
            raise ValueError(L["op"])
        t[L["out"]] = y
    return t["embedding"]


def selftest_input(c, h, w):
    i = np.arange(c * h * w, dtype=np.uint64)
    return (((i * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(13) & np.uint64(255)).astype(np.uint8).reshape(c, h, w)


def reference_inputs(cache, ref_set, labels, n_in, k_pos=12, k_neg=3):
    """K u8 [K,3,n,n]: the hash pattern, then k_pos brand crops of different brands and k_neg
    not-branding crops (footage / look-alike) from the first shards of ref_set, clean boxes, all
    area-downscaled from 128 px to n px exactly as in evaluation."""
    ims, desc = [selftest_input(3, n_in, n_in)], [{"what": "hash pattern u8[i] = ((i * 2654435761) mod 2^32) >> 13 & 255 over flat CHW"}]
    seen, neg = set(), 0
    for f in sorted((Path(cache) / ref_set).glob("clip_*.npz")):
        z = np.load(f)
        for i in range(len(z["kind"])):
            if z["jit"][i] != 0:
                continue
            kind, v = int(z["kind"][i]), int(z["variant"][i])
            if kind == KIND_POS and len(seen) < k_pos and labels.v2b[v] not in seen:
                seen.add(labels.v2b[v])
                d = {"what": "brand crop", "variant": labels.variants[v], "brand": labels.brands[labels.v2b[v]]}
            elif kind in (2, 3) and neg < k_neg:
                neg += 1
                d = {"what": "footage crop" if kind == 2 else "look-alike crop"}
            else:
                continue
            x = resize_to(to_float(torch.from_numpy(z["crops"][i:i + 1])), n_in, n_in)
            ims.append((x[0] * 255).round().clamp(0, 255).to(torch.uint8).numpy())
            desc.append({**d, "source": f"{ref_set}/{f.name}#{i}"})
        if len(seen) >= k_pos and neg >= k_neg:
            break
    return np.stack(ims), desc


def check_onnx(path, x, e_ref):
    import onnx
    import onnxruntime as ort
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    ops = sorted({n.op_type for n in m.graph.node})
    bad = [o for o in ops if o not in ALLOWED_OPS]
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    e = torch.from_numpy(sess.run(["embedding"], {"image": x.numpy()})[0])
    rel = ((e - e_ref).norm(dim=1) / e_ref.norm(dim=1)).max().item()
    return ops, bad, rel


def export_teacher(path, out):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.detach().float().contiguous().clone() for k, v in ck["state"].items() if v.dtype.is_floating_point}
    save_file(sd, str(out / "teacher.safetensors"), metadata={"arch": ck["arch"], "input": str(ck["input"])})
    doc = {"arch": ck["arch"], "input": ck["input"], "nv": ck["nv"],
           "description": "DINOv2 ViT-S/14 (torch.hub facebookresearch/dinov2 dinov2_vits14) under 'net.backbone.'; "
                          "embedding = net.fc(concat(x_norm_clstoken, mean(x_norm_patchtokens))) [128], L2-normalised; "
                          "'protos' = prototype rows (normalise before use), logits = 16 * cos. Input: RGB 112x112, "
                          "(u8/255 - ImageNet mean) / std. Not meant to be ported; for reference / re-distillation.",
           "normalize": {"mean": MEAN.view(-1).tolist(), "std": STD.view(-1).tolist()},
           "tensors": {k: list(v.shape) for k, v in sd.items()}}
    (out / "teacher.json").write_text(json.dumps(doc, indent=1))
    log(f"teacher: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.2f} M params")


# Crop deskew of students trained on deskewed views (cls_common.crop_skew; crates/classify crops.rs):
# grey crop side, Gaussian window sigma (fraction of the side), minimum histogram peak strength.
DESKEW = {"side": 64, "sigma": 0.35, "min_strength": 0.15}


def load_student(path):
    """A student checkpoint (train_student.py), or the classifier of a closed-loop / joint checkpoint
    (train_joint.py: 4 inputs, the 4th the segmenter probability; trained with --no-prob it is always 0, so
    dropping it is exact). -> (Classifier on the CPU, checkpoint dict with arch / nv / input / rot / args)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "cls" not in ck:
        return load_checkpoint(path, torch.device("cpu"))
    from cls_common import Classifier
    args = ck.get("args", {})
    assert not args.get("prob", True), "joint checkpoint trained with the probability channel: it uses the 4th input"
    sd = dict(ck["cls"])
    stem = "net.stem.0.weight"
    assert sd[stem].shape[1] == 4, sd[stem].shape
    sd[stem] = sd[stem][:, :3].contiguous()
    m = Classifier(ck["cls_arch"], ck["nv"])
    m.load_state_dict(sd)
    m.eval()
    return m, {"arch": ck["cls_arch"], "nv": ck["nv"], "input": 48, "args": args, "rot": "deskew" if args.get("deskew") else "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--result", default="", help="eval_classifier.py JSON of this checkpoint (metrics + threshold)")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--deskew", action="store_true",
                    help="the student expects deskewed crops (automatic for checkpoints trained with --rot deskew)")
    ap.add_argument("--ref-set", default="cls_test_fg")
    ap.add_argument("--reject-threshold", type=float, default=None,
                    help="reject threshold for head.json instead of the --result one (e.g. fit on segment crops)")
    ap.add_argument("--reject-note", default="", help="head.json reject_threshold_note for --reject-threshold")
    ap.add_argument("--not-branding-bias", type=float, default=None,
                    help="head.json not_branding_bias: the decision is the argmax of the brand logits with this subtracted "
                         "from the not-branding logit (train_joint.py --nb-bias); reject_threshold / branding_mass unused")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mkldnn.enabled = False  # plain fp32 CPU kernels for the reference outputs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, ck = load_student(a.ckpt)
    model = model.float().eval()
    deskew = a.deskew or ck.get("rot") == "deskew" or (ck.get("args") or {}).get("deskew", False) is True
    if deskew:
        log("student expects deskewed crops: student_arch.json input.deskew set")
    net = model.net
    n_in = ck["input"]
    labels = Labels(a.library, a.spend)

    # (b) raw weights + architecture
    sd = {k: v.detach().float().contiguous().clone() for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
    save_file(sd, str(out / "student.safetensors"), metadata={"arch": ck["arch"]})
    bn = next(m for m in net.modules() if isinstance(m, nn.BatchNorm2d))
    arch = {"kind": "brandmask-cls-student", "version": 2, "arch": ck["arch"], "net_cfg": net.cfg,
            "input": {"w": n_in, "h": n_in, "layout": "NCHW", "channels": "RGB", "scale": "u8 / 255",
                      **({"deskew": DESKEW} if deskew else {})},
            "normalize": {"mean": MEAN.view(-1).tolist(), "std": STD.view(-1).tolist()}, "bn_eps": bn.eps,
            "layers": arch_layers(net), "output": "embedding",
            "n_params": int(sum(v.numel() for k, v in sd.items() if "running" not in k))}
    (out / "student_arch.json").write_text(json.dumps(arch, indent=1))

    # head
    P = F.normalize(model.protos.detach().float(), dim=1).contiguous()
    save_file({"prototypes": P, "variant_design": torch.from_numpy(labels.v2d.astype(np.int32)),
               "variant_brand": torch.from_numpy(labels.v2b.astype(np.int32))}, str(out / "head.safetensors"))
    head = {"scale": model.s, "n_variants": labels.nv, "n_unknown": N_UNK_PROTO, "n_not_branding": N_NB_PROTO,
            "semantics": "proto_logits = scale * embedding @ prototypes^T (rows: variants, then n_unknown unknown-branding, "
                         "then n_not_branding not-branding prototypes). variant_logits = [variant columns, LSE(unknown "
                         "columns), LSE(not-branding columns)]; design / brand logits = LSE of variant_logits over the "
                         "variants of each design / brand (variant_design / variant_brand), reject columns appended "
                         "unchanged (index n = unknown branding, n + 1 = not branding). brand_prob = softmax(brand_logits); "
                         "a crop is a brand if argmax < n_brands and its probability >= reject_threshold.",
            "variants": labels.variants, "designs": labels.designs, "brands": labels.brands}
    if a.result:
        r = json.load(open(a.result))
        g = r["groups"]["new"]["modes"]["proto"]["tau0"][str(n_in)]
        head["reject_threshold"] = g["reject"]["all"]["keep97"]["thr"]
        head["reject_threshold_note"] = "max brand probability keeping 97% of true brand crops (cls_test_fg, all sizes)"
        head["metrics"] = {"test_set": f"cls_test_fg, clean boxes, {n_in} px, learned prototypes",
                           "brand_top1": g["all/clean"]["brand1"], "brand_top1_ge80": g["all/clean"]["brand1_ge80"],
                           "reject_keep97_all": g["reject"]["all"]["keep97"]}
    if a.reject_threshold is not None:
        if "reject_threshold" in head:
            head["reject_threshold_gt_crops"] = head["reject_threshold"]
        head["reject_threshold"] = a.reject_threshold
        head["reject_threshold_note"] = a.reject_note or "set with --reject-threshold"
    if a.not_branding_bias is not None:
        head["not_branding_bias"] = a.not_branding_bias
        head["not_branding_bias_note"] = ("decision = argmax of the brand logits after subtracting not_branding_bias from the "
                                          "not-branding logit (train_joint.py evaluate --nb-bias); masked if a brand or unknown "
                                          "branding wins. reject_threshold and branding_mass are not used.")
        if "reject_threshold" not in head:
            head["reject_threshold"] = 0.0  # required by older readers; 0: a brand argmax is accepted
            head["reject_threshold_note"] = "unused with not_branding_bias (0: older readers accept a brand argmax)"
    (out / "head.json").write_text(json.dumps(head, indent=1))

    # (c) reference inputs / outputs
    u8, desc = reference_inputs(a.cache, a.ref_set, labels, n_in)
    x = torch.from_numpy(u8).float() / 255.0
    wrap = OnnxEmbedding(net).eval()
    with torch.no_grad():
        e = wrap(x)
        e_net = model.embed((x - MEAN) / STD)
        e_arch = run_arch(arch, sd, x)
        pl = model.s * e @ P.T
        lv = model.proto_logits(e, None)
        _, _, lb = Hierarchy(labels, torch.device("cpu")).levels(lv)
    err_net = (e - e_net).abs().max().item()
    err_arch = (e - e_arch).abs().max().item()
    log(f"embedding: ONNX wrapper vs model {err_net:.2e}, arch interpreter vs model {err_arch:.2e} (max abs)")
    assert err_net < 1e-5 and err_arch < 1e-4, (err_net, err_arch)
    save_file({"input_u8": torch.from_numpy(u8).contiguous(), "input": x.contiguous(), "embedding": e.contiguous(),
               "proto_logits": pl.contiguous(), "variant_logits": lv.contiguous(), "brand_logits": lb.contiguous(),
               "brand_prob": lb.softmax(1).contiguous()}, str(out / "reference.safetensors"))
    pred = lb.argmax(1).tolist()
    for d, p, pr in zip(desc, pred, lb.softmax(1).max(1).values.tolist()):
        d["predicted"] = labels.brands[p] if p < labels.nb else ("unknown branding" if p == labels.nb else "not branding")
        d["prob"] = round(pr, 4)
    (out / "reference.json").write_text(json.dumps({"inputs": desc, "outputs": "fp32 PyTorch CPU (mkldnn off)",
                                                    "tolerance": "relative L2 error of the embedding < 1e-4 expected"}, indent=1))

    # (a) ONNX
    path = out / "student.onnx"
    torch.onnx.export(wrap, (x[:1],), str(path), input_names=["image"], output_names=["embedding"], opset_version=OPSET,
                      dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}}, do_constant_folding=True,
                      training=torch.onnx.TrainingMode.EVAL, dynamo=False)
    ops, bad, rel = check_onnx(path, x, e)
    log(f"ONNX opset {OPSET}: ops {ops}; onnxruntime vs PyTorch: max relative embedding error {rel:.2e}")
    assert not bad, f"ops outside the allowed list: {bad}"
    assert rel < 1e-4, rel
    if a.teacher:
        export_teacher(a.teacher, out)
    for f in sorted(out.iterdir()):
        log(f"  {f.name}: {f.stat().st_size / 1e6:.2f} MB")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
