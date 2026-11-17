"""Exports a stage-2 student checkpoint (ml/train_student.py, arch s_plain / s_ds) to a JSON weight
file for a later WGSL port. BatchNorm is folded into the convolutions. The format extends the
layer list of data/models/proposal_f8.json (ml/train_proposal.py) with named tensors and the extra
op types a residual CNN needs.

Format (kind "brandmask-cls-student", version 1):
  input_w, input_h      48, 48; RGB, planar CHW, one crop
  input_scale           1/255: x = u8 * input_scale, then x = (x - input_mean[c]) / input_std[c]
  input_mean, input_std per channel (ImageNet statistics)
  layers                executed in order; each reads named tensors and writes one ("input" is the
                        normalised image; every name is written once):
    {"op": "conv", "in", "out", "cin", "cout", "k", "stride", "dilation", "pad", "groups", "relu",
     "weight": [cout][cin/groups][k][k] flattened, "bias": [cout]}
        zero padding of `pad` px on every side; out size = floor((H + 2 pad - k) / stride) + 1;
        groups = cin = cout is a depthwise conv; relu applies max(0, .) after the bias
    {"op": "add", "a", "b", "out", "relu"}      elementwise a + b (same shape), then optional ReLU
    {"op": "gap", "in", "out"}                   mean over H x W -> vector [C]
    {"op": "linear", "in", "out", "cin", "cout", "relu", "weight": [cout][cin] flattened, "bias": [cout]}
  output                name of the embedding tensor (128 floats, NOT normalised)
  head                  classification on the embedding e:
                          e = e / |e|; logits_j = scale * dot(e, prototypes[j]) (prototypes are unit
                          vectors): j < n_variants are the library variants (order of `variants`),
                          then n_unknown "unknown branding" and n_not_branding "not branding" ones.
                          Group logits (design / brand / reject) are logsumexp over member columns:
                          brand b = LSE over variants with variant_brand == b; unknown = LSE over the
                          n_unknown columns; not branding = LSE over the last n_not_branding columns.
                          Brand probability = softmax over [brands..., unknown, not branding];
                          reject_threshold = max brand probability below which a crop is rejected
                          (keep-97% threshold of the evaluation, see metrics).
  selftest              input: u8 value of flat CHW index i = (i * 2654435761 mod 2^32) >> 13 & 255
                        (as data/models/proposal_f8.json); embedding / logits computed on the CPU in
                        fp32 from this file's own weights (reference interpreter below).
Usage: python cls_export_student.py --ckpt C.pt --library L --spend TSV --out F.json [--result R.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cls_common import MEAN, N_NB_PROTO, N_UNK_PROTO, STD, ConvBN, DSBlock, Labels, PlainBlock, load_checkpoint, log


def fold(cb: ConvBN):
    conv, bn = cb[0], cb[1]
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s.view(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * s
    return w.detach().double(), b.detach().double()


class Builder:
    def __init__(self):
        self.layers, self.n = [], 0

    def name(self):
        self.n += 1
        return f"t{self.n}"

    def conv(self, cb, src, relu):
        w, b = fold(cb)
        c = cb[0]
        out = self.name()
        self.layers.append({"op": "conv", "in": src, "out": out, "cin": c.in_channels, "cout": c.out_channels,
                            "k": c.kernel_size[0], "stride": c.stride[0], "dilation": c.dilation[0], "pad": c.padding[0],
                            "groups": c.groups, "relu": relu, "weight": w.reshape(-1).tolist(), "bias": b.tolist()})
        return out

    def add(self, a, b, relu):
        out = self.name()
        self.layers.append({"op": "add", "a": a, "b": b, "out": out, "relu": relu})
        return out


def build_layers(net):
    B = Builder()
    x = B.conv(net.stem, "input", True)
    for blk in net.body:
        if isinstance(blk, PlainBlock):
            y = B.conv(blk.a, x, True)
            y = B.conv(blk.b, y, False)
        elif isinstance(blk, DSBlock):
            y = B.conv(blk.a_dw, x, True)
            y = B.conv(blk.a_pw, y, True)
            y = B.conv(blk.b_dw, y, True)
            y = B.conv(blk.b_pw, y, False)
        else:
            raise TypeError(type(blk))
        s = x if blk.short is None else B.conv(blk.short, x, False)
        x = B.add(y, s, True)
    B.layers.append({"op": "gap", "in": x, "out": "pooled"})
    B.layers.append({"op": "linear", "in": "pooled", "out": "embedding", "cin": net.fc.in_features,
                     "cout": net.fc.out_features, "relu": False,
                     "weight": net.fc.weight.detach().double().reshape(-1).tolist(),
                     "bias": net.fc.bias.detach().double().tolist()})
    return B.layers


def selftest_input(c, h, w):
    i = np.arange(c * h * w, dtype=np.uint64)
    return (((i * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(13) & np.uint64(255)).astype(np.float32).reshape(c, h, w)


def run_json(doc, u8_chw):
    """Reference interpreter of the exported format (CPU, fp32)."""
    mean = torch.tensor(doc["input_mean"]).view(3, 1, 1)
    std = torch.tensor(doc["input_std"]).view(3, 1, 1)
    t = {"input": ((torch.from_numpy(u8_chw) * doc["input_scale"] - mean) / std)[None].float()}
    for L in doc["layers"]:
        if L["op"] == "conv":
            w = torch.tensor(L["weight"], dtype=torch.float32).view(L["cout"], L["cin"] // L["groups"], L["k"], L["k"])
            y = F.conv2d(t[L["in"]], w, torch.tensor(L["bias"], dtype=torch.float32), L["stride"], L["pad"],
                         L["dilation"], L["groups"])
        elif L["op"] == "add":
            y = t[L["a"]] + t[L["b"]]
        elif L["op"] == "gap":
            y = t[L["in"]].mean(dim=(2, 3))
        elif L["op"] == "linear":
            w = torch.tensor(L["weight"], dtype=torch.float32).view(L["cout"], L["cin"])
            y = t[L["in"]] @ w.T + torch.tensor(L["bias"], dtype=torch.float32)
        else:
            raise ValueError(L["op"])
        if L.get("relu"):
            y = F.relu(y)
        t[L["out"]] = y
    e = t[doc["output"]][0]
    h = doc["head"]
    P = torch.tensor(h["prototypes"], dtype=torch.float32)
    logits = h["scale"] * (F.normalize(e, dim=0) @ P.T)
    return e, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--result", default="", help="eval_classifier.py JSON of this checkpoint (metrics + threshold)")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    model, ck = load_checkpoint(a.ckpt, torch.device("cpu"))
    model = model.float().eval()
    labels = Labels(a.library, a.spend)
    net = model.net
    doc = {"kind": "brandmask-cls-student", "version": 1, "arch": ck["arch"], "net_cfg": ck.get("net_cfg"),
           "input_w": ck["input"], "input_h": ck["input"], "input_scale": 1 / 255.0,
           "input_mean": MEAN.view(-1).tolist(), "input_std": STD.view(-1).tolist(),
           "layers": build_layers(net), "output": "embedding"}
    protos = F.normalize(model.protos.detach().double(), dim=1)
    doc["head"] = {"normalize": "l2", "scale": model.s, "n_variants": labels.nv, "n_unknown": N_UNK_PROTO,
                   "n_not_branding": N_NB_PROTO, "prototypes": protos.tolist(), "variants": labels.variants,
                   "designs": labels.designs, "brands": labels.brands, "variant_design": labels.v2d.tolist(),
                   "variant_brand": labels.v2b.tolist()}
    if a.result:
        r = json.load(open(a.result))
        g = r["groups"]["new"]["modes"]["proto"]["tau0"]["48"]
        doc["head"]["reject_threshold"] = g["reject"]["all"]["keep97"]["thr"]
        doc["metrics"] = {"test_set": "cls_test_fg (clean boxes, 48 px, learned prototypes)",
                          "brand_top1": g["all/clean"]["brand1"], "brand_top1_ge80": g["all/clean"]["brand1_ge80"],
                          "reject_keep97_all": g["reject"]["all"]["keep97"]}
    # Check the folded graph against the PyTorch model, then record the selftest.
    u8 = selftest_input(3, ck["input"], ck["input"])
    e_json, l_json = run_json(doc, u8)
    with torch.no_grad():
        x = ((torch.from_numpy(u8) / 255.0 - MEAN.view(3, 1, 1)) / STD.view(3, 1, 1))[None]
        e_ref = net(x)[0]
        l_ref = model.proto_logits(F.normalize(e_ref, dim=0)[None], None)[0]
    err_e = (e_json - e_ref).abs().max().item()
    err_l = (l_json[:labels.nv] - l_ref[:labels.nv]).abs().max().item()
    log(f"folded graph vs PyTorch: max |d embedding| {err_e:.2e}, max |d variant logit| {err_l:.2e}")
    assert err_e < 1e-3 * max(1.0, e_ref.abs().max().item()), err_e
    doc["selftest"] = {"input": "u8[i] = ((i * 2654435761) mod 2^32) >> 13 & 255 over the flat CHW index",
                       "embedding": e_json.tolist(), "logits": l_json.tolist(),
                       "brand": labels.brands[int(labels.v2b[int(l_json[:labels.nv].argmax())])]}
    n_conv = sum(1 for L in doc["layers"] if L["op"] == "conv")
    n_w = sum(len(L.get("weight", [])) + len(L.get("bias", [])) for L in doc["layers"])
    doc["n_params"] = n_w
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc))
    log(f"wrote {a.out}: {len(doc['layers'])} layers ({n_conv} conv), {n_w} weights after BN folding, "
        f"{protos.shape[0]} prototypes; {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
