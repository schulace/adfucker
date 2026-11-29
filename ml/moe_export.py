"""Exports mixture-of-experts classifier experts (ml/train_expert.py) in the classifier/ layout of
reports/moe_format.md:

  OUT/experts.json        {"n": N, "tau": 0.6, "groups": "groups.json"}
  OUT/groups.json         the partition (data/moe/groups_N.json) the experts were trained on
  OUT/expert_<k>/         today's classifier layout (ml/cls_export_burn.py):
      student_arch.json + student.safetensors   embedding net (same op list and tensor names as today)
      head.safetensors    "prototypes" [nvg + n_unknown + n_not_branding + n_other_group, 128] unit rows,
                          "variant_design" / "variant_brand" int32 [nvg]: indices into this head's designs / brands
      head.json           as today, plus n_other_group; variants / designs / brands = the group's, in global slugs
      reference.safetensors + reference.json   fixed inputs (hash pattern, held-out real crops) and fp32 CPU
                          outputs for the port's parity test: embedding, proto_logits, variant_logits [K, nvg + 3],
                          brand_logits [K, nbg + 3], brand_prob
      student.onnx        only with --onnx

Usage: python ml/moe_export.py --groups data/moe/groups_N.json --experts E0.pt ... --library L --spend TSV
           --out data/models/moe_N/classifier [--real DIR] [--not-branding-bias 2] [--tau 0.6] [--onnx]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from cls_common import MEAN, N_NB_PROTO, N_UNK_PROTO, STD, Hierarchy, KIND_POS, Labels, crop_skew, log, resize_to, rotate_crops, to_float
from cls_export_burn import DESKEW, OnnxEmbedding, arch_layers, check_onnx, run_arch, selftest_input
from moe_common import GroupLabels, load_classifier, load_groups
from train_student import load_real

SEMANTICS = ("proto_logits = scale * embedding @ prototypes^T (rows: the group's variants, then n_unknown unknown-branding, "
             "then n_not_branding not-branding, then n_other_group other-group prototypes). variant_logits = [variant columns, "
             "LSE(unknown), LSE(not branding), LSE(other group)]; design / brand logits = LSE of variant_logits over the "
             "variants of each design / brand (variant_design / variant_brand index this head's designs / brands), the three "
             "reject columns appended unchanged (index n = unknown branding, n + 1 = not branding, n + 2 = other group). "
             "Decision: subtract not_branding_bias from the not-branding logit, argmax; other group -> run the second expert "
             "(reports/moe_format.md). brands are global slugs: map back to the global brand list.")


def reference_inputs(gl, labels, real, n_in, deskew, k_pos=8, k_other=3, k_neg=3):
    """u8 [K,3,n,n] network inputs (after deskew when the expert expects it): the hash pattern, then held-out
    real crops: group brand positives (distinct brands), other groups' positives, background."""
    ims = [selftest_input(3, n_in, n_in)]
    desc = [{"what": "hash pattern u8[i] = ((i * 2654435761) mod 2^32) >> 13 & 255 over flat CHW"}]
    if real:
        rc, rm = load_real(real, labels)
        held = np.isin(rm["split"], [1, 2]) & (rm.get("offset", np.zeros(len(rm["kind"]))) == 0)
        seen, n_o, n_n = set(), 0, 0
        for i in np.nonzero(held)[0]:
            kd, b = int(rm["kind"][i]), int(rm["brand"][i])
            if kd == KIND_POS and b >= 0 and gl.b_local[b] >= 0 and b not in seen and len(seen) < k_pos:
                seen.add(b)
                d = {"what": "group brand crop", "brand": labels.brands[b]}
            elif kd == KIND_POS and b >= 0 and gl.b_local[b] < 0 and n_o < k_other:
                n_o += 1
                d = {"what": "other-group brand crop", "brand": labels.brands[b]}
            elif kd == 2 and n_n < k_neg:
                n_n += 1
                d = {"what": "background crop"}
            else:
                continue
            x = to_float(torch.from_numpy(np.ascontiguousarray(rc[i:i + 1])))
            if deskew:
                x = rotate_crops(x, crop_skew(x))
            x = resize_to(x, n_in, n_in)
            ims.append((x[0] * 255).round().clamp(0, 255).to(torch.uint8).numpy())
            desc.append({**d, "source": f"{real}#{int(i)}", "deskewed": deskew})
            if len(seen) >= k_pos and n_o >= k_other and n_n >= k_neg:
                break
    return np.stack(ims), desc


def export_expert(path, gl, labels, out, a):
    model, info = load_classifier(path, torch.device("cpu"))
    model = model.float().eval()
    ck = info["ck"]
    net = model.net
    n_in = info["input"]
    deskew = info["rot"] == "deskew"
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().float().contiguous().clone() for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
    save_file(sd, str(out / "student.safetensors"), metadata={"arch": info["arch"]})
    bn = next(m for m in net.modules() if isinstance(m, nn.BatchNorm2d))
    arch = {"kind": "brandmask-cls-student", "version": 2, "arch": info["arch"], "net_cfg": net.cfg,
            "input": {"w": n_in, "h": n_in, "layout": "NCHW", "channels": "RGB", "scale": "u8 / 255",
                      **({"deskew": DESKEW} if deskew else {})},
            "normalize": {"mean": MEAN.view(-1).tolist(), "std": STD.view(-1).tolist()}, "bn_eps": bn.eps,
            "layers": arch_layers(net), "output": "embedding",
            "n_params": int(sum(v.numel() for k, v in sd.items() if "running" not in k))}
    (out / "student_arch.json").write_text(json.dumps(arch, indent=1))
    P = F.normalize(model.protos.detach().float(), dim=1).contiguous()
    assert len(P) == gl.nv + N_UNK_PROTO + N_NB_PROTO + model.n_other
    save_file({"prototypes": P, "variant_design": torch.from_numpy(gl.v2d.astype(np.int32)),
               "variant_brand": torch.from_numpy(gl.v2b.astype(np.int32))}, str(out / "head.safetensors"))
    head = {"scale": model.s, "n_variants": gl.nv, "n_unknown": N_UNK_PROTO, "n_not_branding": N_NB_PROTO,
            "n_other_group": model.n_other, "semantics": SEMANTICS, "expert": gl.k,
            "variants": gl.variants, "designs": gl.designs, "brands": gl.brands,
            "not_branding_bias": a.not_branding_bias, "reject_threshold": 0.0,
            "reject_threshold_note": "unused with not_branding_bias",
            "trained": {"checkpoint": str(path), "steps": ck.get("steps"), "init": ck.get("init"), "teacher": ck.get("teacher")}}
    (out / "head.json").write_text(json.dumps(head, indent=1))

    u8, desc = reference_inputs(gl, labels, a.real, n_in, deskew)
    x = torch.from_numpy(u8).float() / 255.0
    wrap = OnnxEmbedding(net).eval()
    with torch.no_grad():
        e = wrap(x)
        e_net = model.embed((x - MEAN) / STD)
        e_arch = run_arch(arch, sd, x)
        pl = model.s * e @ P.T
        lv = model.proto_logits(e)
        _, _, lb = Hierarchy(gl, torch.device("cpu")).levels(lv)
    err_net, err_arch = (e - e_net).abs().max().item(), (e - e_arch).abs().max().item()
    assert err_net < 1e-5 and err_arch < 1e-4, (err_net, err_arch)
    save_file({"input_u8": torch.from_numpy(u8).contiguous(), "input": x.contiguous(), "embedding": e.contiguous(),
               "proto_logits": pl.contiguous(), "variant_logits": lv.contiguous(), "brand_logits": lb.contiguous(),
               "brand_prob": lb.softmax(1).contiguous()}, str(out / "reference.safetensors"))
    names = gl.brands + ["unknown branding", "not branding", "other group"]
    for d, p, pr in zip(desc, lb.argmax(1).tolist(), lb.softmax(1).max(1).values.tolist()):
        d["predicted"], d["prob"] = names[p], round(pr, 4)
    (out / "reference.json").write_text(json.dumps({"inputs": desc, "outputs": "fp32 PyTorch CPU (mkldnn off)",
                                                    "tolerance": "relative L2 error of the embedding < 1e-4 expected"}, indent=1))
    if a.onnx:
        p = out / "student.onnx"
        torch.onnx.export(wrap, (x[:1],), str(p), input_names=["image"], output_names=["embedding"], opset_version=17,
                          dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}}, do_constant_folding=True,
                          training=torch.onnx.TrainingMode.EVAL, dynamo=False)
        ops, bad, rel = check_onnx(p, x, e)
        assert not bad and rel < 1e-4, (bad, rel)
    log(f"expert {gl.k}: {gl.nb} brands, {gl.nv} variants, {len(P)} prototypes; arch interpreter error {err_arch:.1e}; "
        f"{len(u8)} reference inputs -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--experts", nargs="+", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--spend", required=True)
    ap.add_argument("--out", required=True, help="the model's classifier/ directory")
    ap.add_argument("--real", default="", help="real-ad export for reference inputs (held-out crops)")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--not-branding-bias", type=float, default=2.0)
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="export even if some groups have no expert (smoke tests)")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mkldnn.enabled = False
    labels = Labels(a.library, a.spend)
    n_groups, gob = load_groups(a.groups, labels)
    gdoc = json.load(open(a.groups))
    by_k = {}
    for p in a.experts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert ck.get("kind") == "moe_expert", p
        assert ck["groups_json"]["group_of_brand"] == gdoc["group_of_brand"], f"{p}: trained on a different partition"
        assert ck["expert"] not in by_k, f"two experts for group {ck['expert']}"
        by_k[ck["expert"]] = p
    missing = [k for k in range(n_groups) if k not in by_k]
    assert not missing or a.allow_missing, f"no expert for groups {missing}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.groups, out / "groups.json")
    (out / "experts.json").write_text(json.dumps({"n": n_groups, "tau": a.tau, "groups": "groups.json",
                                                  **({"missing_experts": missing} if missing else {})}, indent=1))
    for k in sorted(by_k):
        export_expert(by_k[k], GroupLabels(labels, gob, k), labels, out / f"expert_{k}", a)
    log(f"wrote {out} ({len(by_k)}/{n_groups} experts)")


if __name__ == "__main__":
    main()
