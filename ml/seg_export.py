"""Exports a stage-1 segmenter checkpoint (ml/train_segmenter.py) for the Burn port. Writes into --out:

  segmenter.onnx          opset 17, BatchNorm folded. Input "input" float32 [1,3,H,W] (default
                          384x640): RGB planar, u8/255 - 0.5 of the frame area-downscaled to 640x360,
                          zero rows below. Output "prob" float32 [1,1,H,W] = sigmoid(logits).
                          Ops: Conv, Relu, Add, Resize (nearest), Sigmoid (checked against ALLOWED_OPS).
                          Router (checkpoint with "experts": N, ml/train_router.py; reports/moe_format.md):
                          "prob" float32 [1,N+1,H,W] = softmax over the channels, channel 0 = P(not
                          branding), 1 + k = P(expert k); Softmax instead of Sigmoid.
  segmenter.safetensors   folded fp32 weights (conv weight [cout,cin,k,k] + bias), PyTorch names.
  segmenter.json          architecture name, input geometry/normalisation, training metadata; a router adds
                          "outputs": {"channels": N + 1, "not_branding": 0, "experts": N} (absent = 1 channel).
  reference.json          every 97th output value of the hash input and of each reference frame
                          (sampled, for the Rust tests; frames named from their "data/" component).
  reference.safetensors   "input" float32 [K,3,H,W] and "prob" float32 [K,C,H,W] (fp32 CPU): input 0
                          is a hash pattern (value = ((i * 2654435761 mod 2^32) >> 13) & 255 over the
                          flat CHW index of a uint8 image, then /255 - 0.5), the rest real frames
                          from --ref-frames (PNG paths, area-downscaled like the GPU kernel does).

Usage: python seg_export.py --ckpt C.pt --out DIR [--ref-frames PNG ...]
       python seg_export.py --random ARCH --out DIR      (untrained weights, for speed checks)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from seg_model import Exported, Segmenter, fold_bn, load_segmenter, macs

ALLOWED_OPS = {"Conv", "Relu", "Add", "Resize", "Sigmoid", "Constant"}
ROUTER_OPS = ALLOWED_OPS - {"Sigmoid"} | {"Softmax"}
OPSET = 17
IN_W, IN_H, PAD_H = 640, 360, 384
REF_STRIDE = 97


def hash_input(c, h, w):
    i = np.arange(c * h * w, dtype=np.uint64)
    u8 = (((i * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(13) & np.uint64(255)).astype(np.float32)
    return (u8 / 255.0 - 0.5).reshape(1, c, h, w)


def frame_input(path):
    # float BOX per channel (mode "F"), like the GPU kernel: no u8 rounding of the downscale
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    small = np.stack([np.asarray(Image.fromarray(rgb[..., c], mode="F").resize((IN_W, IN_H), Image.BOX)) for c in range(3)]) / 255.0 - 0.5
    x = np.zeros((1, 3, PAD_H, IN_W), np.float32)
    x[0, :, :IN_H] = small
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--random")
    ap.add_argument("--experts", type=int, default=0, help="--random: a router with N experts; --ckpt: grow a 1-channel checkpoint (test exports)")
    ap.add_argument("--route-tap", type=int, default=0, help="with --experts on a 1-channel checkpoint: grow with this routing tap")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-frames", nargs="*", default=[])
    a = ap.parse_args()
    meta = {}
    if a.random:
        torch.manual_seed(0)
        model = Segmenter(a.random, a.experts)
        # non-trivial BN statistics so folding is exercised
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.data.uniform_(0.5, 1.5)
                m.bias.data.uniform_(-0.1, 0.1)
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        model = load_segmenter(ck, a.experts, a.route_tap)
        meta = {k: v for k, v in ck.items() if k not in ("model", "opt", "hist", "rng", "groups")}
    model.eval()
    folded = fold_bn(model).eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = Exported(folded).eval()

    x0 = torch.from_numpy(hash_input(3, PAD_H, IN_W))
    with torch.no_grad():
        ref_unfolded = Exported(model).eval()(x0)
        ref_folded = wrapper(x0)
    print(f"fold check: max |diff| {float((ref_unfolded - ref_folded).abs().max()):.2e}")

    onnx_path = out / "segmenter.onnx"
    torch.onnx.export(wrapper, x0, str(onnx_path), input_names=["input"], output_names=["prob"], opset_version=OPSET,
                      do_constant_folding=True, dynamo=False)
    import onnx

    g = onnx.load(str(onnx_path))
    ops = sorted({n.op_type for n in g.graph.node})
    bad = set(ops) - (ROUTER_OPS if model.experts else ALLOWED_OPS)
    if bad:
        raise SystemExit(f"ONNX graph uses ops outside ALLOWED_OPS: {bad}")
    print(f"onnx ops: {ops}, nodes {len(g.graph.node)}")

    save_file({k: v.contiguous() for k, v in folded.state_dict().items()}, str(out / "segmenter.safetensors"))
    inputs = [hash_input(3, PAD_H, IN_W)] + [frame_input(p) for p in a.ref_frames]
    x = torch.from_numpy(np.concatenate(inputs))
    with torch.no_grad():
        prob = torch.cat([wrapper(x[i : i + 1]) for i in range(len(x))])
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        o = np.concatenate([sess.run(None, {"input": x[i : i + 1].numpy()})[0] for i in range(len(x))])
        print(f"onnxruntime vs torch: max |diff| {np.abs(o - prob.numpy()).max():.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped the ONNX check")
    save_file({"input": x.contiguous(), "prob": prob.contiguous()}, str(out / "reference.safetensors"))
    # Small reference for the Rust tests (crates/segment/model/reference.json): every
    # REF_STRIDE-th output value of the hash input and of each reference frame (frame paths from
    # the "data/" component on, so tests find them in the repo).
    def rel(p):
        parts = Path(p).as_posix().split("/")
        return "/".join(parts[parts.index("data"):]) if "data" in parts else Path(p).as_posix()
    flat = prob.reshape(len(prob), -1).numpy()
    small = {"stride": REF_STRIDE, "w": IN_W, "h": PAD_H,
             "hash": flat[0, ::REF_STRIDE].round(6).tolist(),
             "frames": [{"path": rel(p), "prob": flat[1 + k, ::REF_STRIDE].round(6).tolist()} for k, p in enumerate(a.ref_frames)]}
    (out / "reference.json").write_text(json.dumps(small))
    doc = {
        "kind": "brandmask-segmenter", "version": 1, "arch": model.arch,
        "params": sum(p.numel() for p in folded.parameters()), "gmacs": macs(folded, PAD_H, IN_W) / 1e9,
        "input": {"w": IN_W, "h": PAD_H, "frame_w": IN_W, "frame_h": IN_H, "scale": 1 / 255.0, "shift": -0.5,
                  "layout": "NCHW RGB, area-downscaled frame (2560x1440 -> 640x360), rows >= frame_h zero"},
        "output": {"name": "prob", "w": IN_W, "h": PAD_H, "native_scale": 4},
        **({"outputs": {"channels": model.experts + 1, "not_branding": 0, "experts": model.experts,
                        **({"route_tap": model.route_tap} if model.route_tap else {})}} if model.experts else {}),
        "reference_inputs": ["hash"] + [Path(p).as_posix() for p in a.ref_frames],
        "train": meta,
    }
    (out / "segmenter.json").write_text(json.dumps(doc, indent=1, default=str))
    print(f"exported to {out}")


if __name__ == "__main__":
    main()
