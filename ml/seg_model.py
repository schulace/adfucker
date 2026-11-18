"""Stage-1 segmenter: a small U-Net that marks "this is branding" pixels.

Input: the frame area-downscaled to 1/4 of 2560x1440 (640x360), RGB planar, value u8/255 - 0.5,
zero-padded at the bottom to a multiple of 32 rows (640x384), so every level halves exactly and
the decoder needs no crops. Output: branding probability per input pixel (sigmoid in the graph),
[N,1,H,W]; rows past the frame are ignored.

Ops: Conv (BatchNorm folded at export), Relu, Add, Resize (nearest x2), Sigmoid. No concat:
skips are added after a 1x1 projection, which keeps every op on burn-onnx's supported list
and the kernel count low.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 32  # input sides must be multiples of this


class ConvBN(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, dilation=1, groups=1, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, padding=dilation * (k // 2), dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = relu

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x) if self.relu else x


class Down(nn.Module):
    """Stride-2 conv then n 3x3 convs (with dilations), residual over the 3x3s."""

    def __init__(self, cin, cout, dilations=(1,)):
        super().__init__()
        self.down = ConvBN(cin, cout, 3, 2)
        self.body = nn.ModuleList(ConvBN(cout, cout, 3, 1, d, relu=(i + 1 < len(dilations))) for i, d in enumerate(dilations))

    def forward(self, x):
        x = self.down(x)
        y = x
        for b in self.body:
            y = b(y)
        return F.relu(x + y)


class Up(nn.Module):
    """Nearest x2 of the coarse path, projected to the skip's width and added, then a 3x3."""

    def __init__(self, cin, cskip):
        super().__init__()
        self.proj = ConvBN(cin, cskip, 1, relu=False)
        self.fuse = ConvBN(cskip, cskip, 3)

    def forward(self, x, skip):
        x = F.interpolate(self.proj(x), scale_factor=2.0, mode="nearest")
        return self.fuse(F.relu(x + skip))


ARCHS = {
    # widths per level: /1 (full input res), /2, /4, /8, /16, /32
    "s1": dict(widths=(8, 16, 32, 48, 64, 96), deep=(1, 1, 1, 1, (1, 2, 4), (1, 2))),
    "s1w": dict(widths=(12, 24, 48, 64, 96, 128), deep=(1, 1, 1, 1, (1, 2, 4), (1, 2))),
    "s1n": dict(widths=(8, 12, 24, 32, 48, 64), deep=(1, 1, 1, 1, (1, 2, 4), (1, 2))),
}


class Segmenter(nn.Module):
    def __init__(self, arch="s1"):
        super().__init__()
        cfg = ARCHS[arch]
        w = cfg["widths"]
        deep = [d if isinstance(d, tuple) else (1,) * d for d in cfg["deep"]]
        self.arch = arch
        self.stem = ConvBN(3, w[0], 3)  # full res
        self.downs = nn.ModuleList(Down(w[i], w[i + 1], deep[i + 1]) for i in range(5))
        self.ups = nn.ModuleList(Up(w[i + 1], w[i]) for i in reversed(range(5)))
        self.head = nn.Conv2d(w[0], 1, 1)

    def logits(self, x):
        feats = [self.stem(x)]
        for d in self.downs:
            feats.append(d(feats[-1]))
        y = feats[-1]
        for u, skip in zip(self.ups, reversed(feats[:-1])):
            y = u(y, skip)
        return self.head(y)

    def forward(self, x):
        return self.logits(x)


def fold_bn(model):
    """Copy of the model with every ConvBN's BatchNorm folded into its conv (eval semantics)."""
    import copy

    m = copy.deepcopy(model).eval()
    for mod in m.modules():
        if isinstance(mod, ConvBN):
            c, bn = mod.conv, mod.bn
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, c.dilation, c.groups, bias=True)
            with torch.no_grad():
                conv.weight.copy_(c.weight * scale[:, None, None, None])
                conv.bias.copy_(bn.bias - bn.running_mean * scale)
            mod.conv = conv
            mod.bn = nn.Identity()
    return m


class Exported(nn.Module):
    """ONNX wrapper: folded net + sigmoid."""

    def __init__(self, folded):
        super().__init__()
        self.net = folded

    def forward(self, x):
        return torch.sigmoid(self.net.logits(x))


def macs(model, h=384, w=640):
    """Multiply-accumulates of one forward pass at h x w (convs only)."""
    total = 0
    hooks = []

    def hook(mod, inp, out):
        nonlocal total
        k = mod.kernel_size[0] * mod.kernel_size[1] * mod.in_channels // mod.groups
        total += out.numel() // out.shape[0] * k

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, h, w))
    for hk in hooks:
        hk.remove()
    return total
