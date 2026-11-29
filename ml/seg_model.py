"""Stage-1 segmenter: a small U-Net that marks "this is branding" pixels.

Input: the frame area-downscaled to 1/4 of 2560x1440 (640x360), RGB planar, value u8/255 - 0.5,
zero-padded at the bottom to a multiple of 32 rows (640x384), so every level halves exactly and
the decoder needs no crops. Output: branding probability per input pixel (sigmoid in the graph),
[N,1,H,W]; rows past the frame are ignored.

Router segmenter (experts=N > 0, reports/moe_format.md): the head has N + 1 channels and the graph ends in a
softmax over them: channel 0 = P(not branding), channel 1 + k = P(branding, expert group k). P(branding) =
1 - channel 0 replaces the sigmoid map. The branding logit 1 - P(nb) = sigmoid(z) has
z = logsumexp(l_1..l_N) - l_0 (branding_logit), so the 1-channel losses apply unchanged; grow_head makes a
router whose z equals a 1-channel model's logit exactly.

Ops: Conv (BatchNorm folded at export), Relu, Add, Resize (nearest x2), Sigmoid (router: Softmax). No concat:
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


TAPS = {16: 0, 8: 1, 4: 2, 2: 3}  # route_tap (downsampling factor) -> index of the decoder stage it reads


class Segmenter(nn.Module):
    def __init__(self, arch="s1", experts=0, route_tap=0):
        """route_tap (router only; 0 = off): a second 1x1 head on the decoder features at 1/route_tap resolution
        (wider than the 8 full-resolution channels the main head sees), nearest-upsampled and added to the head's
        N + 1 logits (Conv + Resize + Add: no new op types). Zero-initialised, so it leaves the model unchanged."""
        super().__init__()
        self.experts = experts
        self.route_tap = route_tap
        cfg = ARCHS[arch]
        w = cfg["widths"]
        deep = [d if isinstance(d, tuple) else (1,) * d for d in cfg["deep"]]
        self.arch = arch
        self.stem = ConvBN(3, w[0], 3)  # full res
        self.downs = nn.ModuleList(Down(w[i], w[i + 1], deep[i + 1]) for i in range(5))
        self.ups = nn.ModuleList(Up(w[i + 1], w[i]) for i in reversed(range(5)))
        self.head = nn.Conv2d(w[0], experts + 1 if experts else 1, 1)
        if route_tap:
            assert experts and route_tap in TAPS
            self.route = nn.Conv2d(w[4 - TAPS[route_tap]], experts + 1, 1)

    def logits(self, x):
        feats = [self.stem(x)]
        for d in self.downs:
            feats.append(d(feats[-1]))
        y = feats[-1]
        tap = None
        for i, (u, skip) in enumerate(zip(self.ups, reversed(feats[:-1]))):
            y = u(y, skip)
            if self.route_tap and i == TAPS[self.route_tap]:
                tap = y
        out = self.head(y)
        if tap is not None:
            out = out + F.interpolate(self.route(tap), scale_factor=float(self.route_tap), mode="nearest")
        return out

    def forward(self, x):
        return self.logits(x)


def fold_bn(model):
    """Copy of the model with every ConvBN's BatchNorm folded into its conv (eval semantics)."""
    import copy

    m = copy.deepcopy(model).eval()  # keeps .experts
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


def branding_logit(logits):
    """[B,C,H,W] head output -> [B,1,H,W] logit of P(branding): itself for 1 channel, else
    logsumexp(expert logits) - not-branding logit (sigmoid of it = 1 - softmax channel 0)."""
    if logits.shape[1] == 1:
        return logits
    return torch.logsumexp(logits[:, 1:], 1, keepdim=True) - logits[:, :1]


def branding_prob(logits):
    """[B,C,H,W] head output -> [B,1,H,W] P(branding)."""
    return torch.sigmoid(branding_logit(logits))


def grow_head(model, experts, route_tap=0):
    """A router copy (experts = N channels + not branding) of a 1-channel segmenter, exactly equivalent at
    init: not-branding row 0 (logit 0), every expert row = the old head, bias - log N. Then
    logsumexp_k(z - log N) - 0 = z: P(branding) = sigmoid(z) as before, and the experts start uniform (1/N).
    The identical expert rows separate through the routing loss (its gradient differs per channel)."""
    import math

    assert model.experts == 0 and experts >= 2
    m = Segmenter(model.arch, experts, route_tap)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("head.")}
    m.load_state_dict(sd, strict=False)
    with torch.no_grad():
        if route_tap:
            m.route.weight.zero_()
            m.route.bias.zero_()
        m.head.weight.zero_()
        m.head.bias.zero_()
        m.head.weight[1:] = model.head.weight[0]
        m.head.bias[1:] = model.head.bias[0] - math.log(experts)
    return m


def load_segmenter(ck, experts=0, route_tap=0):
    """Segmenter from a checkpoint dict ({arch, model, experts?, route_tap?} or a joint one with "seg");
    experts > 0 grows a 1-channel checkpoint into a router (grow_head, with route_tap) or checks a router's N."""
    sd = ck["seg"] if "seg" in ck else ck["model"]
    have = ck.get("experts") or (sd["head.weight"].shape[0] - 1 if sd["head.weight"].shape[0] > 1 else 0)
    m = Segmenter(ck.get("arch", "s1"), have, ck.get("route_tap", 0))
    m.load_state_dict(sd)
    if experts and not have:
        return grow_head(m, experts, route_tap)
    if experts and experts != have:
        raise SystemExit(f"checkpoint has {have} experts, asked for {experts}")
    return m


class Exported(nn.Module):
    """ONNX wrapper: folded net + sigmoid (1 channel) or softmax over the channels (router)."""

    def __init__(self, folded):
        super().__init__()
        self.net = folded
        self.router = folded.head.out_channels > 1  # fixed at construction: no shape test in the traced graph

    def forward(self, x):
        y = self.net.logits(x)
        return torch.softmax(y, 1) if self.router else torch.sigmoid(y)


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
