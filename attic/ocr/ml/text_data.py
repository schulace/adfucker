"""Synthetic training data for the text branch (ml/train_text.py): numpy + PIL only, so
the data-generating worker processes stay small (no torch / CUDA in them).

See ml/train_text.py for what the nets learn; the crop recipe here (crop_quad, crop_width,
sample_crop) is mirrored by crates/detect/src/text.rs + crates/gpu/src/shaders/text_crop.wgsl.
"""

import io
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_lexicon import IGNORE, lexicon, logo_lines  # noqa: E402,F401

CHARSET = "abcdefghijklmnopqrstuvwxyz0123456789&"
NATIVE_W, NATIVE_H = 2560, 1440
DET_FACTOR = 2  # det input = native / 2
DET_STRIDE = 4  # det cell = 4 input px
CELL_NATIVE = DET_FACTOR * DET_STRIDE
REC_H = 32
REC_STRIDE = 4
REC_MAX_W = 384
SHRINK = 0.3  # positive band = centre +- SHRINK * line height
BAD_FONTS = ("marlett", "symbol", "webdings", "wingding", "segmdl2", "holomdl2", "segoeicons", "mtextra", "bssym", "refspcl", "outlook", "sansserifcollection", "segoeuiemoji", "seguiemj", "seguisym", "javatext")

WORDS = """the and for you sale open news live sport city park hotel coffee shop store market street
road bank cafe bar pizza burger music radio club world team cup final match goal win home away
best new old big top one two free fresh food drink water fire police taxi bus stop exit enter
push pull north south east west center service rental parking airport station gate ticket
office studio media group global energy power motor auto car tire oil gas fuel garden house
travel tour star king queen royal grand plaza tower square bridge river lake beach island
mountain valley forest field farm wine beer tea juice milk bread cake ice cream chicken beef
fish rice noodle grill kitchen steak taco deli bakery pharmacy clinic health fitness gym
yoga dance art gallery museum theater cinema film video game play fun kids baby pet dog cat
mobile phone net web online digital tech data cloud smart green blue red black white gold
silver express direct first plus max pro ultra super mega mini prime select premium classic
original official limited edition season league cup championship arena stadium sponsor
partner official presented welcome thanks love life time day night week month year today
ltd inc co corp plc gmbh sa ag llc international national america europe asia london paris
tokyo berlin madrid rome milan york texas florida""".split()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def norm_token(s):
    return "".join(c for c in s.lower() if c in CHARSET)


# ----------------------------------------------------------------------------- data


def list_fonts(font_dir):
    out = []
    for p in sorted(Path(font_dir).iterdir()):
        if p.suffix.lower() not in (".ttf", ".otf") or any(b in p.name.lower() for b in BAD_FONTS):
            continue
        try:
            f = ImageFont.truetype(str(p), 40)
            ma, mw = f.getmask("a"), f.getmask("W")
            if ma.getbbox() is None or mw.getbbox() is None or (ma.size == mw.size and bytes(ma) == bytes(mw)):
                continue
        except Exception:
            continue
        out.append(str(p))
    return out


def list_logos(lib_dir):
    """(rgba path, lines or IGNORE or []) for every library variant."""
    out = []
    for info in sorted(Path(lib_dir).glob("*/*/info.json")):
        d = json.loads(info.read_text())
        out.append((str(info.parent / "rgba.png"), logo_lines(d["brand"], d["variant"])))
    return out


def list_backgrounds(footage_dir):
    return sorted(str(p) for p in Path(footage_dir).glob("*/*.png"))


def random_word(rng, tokens):
    r = rng.random()
    if r < 0.35:
        return rng.choice(tokens)
    if r < 0.6:
        w = rng.choice(WORDS)
        if rng.random() < 0.3:
            w += rng.choice(WORDS)
        return w
    if r < 0.75:
        n = rng.randint(1, 8)
        alphabet = CHARSET if rng.random() < 0.5 else "0123456789"
        return "".join(rng.choice(alphabet) for _ in range(n))
    cons, vow = "bcdfghjklmnprstvwxyz", "aeiou"
    w = "".join(rng.choice(cons) + rng.choice(vow) + (rng.choice(cons) if rng.random() < 0.3 else "") for _ in range(rng.randint(1, 4)))
    return w


def case_variant(rng, w):
    r = rng.random()
    return w.upper() if r < 0.4 else (w.capitalize() if r < 0.65 else w)


def rand_colour(rng):
    return tuple(rng.randint(0, 255) for _ in range(3))


def contrasting(rng, c):
    lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    while True:
        d = rand_colour(rng)
        if abs(0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2] - lum) > 60:
            return d


class Source:
    """Per-worker caches of fonts, logo images and background frames."""

    def __init__(self, fonts, logos, backgrounds, seed):
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(seed)
        self.fonts = fonts
        self.logos = logos
        self.text_logos = [l for l in logos if l[1] and l[1] != IGNORE]
        self.backgrounds = backgrounds
        self.tokens = sorted({t for _, ls in self.text_logos for t, _ in ls})
        self.font_cache = {}
        self.logo_cache = {}
        self.bg_cache = []

    def font(self, size):
        path = self.rng.choice(self.fonts)
        key = (path, size)
        if key not in self.font_cache:
            if len(self.font_cache) > 400:
                self.font_cache.clear()
            self.font_cache[key] = ImageFont.truetype(path, size)
        return self.font_cache[key]

    def logo(self, path):
        if path not in self.logo_cache:
            im = Image.open(path).convert("RGBA")
            im.thumbnail((432, 432))
            self.logo_cache[path] = np.asarray(im, dtype=np.float32) / 255.0
        return self.logo_cache[path]

    def background(self, w, h):
        rng = self.rng
        if rng.random() < 0.2:
            # procedural clutter
            c0, c1 = np.array(rand_colour(rng), np.float32), np.array(rand_colour(rng), np.float32)
            t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
            img = c0 * (1 - t) + c1 * t + np.zeros((h, 1, 1), np.float32)
            pil = Image.fromarray(img.clip(0, 255).astype(np.uint8))
            d = ImageDraw.Draw(pil)
            for _ in range(rng.randint(0, 25)):
                x0, y0 = rng.randint(-20, w), rng.randint(-20, h)
                if rng.random() < 0.5:
                    d.rectangle((x0, y0, x0 + rng.randint(2, w // 3 + 2), y0 + rng.randint(2, h // 3 + 2)), fill=rand_colour(rng))
                else:
                    d.line((x0, y0, rng.randint(0, w), rng.randint(0, h)), fill=rand_colour(rng), width=rng.randint(1, 6))
            img = np.asarray(pil, np.float32) + self.nprng.normal(0, rng.uniform(0, 8), (h, w, 1)).astype(np.float32)
            return img.clip(0, 255) / 255.0
        if len(self.bg_cache) < 12 or rng.random() < 0.03:
            im = np.asarray(Image.open(rng.choice(self.backgrounds)).convert("RGB"), np.uint8)
            if len(self.bg_cache) >= 12:
                self.bg_cache[rng.randrange(12)] = im
            else:
                self.bg_cache.append(im)
        im = rng.choice(self.bg_cache)
        s = rng.uniform(max(w / im.shape[1], h / im.shape[0], 0.5), 2.0)
        if abs(s - 1) > 0.05 or im.shape[0] < h or im.shape[1] < w:
            im = np.asarray(Image.fromarray(im).resize((max(w, round(im.shape[1] * s)), max(h, round(im.shape[0] * s))), Image.BILINEAR), np.uint8)
        y, x = rng.randint(0, im.shape[0] - h), rng.randint(0, im.shape[1] - w)
        out = im[y : y + h, x : x + w].astype(np.float32) / 255.0
        if rng.random() < 0.5:
            out = out[:, ::-1]
        return np.ascontiguousarray(out)

    # ---------------------------------------------------------------- text objects

    def text_object(self, single_line=False):
        """RGBA float image, lines [(token, (x0, y0, x1, y1) px)], kind ('text'|'neg'|'ignore')."""
        rng = self.rng
        r = rng.random()
        if r < 0.3 and self.text_logos:
            path, lines = rng.choice(self.text_logos)
            img = self.logo(path)
            h, w = img.shape[:2]
            ls = [(t, (b[0] * w, b[1] * h, b[2] * w, b[3] * h)) for t, b in lines]
            if single_line:
                t, (x0, y0, x1, y1) = rng.choice(ls)
                return img, [(t, (x0, y0, x1, y1))], "text"
            return img, ls, "text"
        if r < 0.4 and not single_line:
            path, lines = rng.choice(self.logos)
            img = self.logo(path)
            if lines == IGNORE:
                return img, [], "ignore"
            if not lines:
                return img, [], "neg"
            h, w = img.shape[:2]
            return img, [(t, (b[0] * w, b[1] * h, b[2] * w, b[3] * h)) for t, b in lines], "text"
        n_lines = 1 if single_line or rng.random() < 0.8 else 2
        fsize = 48
        words = []
        for _ in range(n_lines):
            w = random_word(rng, self.tokens)
            if rng.random() < 0.15:
                w = w + " " + random_word(rng, self.tokens)
            words.append(case_variant(rng, w))
        font = self.font(fsize)
        fg = rand_colour(rng)
        plate = rng.random() < 0.35
        bg = contrasting(rng, fg)
        spacing = rng.choice([0, 0, 0, 2, 6, 12])
        rendered = []
        for w in words:
            bbox = font.getbbox(w)
            if spacing:
                width = sum(font.getbbox(c)[2] for c in w) + spacing * (len(w) - 1)
            else:
                width = bbox[2]
            rendered.append((w, bbox, width))
        lh = max(b[3] for _, b, _ in rendered) - min(b[1] for _, b, _ in rendered)
        W = int(max(r[2] for r in rendered) + 2 * fsize)
        H = int(n_lines * (lh + fsize * 0.4) + fsize)
        canvas = Image.new("RGBA", (W, H), bg + (255,) if plate else (0, 0, 0, 0))
        ink = Image.new("L", (W, H), 0)
        d, di = ImageDraw.Draw(canvas), ImageDraw.Draw(ink)
        lines = []
        y = fsize * 0.5
        for w, bbox, width in rendered:
            x = (W - width) / 2 if rng.random() < 0.5 else fsize
            if spacing:
                cx = x
                for c in w:
                    d.text((cx, y), c, font=font, fill=fg + (255,))
                    di.text((cx, y), c, font=font, fill=255)
                    cx += font.getbbox(c)[2] + spacing
            else:
                d.text((x, y), w, font=font, fill=fg + (255,))
                di.text((x, y), w, font=font, fill=255)
            # ink bbox of this line
            band = np.asarray(ink, np.uint8)[int(y + bbox[1]) - 2 : int(y + bbox[3]) + 3]
            ys, xs = np.nonzero(band)
            tok = norm_token(w)
            if len(xs) and tok:
                y0 = int(y + bbox[1]) - 2
                lines.append((tok, (float(xs.min()), float(y0 + ys.min()), float(xs.max() + 1), float(y0 + ys.max() + 1))))
            y += lh + fsize * 0.4
        img = np.asarray(canvas, np.float32) / 255.0
        if rng.random() < 0.2:  # outline / shadow
            sh = np.asarray(ink.filter(ImageFilter.MaxFilter(3)), np.float32)[..., None] / 255.0
            c = np.array(contrasting(rng, fg), np.float32) / 255.0
            a = img[..., 3:4]
            img = np.concatenate([img[..., :3] * a + c * (1 - a) * sh, np.maximum(a, sh)], -1)
        if not plate:
            # crop to ink + margin
            a = img[..., 3]
            ys, xs = np.nonzero(a > 0)
            if len(xs) == 0:
                return self.text_object(single_line)
            m = 6
            x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
            img = img[y0 : ys.max() + m, x0 : xs.max() + m]
            lines = [(t, (a0 - x0, b0 - y0, a1 - x0, b1 - y0)) for t, (a0, b0, a1, b1) in lines]
        if not lines:
            return self.text_object(single_line)
        return img, lines, "text"


# ----------------------------------------------------------------------------- warps


def solve_homography(src, dst):
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = np.linalg.solve(np.array(a, np.float64), np.array(b, np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def apply_h(h, x, y):
    w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    return (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w, (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w


class Warp:
    """Backward map from warped-object px to object px (both in object px units)."""

    def __init__(self, rng, w, h, kind):
        self.kind = kind
        self.w, self.h = w, h
        s = max(w, h)
        jit = 0.06 if kind == "flat" else 0.03
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [(x + rng.gauss(0, jit) * s, y + rng.gauss(0, jit) * s) for x, y in src]
        self.hinv = np.linalg.inv(solve_homography(src, dst))
        if kind == "cylinder":
            self.r = w * rng.uniform(0.35, 0.9)
            self.r = max(self.r, w / math.pi * 1.02)
            self.pitch = rng.uniform(-0.5, 0.5)
            self.spin = rng.gauss(0, 0.25)
        if kind == "cloth":
            self.waves = [(rng.uniform(0.3, 1.5), rng.uniform(0.3, 1.5), rng.uniform(0, 2 * math.pi), rng.gauss(0, 0.018) * s, rng.gauss(0, 0.018) * s) for _ in range(3)]

    def backward(self, x, y):
        x, y = apply_h(self.hinv, x, y)
        if self.kind == "cylinder":
            # object wrapped on a cylinder (axis vertical, through the object centre), seen
            # from the front with a pitch: x' = r sin(t + spin) - r sin(spin), y' = y + pitch r (1 - cos t)
            r, s0 = self.r, self.spin
            xs = np.clip((x - self.w / 2) / r + math.sin(s0), -0.999, 0.999)
            t = np.arcsin(xs) - s0
            x = self.w / 2 + r * t
            y = y - self.pitch * r * (1 - np.cos(t + s0)) * 0.5
        elif self.kind == "cloth":
            for fx, fy, ph, ax, ay in self.waves:
                p = 2 * math.pi * (fx * x / self.w + fy * y / max(self.h, 1)) + ph
                x = x + ax * np.sin(p)
                y = y + ay * np.cos(p)
        return x, y


def bilinear(img, x, y):
    """Sample img (H x W x C) at float px coords (pixel centres at integer + 0.5)."""
    h, w = img.shape[:2]
    x = x - 0.5
    y = y - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[..., None].astype(np.float32)
    fy = (y - y0)[..., None].astype(np.float32)
    out = 0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xx, yy = x0 + dx, y0 + dy
            inside = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h))[..., None]
            v = img[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
            out = out + v * wx * wy * inside
    return out


def bilinear_clamp(img, x, y):
    """As the WGSL crop kernel: clamp-to-edge bilinear."""
    h, w = img.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1)
    y = np.clip(y - 0.5, 0, h - 1)
    x0 = np.minimum(np.floor(x).astype(np.int64), w - 2 if w > 1 else 0)
    y0 = np.minimum(np.floor(y).astype(np.int64), h - 2 if h > 1 else 0)
    fx = (x - x0)[..., None].astype(np.float32)
    fy = (y - y0)[..., None].astype(np.float32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def place(src, canvas, rng, target_h, centre, warp_kind, angle_sd=0.18):
    """Warps object `src` = (img, lines, kind) and composites it into `canvas` (float RGB,
    in place). Returns per-canvas-pixel line info: list of (token, inside-band mask,
    inside-rect mask, local height px, local angle) and a coverage mask."""
    img, lines, kind = src
    oh, ow = img.shape[:2]
    ref_h = np.median([b[3] - b[1] for _, b in lines]) if lines else oh * 0.5
    scale = target_h / max(ref_h, 1.0)
    # pre-shrink big objects (anti-aliasing)
    if scale < 0.6:
        k = max(scale * 1.6, 0.05)
        nw, nh = max(2, round(ow * k)), max(2, round(oh * k))
        img = np.asarray(Image.fromarray((img * 255).astype(np.uint8), "RGBA").resize((nw, nh), Image.BOX), np.float32) / 255.0
        kx, ky = nw / ow, nh / oh
        lines = [(t, (a * kx, b * ky, c * kx, d * ky)) for t, (a, b, c, d) in lines]
        oh, ow = nh, nw
        scale /= (kx + ky) / 2
    warp = Warp(rng, ow, oh, warp_kind)
    ang = rng.gauss(0, angle_sd)
    ca, sa = math.cos(ang), math.sin(ang)
    H, W = canvas.shape[:2]
    # only the window the object can reach (warps move it by a few % of its size)
    r = scale * math.hypot(ow, oh) * 0.5 * 1.3 + 4
    wx0, wx1 = max(0, int(centre[0] - r)), min(W, int(centre[0] + r) + 1)
    wy0, wy1 = max(0, int(centre[1] - r)), min(H, int(centre[1] + r) + 1)
    full_cover = np.zeros((H, W), bool)
    infos = []
    if wx1 - wx0 < 3 or wy1 - wy0 < 3:
        return [(tok, full_cover, full_cover, np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)) for tok, _ in lines], full_cover, kind
    ys, xs = np.mgrid[wy0:wy1, wx0:wx1].astype(np.float32) + 0.5
    # canvas -> warped-object px: inverse similarity around the centre
    dx, dy = xs - centre[0], ys - centre[1]
    u = (ca * dx + sa * dy) / scale + ow / 2
    v = (-sa * dx + ca * dy) / scale + oh / 2
    sx, sy = warp.backward(u.astype(np.float64), v.astype(np.float64))
    rgba = bilinear(img, sx, sy)
    a = rgba[..., 3:4]
    win = canvas[wy0:wy1, wx0:wx1]
    win[:] = win * (1 - a) + rgba[..., :3] * a
    full_cover[wy0:wy1, wx0:wx1] = a[..., 0] > 0.02
    # local Jacobian of (sx, sy) wrt canvas px
    sxy, sxx = np.gradient(sx)
    syy, syx = np.gradient(sy)
    det = sxx * syy - sxy * syx
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    bx, by = syy / det, -syx / det  # d(canvas)/d(sx): baseline direction
    vx, vy = -sxy / det, sxx / det  # d(canvas)/d(sy)
    loc_a_w = np.arctan2(by, bx).astype(np.float32)
    vlen = np.hypot(vx, vy).astype(np.float32)

    def full(x, dtype):
        o = np.zeros((H, W), dtype)
        o[wy0:wy1, wx0:wx1] = x
        return o

    loc_a = full(loc_a_w, np.float32)
    for tok, (x0, y0, x1, y1) in lines:
        h = y1 - y0
        cy = (y0 + y1) / 2
        rect = (sx >= x0) & (sx < x1) & (sy >= y0) & (sy < y1)
        band = rect & (np.abs(sy - cy) <= SHRINK * h)
        infos.append((tok, full(band, bool), full(rect, bool), full(vlen * h, np.float32), loc_a))
    cover = full_cover
    return infos, cover, kind


def degrade(img, rng, nprng):
    """Blur, noise, colour jitter, JPEG on a float RGB image."""
    if rng.random() < 0.5:
        img = img * rng.uniform(0.6, 1.3) + rng.uniform(-0.15, 0.15)
        img = img * np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    pil = Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.5:
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    if rng.random() < 0.15:
        k = rng.choice([3, 5])
        kern = [0.0] * (k * k)
        if rng.random() < 0.5:
            for i in range(k):
                kern[(k // 2) * k + i] = 1.0
        else:
            for i in range(k):
                kern[i * k + k // 2] = 1.0
        pil = pil.filter(ImageFilter.Kernel((k, k), kern, scale=k))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=rng.randint(25, 90))
        pil = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    out = np.asarray(pil, np.float32) / 255.0
    if rng.random() < 0.4:
        out = out + nprng.normal(0, rng.uniform(0.005, 0.03), out.shape).astype(np.float32)
    return out.clip(0, 1)


def warp_kind(rng):
    r = rng.random()
    return "flat" if r < 0.4 else ("cylinder" if r < 0.7 else "cloth")


# ----------------------------------------------------------------------------- det samples

DET_PATCH = 384


def det_sample(src):
    """Input patch (3 x P x P uint8, det input scale) and per-cell targets
    (prob, weight, log2 native height, cos2a, sin2a) at P / DET_STRIDE."""
    rng = src.rng
    P = DET_PATCH
    canvas = src.background(P, P).copy()
    G = P // DET_STRIDE
    pos = np.zeros((P, P), bool)
    ign = np.zeros((P, P), bool)
    hsum = np.zeros((P, P), np.float32)
    csum = np.zeros((P, P), np.float32)
    ssum = np.zeros((P, P), np.float32)
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4])):
        obj = src.text_object()
        th = math.exp(rng.uniform(math.log(3.5), math.log(110)))  # text height, det input px
        centre = (rng.uniform(0, P), rng.uniform(0, P))
        infos, cover, kind = place(obj, canvas, rng, th, centre, warp_kind(rng))
        # a new object occludes earlier targets
        pos &= ~cover
        ign &= ~cover
        if kind == "ignore":
            ign |= cover
            continue
        for tok, band, rect, loc_h, loc_a in infos:
            pos |= band
            ign |= rect & ~band
            hsum[band] = loc_h[band] * DET_FACTOR
            csum[band] = np.cos(2 * loc_a[band])
            ssum[band] = np.sin(2 * loc_a[band])
        if th < 4.0:  # too small to learn: don't penalise either way
            for _, band, rect, _, _ in infos:
                ign |= rect
                pos &= ~rect
    img = degrade(canvas, rng, src.nprng)
    x = (img * 255).round().astype(np.uint8).transpose(2, 0, 1)

    def pool(a):
        return a.reshape(G, DET_STRIDE, G, DET_STRIDE).mean(axis=(1, 3))

    pfrac = pool(pos.astype(np.float32))
    prob = (pfrac >= 0.5).astype(np.float32)
    weight = np.where((pfrac > 0) & (pfrac < 0.5) | (pool(ign.astype(np.float32)) > 0) & (prob == 0), 0.0, 1.0).astype(np.float32)
    cnt = np.maximum(pool(pos.astype(np.float32)) * DET_STRIDE**2, 1)
    hh = (pool(np.where(pos, np.log2(np.maximum(hsum, 1.0)), 0)) * DET_STRIDE**2) / cnt
    cc = pool(csum) * DET_STRIDE**2 / cnt
    ss = pool(ssum) * DET_STRIDE**2 / cnt
    t = np.stack([prob, weight, hh, cc, ss]).astype(np.float32)
    return x, t


# ----------------------------------------------------------------------------- rec samples


def crop_quad(points, angle, height, cell):
    """The crop rectangle of a text line, exactly as crates/detect/src/text.rs builds it:
    points = (N, 2) px of the line's cells, angle = baseline angle, height = predicted text
    height. Returns origin (top-left), unit axes d (along) and n (down), length, crop height."""
    d = np.array([math.cos(angle), math.sin(angle)])
    n = np.array([-d[1], d[0]])
    u = points @ d
    v = points @ n
    pad = 0.2 * height + cell / 2
    u0, u1 = u.min() - pad, u.max() + pad
    vc = (v.min() + v.max()) / 2
    hh = max(1.35 * height, (v.max() - v.min()) + 1.1 * height)
    origin = d * u0 + n * (vc - hh / 2)
    return origin, d, n, u1 - u0, hh


def crop_width(length, hh):
    w = int(round(REC_H * length / max(hh, 1e-6) / REC_STRIDE)) * REC_STRIDE
    return max(REC_STRIDE * 4, min(REC_MAX_W, w))


def sample_crop(img, origin, d, n, length, hh, w):
    """Gray crop (REC_H x w) of float RGB `img`, n x n supersampled bilinear as text_crop.wgsl."""
    sx_step, sy_step = length / w, hh / REC_H
    nsx, nsy = min(4, max(1, math.ceil(sx_step))), min(4, max(1, math.ceil(sy_step)))
    cy, cx = np.mgrid[0:REC_H, 0:w].astype(np.float64)
    acc = 0
    for j in range(nsy):
        for i in range(nsx):
            a = (cx + (i + 0.5) / nsx) * sx_step
            b = (cy + (j + 0.5) / nsy) * sy_step
            px = origin[0] + d[0] * a + n[0] * b
            py = origin[1] + d[1] * a + n[1] * b
            acc = acc + bilinear_clamp(img, px, py)
    rgb = acc / (nsx * nsy)
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def rec_sample(src):
    """(gray crop REC_H x w in [0, 1], label indices)."""
    rng = src.rng
    while True:
        obj = src.text_object(single_line=True)
        img, lines, _ = obj
        tok, (x0, y0, x1, y1) = lines[0]
        if 1 <= len(tok) <= REC_MAX_W // REC_STRIDE // 2 - 2:
            break
    th = math.exp(rng.uniform(math.log(6), math.log(40)))
    ratio = (x1 - x0) / max(y1 - y0, 1)
    cw = int(min(1600, th * ratio * 1.6 + 6 * th + 60))
    chh = int(th * 5 + 60)
    canvas = src.background(cw, chh).copy()
    centre = (cw / 2 + rng.gauss(0, th * 0.3), chh / 2 + rng.gauss(0, th * 0.3))
    # nearby clutter text
    if rng.random() < 0.3:
        place(src.text_object(), canvas, rng, th * rng.uniform(0.5, 1.2), (centre[0] + rng.uniform(-cw / 2, cw / 2), centre[1] + rng.choice([-1, 1]) * th * rng.uniform(1.8, 3)), warp_kind(rng))
    infos, _, _ = place(obj, canvas, rng, th, centre, warp_kind(rng), angle_sd=0.15)
    _, band, rect, loc_h, loc_a = infos[0]
    if band.sum() < 4 or band[0].any() or band[-1].any() or band[:, 0].any() or band[:, -1].any():
        return rec_sample(src)
    img = degrade(canvas, rng, src.nprng)
    ys, xs = np.nonzero(band)
    pts = np.stack([xs + 0.5, ys + 0.5], 1).astype(np.float64)
    # emulate the det net: cell-quantised points, noisy height and angle
    cell = rng.uniform(2.0, 8.0)
    pts = (np.floor(pts / cell) + 0.5) * cell
    a2 = np.arctan2(np.sin(2 * loc_a[band]).mean(), np.cos(2 * loc_a[band]).mean()) / 2 + rng.gauss(0, 0.04)
    hpred = float(np.median(loc_h[band])) * math.exp(rng.gauss(0, 0.12))
    origin, d, n, length, hh = crop_quad(pts, a2, hpred, cell)
    origin = origin + d * rng.gauss(0, 0.15 * hpred) + n * rng.gauss(0, 0.07 * hpred)
    length *= math.exp(rng.gauss(0, 0.06))
    w = crop_width(length, hh)
    g = sample_crop(img, origin, d, n, length, hh, w)
    if rng.random() < 0.5:
        g = 1 - g
    return g.astype(np.float32), [CHARSET.index(c) + 1 for c in tok]


# ----------------------------------------------------------------------------- datasets



def rec_collate(batch):
    """List of rec samples -> (x N x 1 x REC_H x W float32 (gray - 0.5, 0 padded), steps per
    crop, concatenated labels, label lengths)."""
    W = max(g.shape[1] for g, _ in batch)
    x = np.zeros((len(batch), 1, REC_H, W), np.float32)
    widths, labels, lens = [], [], []
    for i, (g, lab) in enumerate(batch):
        x[i, 0, :, : g.shape[1]] = g - 0.5
        widths.append(g.shape[1] // REC_STRIDE)
        labels += lab
        lens.append(len(lab))
    return x, np.array(widths, np.int64), np.array(labels, np.int64), np.array(lens, np.int64)


# ----------------------------------------------------------------------------- pool workers

_SRC = None


def worker_init(fonts, logos, bgs, seed):
    global _SRC
    import os

    _SRC = Source(fonts, logos, bgs, seed * 100003 + os.getpid())


def det_batch(n):
    xs, ts = zip(*(det_sample(_SRC) for _ in range(n)))
    return np.stack(xs), np.stack(ts)


def rec_batch(n):
    return rec_collate([rec_sample(_SRC) for _ in range(n)])


def preview(a, fonts, logos, bgs):
    """Writes a few training samples as PNGs (sanity check of the generator)."""
    src = Source(fonts, logos, bgs, 5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        x, t = det_sample(src)
        img = x.transpose(1, 2, 0).copy()
        pm = np.kron(t[0], np.ones((DET_STRIDE, DET_STRIDE)))
        wm = np.kron(t[1], np.ones((DET_STRIDE, DET_STRIDE)))
        img[..., 0] = np.where(pm > 0.5, 255, img[..., 0])
        img[..., 2] = np.where(wm < 0.5, 255, img[..., 2])
        Image.fromarray(img).save(out / f"det_{i}.png")
    crops = [rec_sample(src) for _ in range(24)]
    W = max(g.shape[1] for g, _ in crops)
    sheet = np.zeros((len(crops) * (REC_H + 4), W), np.uint8)
    for i, (g, lab) in enumerate(crops):
        sheet[i * (REC_H + 4) : i * (REC_H + 4) + REC_H, : g.shape[1]] = (g * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(sheet).save(out / "rec.png")
    (out / "rec.txt").write_text("\n".join("".join(CHARSET[k - 1] for k in lab) for _, lab in crops))


