"""Stage-2 classifier crops: extracts 128x128 crops from synth clips into one npz shard per clip.

Polls the given synth sets and processes each clip as soon as its DONE file appears; exits
when every expected clip of every set has a shard. Runs in the uv environment (scripts/py) (PIL + numpy).

Crop rule: square of side 1.2 x the longest box side, centred on the box, from the full-res
frame (edge replication at the borders), resized to 128x128 (area when shrinking).

Per clip shard <cache>/<set>/<clip>.npz:
  crops   uint8 [N,128,128,3]
  kind    int8  0 positive, 1 unknown branding (distractor), 2 not branding: footage crop,
                3 not branding: rendered look-alike
  jit     int8  0 clean, 1 jittered box, 2 partial sub-box
  variant int16 index into library.json "variants" (-1 for non-positives)
  surface int8  0 flat, 1 cylinder, 2 cloth (-1)
  vis     f32   sqrt(visible px) of the instance (positives), sqrt(box area) otherwise
  occ     f32   occluded fraction (positives)
  side    f32   crop side in frame px (before the resize to 128)
  frame   int16 frame index;  inst int16 instance id (positives)
  bg      int8  1 footage background used in training (frames_train), 0 footage not in
                training, 2 procedural, -1 unknown
  font_split int8 for look-alikes: 0 train fonts, 1 held-out fonts (-1 otherwise)

Raw frames: with --prune-frames, once a TRAINING clip's shard is written and verified, the clip's
image directories (frames/, gt_sil/, gt_rule/, gt_inst/, gt_dist/) are deleted; clip.json,
labels.jsonl and DONE stay (so synthesis does not regenerate the clip) plus a PRUNED marker. Test
sets always keep their frames. To get a pruned clip's frames back, delete its directory and re-run
synthesis with the same seed (clips are deterministic).

Usage (Windows paths):
  python cls_data.py --library L --frames-train D --linux-fonts D --cache C
      --set NAME=DIR:EXPECTED[:test] ... [--workers 8] [--prune-frames]
"""
import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = 128
SURF = {"flat": 0, "cylinder": 1, "cloth": 2}
SYMBOL_FONTS = ("segoeicons", "segmdl2", "holomdl2", "marlett", "symbol", "webdings", "wingding", "mtextra", "bssym")

G = {}  # per-worker globals (set by init)


# ---------------------------------------------------------------- fonts / words

def list_fonts(linux_fonts):
    paths = sorted(str(p) for p in Path("C:/Windows/Fonts").glob("*.ttf"))
    if linux_fonts:
        paths += sorted(str(p) for p in Path(linux_fonts).rglob("*.ttf"))
    return [p for p in paths if not any(s in Path(p).stem.lower() for s in SYMBOL_FONTS)]


def font_is_test(path):
    """Deterministic 20% hold-out by file name."""
    return int(hashlib.md5(Path(path).name.lower().encode()).hexdigest(), 16) % 5 == 0


def banned_tokens(library):
    variants = json.load(open(Path(library) / "library.json"))["variants"]
    toks = set()
    for b in {v.split("/")[0] for v in variants}:
        toks.add(b.replace("-", ""))
        toks.update(t for t in b.split("-") if len(t) >= 3)
    return toks


SYL_C = "bcdfghjklmnprstvwz"
SYL_V = "aeiou"


def random_word(rng, banned):
    for _ in range(100):
        if rng.random() < 0.5:
            n = rng.randint(1, 4)
            w = "".join(rng.choice(SYL_C) + rng.choice(SYL_V) + (rng.choice(SYL_C) if rng.random() < 0.3 else "") for _ in range(n))
        else:
            w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9)))
        lw = w.lower()
        if lw in banned or any(t in lw for t in banned if len(t) >= 4):
            continue
        r = rng.random()
        if r < 0.4:
            w = w.upper()
        elif r < 0.7:
            w = w.capitalize()
        if rng.random() < 0.25:
            w2 = random_word(rng, banned) if rng.random() < 0.5 else None
            if w2:
                w = w + rng.choice([" ", "\n"]) + w2
        return w
    return "kato"


def random_number(rng):
    t = rng.random()
    if t < 0.35:  # jersey
        return str(rng.randint(0, 99))
    if t < 0.65:  # price
        v = rng.choice([rng.randint(1, 99), rng.randint(1, 999)])
        c = rng.randint(0, 99)
        return rng.choice([f"${v}.{c:02d}", f"{v},{c:02d} \u20ac", f"\u00a3{v}", f"{v}.{c:02d}", f"{v}%", f"-{rng.randint(5, 70)}%"])
    L = "ABCDEFGHJKLMNPRSTUVWXYZ"
    return rng.choice([
        f"{rng.choice(L)}{rng.choice(L)} {rng.randint(100, 999)} {rng.choice(L)}{rng.choice(L)}",
        f"{rng.randint(1, 9)}{rng.choice(L)}{rng.choice(L)}{rng.choice(L)}{rng.randint(100, 999)}",
        f"{rng.choice(L)}-{rng.randint(1000, 9999)}",
        f"{rng.randint(10, 99)}:{rng.randint(0, 59):02d}",
    ])


def rand_colour(rng):
    if rng.random() < 0.35:
        v = rng.choice([0, 20, 235, 255])
        return (v, v, v)
    return tuple(rng.randint(0, 255) for _ in range(3))


def contrast_colour(rng, c):
    for _ in range(20):
        d = rand_colour(rng)
        if sum(abs(a - b) for a, b in zip(c, d)) > 200:
            return d
    return tuple(255 - v for v in c)


def load_font(rng, fonts, size):
    for _ in range(10):
        try:
            return ImageFont.truetype(rng.choice(fonts), size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_text_layer(rng, fonts, text, colour):
    size = 64
    font = load_font(rng, fonts, size)
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    try:
        x0, y0, x1, y1 = tmp.multiline_textbbox((0, 0), text, font=font)
    except Exception:
        return None
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return None
    pad = 6
    img = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    stroke = rng.choice([0, 0, 0, 2, 3])
    d.multiline_text((pad - x0, pad - y0), text, font=font, fill=colour + (255,), align="center",
                     stroke_width=stroke, stroke_fill=contrast_colour(rng, colour) + (255,))
    if img.getbbox() is None:
        return None
    return img


def arrow_poly(w, h, rng):
    sw = h * rng.uniform(0.3, 0.5)
    hx = w * rng.uniform(0.55, 0.75)
    cy = h / 2
    return [(0, cy - sw / 2), (hx, cy - sw / 2), (hx, 0), (w, cy), (hx, h), (hx, cy + sw / 2), (0, cy + sw / 2)]


def draw_sign_layer(rng, fonts, banned):
    w = rng.randint(80, 200)
    h = rng.choice([w, int(w * rng.uniform(0.35, 0.9))])
    img = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fill = rand_colour(rng) + (255,)
    shape = rng.choice(["rrect", "rect", "circle", "arrow", "triangle", "octagon", "rrect"])
    box = (4, 4, 4 + w, 4 + h)
    outline = contrast_colour(rng, fill[:3]) + (255,) if rng.random() < 0.4 else None
    ow = rng.randint(2, 6)
    if shape == "rrect":
        d.rounded_rectangle(box, radius=rng.randint(4, max(5, min(w, h) // 3)), fill=fill, outline=outline, width=ow)
    elif shape == "rect":
        d.rectangle(box, fill=fill, outline=outline, width=ow)
    elif shape == "circle":
        d.ellipse((4, 4, 4 + w, 4 + w if h == w else 4 + h), fill=fill, outline=outline, width=ow)
    elif shape == "arrow":
        pts = [(4 + x, 4 + y) for x, y in arrow_poly(w, h, rng)]
        d.polygon(pts, fill=fill, outline=outline)
    elif shape == "triangle":
        d.polygon([(4 + w / 2, 4), (4 + w, 4 + h), (4, 4 + h)], fill=fill, outline=outline, width=ow)
    else:
        r = min(w, h) / 2
        cx, cy = 4 + w / 2, 4 + h / 2
        d.polygon([(cx + r * math.cos(math.pi / 8 + k * math.pi / 4), cy + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)], fill=fill, outline=outline, width=ow)
    if shape in ("rrect", "rect", "circle", "octagon") and rng.random() < 0.6:
        text = random_number(rng) if rng.random() < 0.5 else random_word(rng, banned)
        t = draw_text_layer(rng, fonts, text.replace("\n", " "), contrast_colour(rng, fill[:3]))
        if t is not None:
            s = min(w * 0.8 / t.width, h * 0.7 / t.height)
            t = t.resize((max(1, int(t.width * s)), max(1, int(t.height * s))), Image.LANCZOS)
            img.alpha_composite(t, (4 + (w - t.width) // 2, 4 + (h - t.height) // 2))
    return img


def perspective_coeffs(src, dst):
    """PIL PERSPECTIVE coefficients mapping output (dst) points to input (src) points."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def warp_layer(rng, layer):
    """Random rotation + perspective of an RGBA layer (expanded canvas, tight bbox crop)."""
    layer = layer.rotate(rng.uniform(-25, 25), resample=Image.BICUBIC, expand=True)
    w, h = layer.size
    j = 0.12
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(x + rng.uniform(-j, j) * w, y + rng.uniform(-j, j) * h) for x, y in src]
    sx = rng.uniform(0.7, 1.3)
    dst = [(x * sx, y) for x, y in dst]
    mx, my = min(p[0] for p in dst), min(p[1] for p in dst)
    dst = [(x - mx, y - my) for x, y in dst]
    W = int(max(p[0] for p in dst)) + 1
    H = int(max(p[1] for p in dst)) + 1
    out = layer.transform((W, H), Image.PERSPECTIVE, perspective_coeffs(src, dst), Image.BICUBIC)
    bb = out.getchannel("A").point(lambda a: 255 if a > 20 else 0).getbbox()
    return out.crop(bb) if bb else None


def make_lookalike(rng, fonts, banned):
    for _ in range(10):
        t = rng.random()
        if t < 0.4:
            layer = draw_text_layer(rng, fonts, random_word(rng, banned), rand_colour(rng))
        elif t < 0.7:
            layer = draw_text_layer(rng, fonts, random_number(rng), rand_colour(rng))
        else:
            layer = draw_sign_layer(rng, fonts, banned)
        if layer is None:
            continue
        if t < 0.7 and rng.random() < 0.35:  # text on a flat plate
            pad = int(layer.height * rng.uniform(0.1, 0.4))
            plate = Image.new("RGBA", (layer.width + 2 * pad, layer.height + 2 * pad), (0, 0, 0, 0))
            ImageDraw.Draw(plate).rounded_rectangle((0, 0, plate.width - 1, plate.height - 1), radius=rng.randint(0, pad + 1), fill=contrast_colour(rng, layer.getpixel((layer.width // 2, layer.height // 2))[:3]) + (255,))
            plate.alpha_composite(layer, (pad, pad))
            layer = plate
        layer = warp_layer(rng, layer)
        if layer is not None and layer.width >= 4 and layer.height >= 4:
            return layer
    return None


# ---------------------------------------------------------------- crops

def crop_square(frame, box, rng=None):
    """Square crop (side 1.2 x longest box side) centred on box, edge-replicated, -> 128 px."""
    x0, y0, x1, y1 = box
    side = max(2.0, 1.2 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return crop_at(frame, cx, cy, side), side


def crop_at(frame, cx, cy, side):
    H, W = frame.shape[:2]
    s = max(2, int(round(side)))
    ax = int(round(cx - s / 2))
    ay = int(round(cy - s / 2))
    xs = np.clip(np.arange(ax, ax + s), 0, W - 1)
    ys = np.clip(np.arange(ay, ay + s), 0, H - 1)
    if ax >= 0 and ay >= 0 and ax + s <= W and ay + s <= H:
        sub = frame[ay:ay + s, ax:ax + s]
    else:
        sub = frame[ys][:, xs]
    return to128(Image.fromarray(np.ascontiguousarray(sub)))


def to128(img):
    if img.width == OUT:
        return np.asarray(img.convert("RGB"))
    method = Image.BOX if img.width > OUT else Image.BILINEAR
    return np.asarray(img.convert("RGB").resize((OUT, OUT), method))


def jitter_box(rng, box, frac=0.15):
    x0, y0, x1, y1 = box
    s = max(x1 - x0, y1 - y0)
    j = lambda: rng.uniform(-frac, frac) * s
    nx0, ny0, nx1, ny1 = x0 + j(), y0 + j(), x1 + j(), y1 + j()
    if nx1 - nx0 < 2:
        nx0, nx1 = x0, x1
    if ny1 - ny0 < 2:
        ny0, ny1 = y0, y1
    return (nx0, ny0, nx1, ny1)


def partial_box(rng, box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    fw, fh = rng.uniform(0.6, 0.85), rng.uniform(0.6, 0.85)
    ox, oy = rng.uniform(0, 1 - fw) * w, rng.uniform(0, 1 - fh) * h
    return (x0 + ox, y0 + oy, x0 + ox + fw * w, y0 + oy + fh * h)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def free_square(rng, W, H, avoid, side):
    """A square of the given side (in frame) not overlapping any avoid box by IoU > 0.05."""
    side = min(side, H - 2)
    for _ in range(30):
        x = rng.uniform(0, W - side)
        y = rng.uniform(0, H - side)
        b = (x, y, x + side, y + side)
        if all(iou(b, a) <= 0.05 for a in avoid):
            return b
    return None


def random_box_side(rng):
    """Longest box side, matching the synth logo size law (log-uniform 20..720 px)."""
    return math.exp(rng.uniform(math.log(20), math.log(720)))


def lookalike_crop(rng, frame, avoid, fonts, banned):
    H, W = frame.shape[:2]
    bside = random_box_side(rng)
    side = 1.2 * bside
    sq = free_square(rng, W, H, avoid, side)
    if sq is None:
        return None
    layer = make_lookalike(rng, fonts, banned)
    if layer is None:
        return None
    # Render at native resolution (capped for speed), so blur/JPEG act at the true scale.
    R = int(min(max(side, 8), 384))
    bg = Image.fromarray(np.ascontiguousarray(frame[int(sq[1]):int(sq[1]) + int(side), int(sq[0]):int(sq[0]) + int(side)])).resize((R, R), Image.BOX if side > R else Image.BILINEAR)
    target = R / 1.2 * rng.uniform(0.85, 1.0)
    s = target / max(layer.width, layer.height)
    lw, lh = max(1, int(layer.width * s)), max(1, int(layer.height * s))
    layer = layer.resize((lw, lh), Image.LANCZOS if s < 1 else Image.BICUBIC)
    # Mild lighting on the layer colour.
    arr = np.asarray(layer).astype(np.float32)
    arr[..., :3] = np.clip(arr[..., :3] * rng.uniform(0.7, 1.15) + rng.uniform(-25, 25), 0, 255)
    layer = Image.fromarray(arr.astype(np.uint8), "RGBA")
    canvas = bg.convert("RGBA")
    canvas.alpha_composite(layer, ((R - lw) // 2, (R - lh) // 2))
    img = canvas.convert("RGB")
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5) * R / 128))
    if rng.random() < 0.7:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(30, 90))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return to128(img), side


# ---------------------------------------------------------------- per clip

def init_worker(variants, fonts_train, fonts_test, banned, frames_train):
    G["variant_idx"] = {v: i for i, v in enumerate(variants)}
    G["fonts"] = (fonts_train, fonts_test)
    G["banned"] = banned
    G["frames_train"] = set(frames_train)


def bg_flag(clip_dir):
    try:
        bg = json.load(open(clip_dir / "clip.json")).get("background", "")
    except Exception:
        return -1
    if bg.startswith("frames:"):
        return 1 if Path(bg[len("frames:"):]).name in G["frames_train"] else 0
    if bg.startswith("procedural"):
        return 2
    return -1


def process_clip(job):
    set_name, clip_dir, out_path, is_test = job
    clip_dir = Path(clip_dir)
    seed = int(hashlib.md5(f"{set_name}/{clip_dir.name}/{'test' if is_test else 'train'}".encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)
    fonts = G["fonts"][1 if is_test else 0]
    font_split = 1 if is_test else 0
    bg = bg_flag(clip_dir)
    rows = []  # (crop, kind, jit, variant, surface, vis, occ, side, frame, inst, font_split)

    def add(crop, kind, jit, side, frame_i, variant=-1, surface=-1, vis=0.0, occ=0.0, inst=-1, fs=-1):
        rows.append((crop, kind, jit, variant, surface, vis, occ, side, frame_i, inst, fs))

    labels = [json.loads(l) for l in open(clip_dir / "labels.jsonl") if l.strip()]
    for fl in labels:
        fi = fl["frame"]
        name = f"{fi:06d}.png"
        frame = np.asarray(Image.open(clip_dir / "frames" / name).convert("RGB"))
        inst_img = np.asarray(Image.open(clip_dir / "gt_inst" / name))
        H, W = frame.shape[:2]
        avoid = [tuple(i["bbox"]) for i in fl["instances"]] + [tuple(d) for d in fl["distractors"]]
        n_pos = 0
        for ins in fl["instances"]:
            ys, xs = np.nonzero(inst_img == ins["inst"])
            if len(xs) < 64:
                continue
            n_pos += 1
            box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            var = G["variant_idx"][f"{ins['brand']}/{ins['variant']}"]
            kw = dict(variant=var, surface=SURF[ins["surface"]], vis=math.sqrt(len(xs)), occ=ins["occluded_frac"], inst=ins["inst"])
            c, s = crop_square(frame, box)
            add(c, 0, 0, s, fi, **kw)
            for _ in range(3):
                c, s = crop_square(frame, jitter_box(rng, box))
                add(c, 0, 1, s, fi, **kw)
            c, s = crop_square(frame, partial_box(rng, box))
            add(c, 0, 2, s, fi, **kw)
        for d in fl["distractors"]:
            box = tuple(d)
            vis = math.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1])))
            c, s = crop_square(frame, box)
            add(c, 1, 0, s, fi, vis=vis)
            c, s = crop_square(frame, jitter_box(rng, box))
            add(c, 1, 1, s, fi, vis=vis)
        # Not branding: as many footage crops and look-alikes as positives (at least one each).
        for _ in range(max(1, n_pos)):
            bside = random_box_side(rng)
            sq = free_square(rng, W, H, avoid, 1.2 * bside)
            if sq is not None:
                c = crop_at(frame, (sq[0] + sq[2]) / 2, (sq[1] + sq[3]) / 2, sq[2] - sq[0])
                add(c, 2, 0, sq[2] - sq[0], fi, vis=bside)
            r = lookalike_crop(rng, frame, avoid, fonts, G["banned"])
            if r is not None:
                add(r[0], 3, 0, r[1], fi, vis=r[1] / 1.2, fs=font_split)
    if not rows:
        crops = np.zeros((0, OUT, OUT, 3), np.uint8)
    else:
        crops = np.stack([r[0] for r in rows])
    col = lambda k, dt: np.array([r[k] for r in rows], dt)
    tmp = str(out_path) + ".tmp.npz"
    np.savez(tmp, crops=crops, kind=col(1, np.int8), jit=col(2, np.int8), variant=col(3, np.int16),
             surface=col(4, np.int8), vis=col(5, np.float32), occ=col(6, np.float32), side=col(7, np.float32),
             frame=col(8, np.int16), inst=col(9, np.int16), font_split=col(10, np.int8),
             bg=np.full(len(rows), bg, np.int8))
    os.replace(tmp, out_path)
    return set_name, clip_dir.name, len(rows)


IMAGE_DIRS = ("frames", "gt_sil", "gt_rule", "gt_inst", "gt_dist")


def prune_clip(clip_dir, shard, nrows=None):
    """Deletes a training clip's image directories after checking its shard (the crops array
    loads and its row count matches `nrows`, or the shard's own fields when `nrows` is None).
    Returns the bytes freed (0 if nothing was deleted)."""
    with np.load(shard) as z:  # closed before deleting anything (Windows file locks)
        n_kind, n_crops = len(z["kind"]), z["crops"].shape[0]
    nrows = n_kind if nrows is None else nrows
    if n_kind != nrows or n_crops != nrows:
        print(f"  not pruning {clip_dir}: shard has {n_kind} rows, expected {nrows}", flush=True)
        return 0
    freed = 0
    for sub in IMAGE_DIRS:
        d = Path(clip_dir) / sub
        if d.is_dir():
            freed += sum(f.stat().st_size for f in d.iterdir() if f.is_file())
            shutil.rmtree(d)
    (Path(clip_dir) / "PRUNED").write_text("image directories deleted after crop extraction\n")
    return freed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--frames-train", required=True, help="dir whose entries name the training background clips")
    ap.add_argument("--linux-fonts", default="")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--set", action="append", required=True, help="NAME=DIR:EXPECTED[:test]")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--prune-frames", action="store_true", help="delete training clips' image dirs once their shard is verified")
    a = ap.parse_args()

    variants = json.load(open(Path(a.library) / "library.json"))["variants"]
    fonts = list_fonts(a.linux_fonts)
    fonts_test = [f for f in fonts if font_is_test(f)]
    fonts_train = [f for f in fonts if not font_is_test(f)]
    banned = sorted(banned_tokens(a.library))
    frames_train = sorted(os.listdir(a.frames_train))
    print(f"{len(variants)} variants, fonts {len(fonts_train)} train / {len(fonts_test)} held out, "
          f"{len(banned)} banned brand tokens, {len(frames_train)} training backgrounds", flush=True)
    sets = []
    for s in a.set:
        name, rest = s.split("=", 1)
        parts = rest.rsplit(":", 2)
        if parts[-1] == "test":
            d, n, test = parts[0], int(parts[1]), True
        else:
            d, n, test = rest.rsplit(":", 1)[0], int(rest.rsplit(":", 1)[1]), False
        out = Path(a.cache) / name
        out.mkdir(parents=True, exist_ok=True)
        sets.append((name, Path(d), n, test, out))
    meta = {"variants": variants, "fonts_train": fonts_train, "fonts_test": fonts_test, "frames_train": frames_train}
    json.dump(meta, open(Path(a.cache) / "meta.json", "w"), indent=1)

    t0 = time.time()
    done_count = {}
    pruned_bytes = 0
    if a.prune_frames:
        # Clips extracted before pruning existed: shard present, frames still on disk.
        for name, d, n, test, out in sets:
            if test:
                continue
            for i in range(n):
                cd, shard = d / f"clip_{i:04d}", out / f"clip_{i:04d}.npz"
                if shard.exists() and (cd / "frames").is_dir():
                    pruned_bytes += prune_clip(cd, shard)
        print(f"pruned {pruned_bytes / 1e9:.2f} GB of already-extracted training clips", flush=True)
    with Pool(a.workers, initializer=init_worker, initargs=(variants, fonts_train, fonts_test, banned, frames_train)) as pool:
        pending = {}
        while True:
            all_done = True
            for name, d, n, test, out in sets:
                have = sum(1 for i in range(n) if (out / f"clip_{i:04d}.npz").exists())
                done_count[name] = have
                if have < n:
                    all_done = False
                for i in range(n):
                    key = (name, i)
                    shard = out / f"clip_{i:04d}.npz"
                    cd = d / f"clip_{i:04d}"
                    if key in pending or shard.exists() or not (cd / "DONE").exists():
                        continue
                    pending[key] = pool.apply_async(process_clip, ((name, str(cd), str(shard), test),))
            for key in [k for k, r in pending.items() if r.ready()]:
                r = pending.pop(key)
                sname, clip, nrows = r.get()  # re-raises worker errors
                note = ""
                test = next(t for nm, _, _, t, _ in sets if nm == sname)
                if a.prune_frames and not test:
                    d = next(dd for nm, dd, _, _, _ in sets if nm == sname)
                    freed = prune_clip(d / clip, Path(a.cache) / sname / f"{clip}.npz", nrows)
                    pruned_bytes += freed
                    note = f", frames pruned ({freed / 1e6:.0f} MB)" if freed else ""
                print(f"[{time.time() - t0:7.1f}s] {sname}/{clip}: {nrows} crops{note}", flush=True)
            if all_done and not pending:
                break
            time.sleep(a.poll if not any(r.ready() for r in pending.values()) else 0.1)
    print("all sets done: " + ", ".join(f"{k} {v}" for k, v in done_count.items()), flush=True)
    if a.prune_frames:
        print(f"pruned {pruned_bytes / 1e9:.2f} GB of training-clip frames", flush=True)


if __name__ == "__main__":
    main()
