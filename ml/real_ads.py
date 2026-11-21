"""Real-ad frames, hand-masked, as a stage-1 segmenter pack (same layout as `brandmask seg-pack`).

Layout under --root (default data/real_ads):
  raw/<slug>__<ytid>.mp4        downloaded ads (yt-dlp)
  frames/<video>/tNNNN.png      640x360 frames (letterboxed to 16:9), NNNN = time in 1/10 s
  sheets/<video>.png            contact sheet of a video's frames (triage)
  ann/<video>.json              hand masks: {"tNNNN": {"brand": [shape, ...], "ignore": [shape, ...]}, ...}
                                shape = [x0, y0, x1, y1] (box) or [[x, y], [x, y], ...] (polygon),
                                640x360 pixel units. A frame listed with empty "brand" is a checked
                                negative (no branding). Frames not listed are not used.
Subcommands:
  extract              frames every --every s (+ the last 3 s at 0.5 s steps; end cards carry logos)
  sheet VIDEO          contact sheet with frame names
  grid VIDEO FRAME     frame upscaled 2x with a labelled 20 px grid, for reading coordinates
  check VIDEO [FRAME]  overlay of the masks (brand red, ignore yellow) on frames, for review
  pack NAME VIDEO...   writes <packs>/NAME/{x.bin,y.bin,inst.bin,index.json}
  registry             writes registry.tsv: source url -> mask file for every masked video
  fetch SLUG QUERY [TAG]  downloads one ad not seen before (archive.txt), extracts frames, sheet
  rebuild VIDEO...     re-downloads a masked video, extracts only its masked frames, deletes the video
  clean VIDEO...       deletes the video, its frames, sheet, grids and checks (the mask stays)

Labels: y = 250 inside a brand shape, 255 (ignore) in a ring around each shape's edge (2 px in,
3 px out: hand masks are not pixel-exact) and inside ignore shapes, 0 elsewhere.
"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 640, 360


def font(size):
    for p in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def duration(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout
    return float(out.strip())


def extract(root, every):
    for v in sorted((root / "raw").glob("*.mp4")):
        out = root / "frames" / v.stem
        if out.is_dir() and any(out.iterdir()):
            continue
        out.mkdir(parents=True, exist_ok=True)
        d = duration(v)
        ts = sorted(set([round(t, 1) for t in np.arange(0.5, d - 0.2, every)] + [round(t, 1) for t in np.arange(max(0.5, d - 3.0), d - 0.15, 0.5)]))
        for t in ts:
            dst = out / f"t{int(round(t * 10)):04d}.png"
            vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=area,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(v), "-frames:v", "1", "-vf", vf, "-y", str(dst)], check=True)
        print(f"{v.stem}: {len(ts)} frames ({d:.0f} s)")


def sheet(root, video, cols=6, tw=320):
    fr = sorted((root / "frames" / video).glob("t*.png"))
    th = tw * H // W
    rows = (len(fr) + cols - 1) // cols
    img = Image.new("RGB", (cols * tw, rows * (th + 16)), "black")
    d = ImageDraw.Draw(img)
    f = font(12)
    for k, p in enumerate(fr):
        x, y = (k % cols) * tw, (k // cols) * (th + 16)
        img.paste(Image.open(p).convert("RGB").resize((tw, th), Image.BOX), (x, y + 16))
        d.text((x + 3, y + 1), p.stem, fill="yellow", font=f)
    dst = root / "sheets" / f"{video}.png"
    dst.parent.mkdir(exist_ok=True)
    img.save(dst)
    print(dst)


def grid(root, video, frame, scale=2, x0=0, y0=0, x1=W, y1=H):
    im = Image.open(root / "frames" / video / f"{frame}.png").convert("RGB").crop((x0, y0, x1, y1))
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    f = font(11)
    step = 20 if (x1 - x0) > 200 else 10
    for gx in range((x0 // step) * step, x1 + 1, step):
        if gx < x0:
            continue
        X = (gx - x0) * scale
        d.line([(X, 0), (X, im.height)], fill=(0, 255, 255) if gx % 100 == 0 else (0, 140, 140), width=1)
        if gx % (step * 2) == 0:
            d.text((X + 2, 2), str(gx), fill="cyan", font=f)
    for gy in range((y0 // step) * step, y1 + 1, step):
        if gy < y0:
            continue
        Y = (gy - y0) * scale
        d.line([(0, Y), (im.width, Y)], fill=(0, 255, 255) if gy % 100 == 0 else (0, 140, 140), width=1)
        if gy % (step * 2) == 0:
            d.text((2, Y + 2), str(gy), fill="cyan", font=f)
    dst = root / "grids" / f"{video}__{frame}.png"
    dst.parent.mkdir(exist_ok=True)
    im.save(dst)
    print(dst)


def draw_shape(d, s, fill):
    if len(s) == 4 and not isinstance(s[0], (list, tuple)):
        d.rectangle([s[0], s[1], s[2] - 1, s[3] - 1], fill=fill)
    else:
        d.polygon([tuple(p) for p in s], fill=fill)


def shape_mask(s):
    m = Image.new("L", (W, H), 0)
    draw_shape(ImageDraw.Draw(m), s, 255)
    return np.asarray(m) > 0


def labels(entry):
    """-> y (uint8 HxW: 0 / 250 / 255), inst (uint8 HxW), instance list [(id, size, visible)]."""
    y = np.zeros((H, W), np.uint8)
    inst = np.zeros((H, W), np.uint8)
    union = np.zeros((H, W), bool)
    insts = []
    for j, s in enumerate(entry.get("brand", []), start=1):
        m = shape_mask(s)
        if not m.any():
            continue
        y[m] = 250
        inst[m] = np.maximum(inst[m], j)
        union |= m
        vis = int(m.sum())
        insts.append((j, float(np.sqrt(vis)) * 2560 / W, vis * (2560 // W) ** 2))
    # the ring follows the union of the brand shapes, so overlapping shapes of one logo
    # (stacked boxes, polygon + box) do not cut ignore lines through each other
    ui = Image.fromarray(union.astype(np.uint8) * 255)
    outer = np.asarray(ui.filter(ImageFilter.MaxFilter(7))) > 0  # 3 px out
    inner = np.asarray(ui.filter(ImageFilter.MinFilter(5))) > 0  # 2 px in
    y[outer & ~inner] = 255
    for s in entry.get("ignore", []):
        y[shape_mask(s) & (y == 0)] = 255
    return y, inst, insts


def check(root, video, frame=None):
    ann = json.loads((root / "ann" / f"{video}.json").read_text())
    names = [frame] if frame else sorted(ann)
    out = []
    for n in names:
        im = Image.open(root / "frames" / video / f"{n}.png").convert("RGB")
        y, _, _ = labels(ann[n])
        a = np.asarray(im).astype(np.float32)
        a[y == 250] = a[y == 250] * 0.45 + np.array([255, 0, 0]) * 0.55
        a[y == 255] = a[y == 255] * 0.5 + np.array([255, 255, 0]) * 0.5
        o = Image.fromarray(a.astype(np.uint8))
        ImageDraw.Draw(o).text((4, 4), n, fill="white", font=font(14))
        out.append(o)
    cols = 1 if len(out) == 1 else 3
    rows = (len(out) + cols - 1) // cols
    sh = Image.new("RGB", (cols * W, rows * H))
    for k, o in enumerate(out):
        sh.paste(o, ((k % cols) * W, (k // cols) * H))
    dst = root / "checks" / f"{video}{'__' + frame if frame else ''}.png"
    dst.parent.mkdir(exist_ok=True)
    sh.save(dst)
    print(dst)


def png_bytes(a, mode):
    b = io.BytesIO()
    Image.fromarray(a, mode).save(b, "PNG", compress_level=3)
    return b.getvalue()


def pack(root, packs, name, videos):
    d = Path(packs) / name
    d.mkdir(parents=True, exist_ok=True)
    idx = {"set": name, "root": str(root), "w": W, "h": H, "ranges": [], "frames": [], "instances": []}
    off = [0, 0, 0]
    pos = tot = ign = 0
    with open(d / "x.bin", "wb") as fx, open(d / "y.bin", "wb") as fy, open(d / "inst.bin", "wb") as fi:
        for v in videos:
            ann = json.loads((root / "ann" / f"{v}.json").read_text())
            missing = [n for n in ann if not (root / "frames" / v / f"{n}.png").exists()]
            if missing:
                print(f"  skip {v}: {len(missing)} of {len(ann)} masked frames missing (rebuild it)")
                continue
            for n in sorted(ann):
                x = np.asarray(Image.open(root / "frames" / v / f"{n}.png").convert("RGB"))
                y, inst, insts = labels(ann[n])
                bs = [png_bytes(x, "RGB"), png_bytes(y, "L"), png_bytes(inst, "L")]
                k = len(idx["frames"])
                r = []
                for f, b, i in zip((fx, fy, fi), bs, range(3)):
                    f.write(b)
                    r += [off[i], len(b)]
                    off[i] += len(b)
                idx["ranges"].append(r)
                idx["frames"].append(f"{v}/{n}")
                for j, size, vis in insts:
                    idx["instances"].append([k, j, size, "real", vis])
                pos += int(((y >= 125) & (y <= 250)).sum())
                ign += int((y == 255).sum())
                tot += W * H
    idx["positive_frac"] = pos / max(tot, 1)
    idx["ignore_frac"] = ign / max(tot, 1)
    (d / "index.json").write_text(json.dumps(idx))
    print(f"{name}: {len(idx['frames'])} frames, {len(idx['instances'])} instances, positive {idx['positive_frac']:.2%}, ignored {idx['ignore_frac']:.2%}")


REGISTRY_HEADER = """\
# Registry of the hand-masked real ads: source video -> mask file (ann/<video>.json).
# Rebuild the training data from this file alone:
#   1. download each url into raw/<video>.mp4 with
#        yt-dlp -f "bv*[height<=720][ext=mp4]/b[height<=720]" -o "raw/<video>.%(ext)s" <url>
#   2. python -I ml/real_ads.py extract          (frames every 2 s + the last 3 s every 0.5 s, 640x360 letterboxed;
#                                                 frame tNNNN = time NNNN/10 s, the key used in ann/<video>.json)
#   3. scripts/real_ads_round.sh ROUND           (packs train / val by split, trains, appends rounds.tsv)
# split: val = data/real_ads/val_videos.txt. annotator: main = masked in the main session
# (main_masked.txt), subagent = masked by a delegated annotator following ANNOTATING.md.
# Regenerate: python -I ml/real_ads.py registry
"""
REGISTRY_COLS = ["video", "youtube_id", "url", "title", "duration_s", "split", "annotator", "frames", "negatives", "brand_shapes", "ignore_shapes", "ann"]


def registry(root):
    meta = {}
    for line in (root / "manifest.tsv").read_text().splitlines():
        f = line.split("\t")
        if len(f) == 4:  # first download, before the slug column
            f = ["nike"] + f
        if len(f) >= 5:
            meta[f[1]] = (f[2], f[3], f[4])
    val = set((root / "val_videos.txt").read_text().split())
    main_masked = set((root / "main_masked.txt").read_text().split())
    rows = []
    for p in sorted((root / "ann").glob("*.json")):
        v = p.stem
        yid = v[-11:]
        title, dur, url = meta.get(yid, ("", "", f"https://www.youtube.com/watch?v={yid}"))
        a = json.loads(p.read_text())
        nb = sum(len(e.get("brand", [])) for e in a.values())
        ni = sum(len(e.get("ignore", [])) for e in a.values())
        neg = sum(1 for e in a.values() if not e.get("brand"))
        rows.append([v, yid, url, title.replace("\t", " "), dur, "val" if v in val else "train",
                     "main" if v in main_masked else "subagent", len(a), neg, nb, ni, f"ann/{p.name}"])
    out = root / "registry.tsv"
    out.write_text(REGISTRY_HEADER + "\t".join(REGISTRY_COLS) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    missing = [r[0] for r in rows if not r[3]]
    print(f"{out}: {len(rows)} videos ({sum(r[5] == 'val' for r in rows)} val), {sum(r[7] for r in rows)} frames, "
          f"{sum(r[9] for r in rows)} brand shapes; {len(missing)} without manifest metadata {missing[:5]}")


YTDLP_FORMAT = "bv*[height<=720][ext=mp4]/b[height<=720]"


def fetch(root, slug, query, tag):
    """One new ad for `slug` from a YouTube search (archive.txt skips every video seen before),
    then its frames and contact sheet. Prints the video name."""
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    before = set(raw.glob("*.mp4"))
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "--download-archive", str(root / "archive.txt"),
                    "-f", YTDLP_FORMAT, "--match-filter", "duration<100 & duration>10", "--max-downloads", "1",
                    "-o", str(raw / f"{slug}__%(id)s.%(ext)s"),
                    "--print-to-file", f"{slug}\t%(id)s\t%(title)s\t%(duration)s\t%(webpage_url)s\t{tag}", str(root / "manifest.tsv"),
                    f"ytsearch8:{query}"], capture_output=True)
    new = sorted(set(raw.glob("*.mp4")) - before)
    if not new:
        sys.exit(f"no new video for {query!r}")
    extract(root, 2.0)
    for v in new:
        sheet(root, v.stem)


def rebuild(root, video):
    """Re-downloads a masked video and extracts only its masked frames (same format and frame
    rule as `extract`), then deletes the video. Skips videos whose frames are all present."""
    ann = json.loads((root / "ann" / f"{video}.json").read_text())
    out = root / "frames" / video
    todo = [n for n in sorted(ann) if not (out / f"{n}.png").exists()]
    if not todo:
        return "ok"
    raw = root / "raw" / f"{video}.mp4"
    if not raw.exists():
        raw.parent.mkdir(exist_ok=True)
        r = subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", YTDLP_FORMAT, "-o", str(raw),
                            f"https://www.youtube.com/watch?v={video[-11:]}"], capture_output=True, text=True)
        if not raw.exists():
            return f"download failed: {r.stderr.strip()[-120:]}"
    out.mkdir(parents=True, exist_ok=True)
    vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=area,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
    for n in todo:
        t = int(n[1:]) / 10
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(raw), "-frames:v", "1", "-vf", vf, "-y", str(out / f"{n}.png")])
    raw.unlink()
    miss = [n for n in todo if not (out / f"{n}.png").exists()]
    return f"rebuilt {len(todo) - len(miss)}" + (f", {len(miss)} frames failed" if miss else "")


def clean(root, video):
    """Deletes a video and everything derived from it; the mask (ann/<video>.json) stays."""
    import shutil
    for p in [root / "raw" / f"{video}.mp4", root / "frames" / video, root / "sheets" / f"{video}.png",
              *(root / "grids").glob(f"{video}__*"), *(root / "checks").glob(f"{video}*")]:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--packs", default="data/real_ads/packs")
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--crop", help="grid: x0,y0,x1,y1 sub-region (zoomed 4x)")
    a = ap.parse_args()
    root = Path(a.root)
    if a.cmd == "extract":
        extract(root, a.every)
    elif a.cmd == "sheet":
        for v in a.args or [p.name for p in sorted((root / "frames").iterdir())]:
            sheet(root, v)
    elif a.cmd == "grid":
        if a.crop:
            x0, y0, x1, y1 = map(int, a.crop.split(","))
            grid(root, a.args[0], a.args[1], 4, x0, y0, x1, y1)
        else:
            grid(root, a.args[0], a.args[1])
    elif a.cmd == "check":
        check(root, a.args[0], a.args[1] if len(a.args) > 1 else None)
    elif a.cmd == "pack":
        pack(root, a.packs, a.args[0], a.args[1:])
    elif a.cmd == "registry":
        registry(root)
    elif a.cmd == "fetch":
        fetch(root, a.args[0], a.args[1], a.args[2] if len(a.args) > 2 else "")
    elif a.cmd == "rebuild":
        for v in a.args:
            print(v, rebuild(root, v), flush=True)
    elif a.cmd == "clean":
        for v in a.args:
            clean(root, v)
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
