"""Real-ad classifier crops at native resolution, with the hand masks carried to nearby frames by
optical flow (more real crops without more labelling).

Per masked ad (data/real_ads/ann/<video>.json), with up to --jobs downloads in flight:
  1. download it (yt-dlp, <= 720p, as ml/real_ads.py) into a temporary file;
  2. for each hand-masked frame tNNNN: decode a +-0.6 s window at native resolution and find the frame the
     annotation was made on (smallest difference to data/real_ads/frames/<video>/tNNNN.png, the 640x360
     letterboxed frame the shapes are drawn on);
  3. rasterise the shapes at native resolution (letterbox undone): instance map (brand shapes, ids in
     annotation order) and ignore map;
  4. carry the instance map step by step to the frames --step s apart, up to --reach steps each way:
     RAFT (torchvision raft_large) at 640 wide, forward and backward flow; a target pixel keeps the label it
     came from only if forward-backward consistent (|fwd(x + bwd(x)) + bwd(x)| < 1 px at 640 wide); a logo
     survives a step while >= 75 % of its carried pixels are consistent and its area stays within 0.6-1.6x
     of the hand-masked one; a step where under half the frame is consistent (a cut) ends the chain;
  5. crops (128 px, ml/real_ads_cls_export.py crop rule: square of 1.2x the longest side, edge replicated)
     at native resolution: every logo on the hand-masked frame and every carried logo; ignore shapes and
     --foot-per-frame background boxes on the hand-masked frame only;
  6. delete the video.
Splits as ml/real_ads_cls_export.py (by video). Output (--out, default data/real_ads/cls_export_flow):
crops.npy + meta.npz in the same format as the 640x360 export (so train_student.py --real reads it), plus
meta "offset" (steps from the hand-masked frame, 0 = hand-masked) and "scale" (native px per 640x360 px).
Shards per video under OUT/shards (resumable), merged sequentially at the end, then deleted.

Usage: python ml/real_ads_flow_export.py [--root data/real_ads] [--out DIR] [--jobs 3] [--reach 2]
           [--step 0.167] [--limit N]
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from dash import emit
from npy_writer import NpyWriter
from real_ads_cls_export import ALIASES, KIND_FOOT, KIND_IGN, KIND_POS, KIND_UNK, OUT, SPLITS, crop_at, crop_square, shape_box

W360, H360 = 640, 360
YTDLP_FORMAT = "bv*[height<=720][ext=mp4]/b[height<=720]"
FIELDS = {"kind": np.int8, "brand": np.int16, "split": np.int8, "video": np.int16, "frame": np.int16, "side": np.float32,
          "shape_px": np.float32, "slug": np.int16, "offset": np.int8, "scale": np.float32}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
                          "-of", "json", str(path)], capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    a, b = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(a) / float(b)


def decode_window(path, t0, dur, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-i", str(path), "-t", f"{dur:.3f}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw[:n * w * h * 3], np.uint8).reshape(n, h, w, 3)


def letterbox(w, h):
    """(scale, off_x, off_y) of the 640x360 letterboxed frame: native = (frame360 - off) / scale."""
    s = min(W360 / w, H360 / h)
    return s, (W360 - round(w * s)) // 2, (H360 - round(h * s)) // 2


def to_native(shape, s, ox, oy):
    if isinstance(shape[0], (int, float)):
        x0, y0, x1, y1 = shape
        return [(x0 - ox) / s, (y0 - oy) / s, (x1 - ox) / s, (y1 - oy) / s]
    return [[(x - ox) / s, (y - oy) / s] for x, y in shape]


def raster(shapes, w, h):
    """Instance map uint8 [h,w]: shape j (1-based) where drawn, later shapes over earlier ones."""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for j, sh in enumerate(shapes, start=1):
        if isinstance(sh[0], (int, float)):
            d.rectangle([sh[0], sh[1], sh[2] - 1, sh[3] - 1], fill=j)
        elif len(sh) >= 3:
            d.polygon([tuple(p) for p in sh], fill=j)
    return np.asarray(m)


class Flow:
    """RAFT (torchvision raft_large) on frame pairs at FLOW_W wide; flow returned at native resolution
    (native px)."""

    def __init__(self, dev):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.dev = dev
        self.model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()

    @torch.no_grad()
    def __call__(self, a, b, w, h):
        """flow from a to b ([N,h,w,3] uint8 numpy each) -> [N,2,h,w] (x, y) in native px."""
        fw = 640
        fh = int(round(h * fw / w / 8)) * 8
        def prep(x):
            t = torch.from_numpy(np.ascontiguousarray(x)).to(self.dev).permute(0, 3, 1, 2).float()
            t = F.interpolate(t, size=(fh, fw), mode="bilinear", align_corners=False, antialias=True)
            return t / 127.5 - 1
        fl = self.model(prep(a), prep(b), num_flow_updates=12)[-1]
        fl = F.interpolate(fl, size=(h, w), mode="bilinear", align_corners=False)
        fl[:, 0] *= w / fw
        fl[:, 1] *= h / fh
        return fl


def warp_ids(ids, bwd):
    """ids [h,w] (torch uint8) carried to the target frame: target(x) = ids(x + bwd(x)), nearest."""
    h, w = ids.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=bwd.device), torch.arange(w, device=bwd.device), indexing="ij")
    sx, sy = xs + bwd[0], ys + bwd[1]
    grid = torch.stack([(2 * sx + 1) / w - 1, (2 * sy + 1) / h - 1], -1)[None]
    return F.grid_sample(ids[None, None].float(), grid, mode="nearest", align_corners=False, padding_mode="zeros")[0, 0].round().to(torch.uint8)


def consistent(fwd, bwd, tol):
    """[h,w] bool: target pixels whose backward flow is undone by the forward flow at its source."""
    h, w = bwd.shape[1:]
    ys, xs = torch.meshgrid(torch.arange(h, device=bwd.device), torch.arange(w, device=bwd.device), indexing="ij")
    sx, sy = xs + bwd[0], ys + bwd[1]
    grid = torch.stack([(2 * sx + 1) / w - 1, (2 * sy + 1) / h - 1], -1)[None]
    f = F.grid_sample(fwd[None], grid, mode="bilinear", align_corners=False, padding_mode="border")[0]
    err = torch.sqrt((f[0] + bwd[0]) ** 2 + (f[1] + bwd[1]) ** 2)
    inb = (sx >= 0) & (sy >= 0) & (sx <= w - 1) & (sy <= h - 1)
    return (err < tol) & inb


def carry(flow, frames, anchor, ids0, step, reach, w, h, dev):
    """Instance maps of the frames anchor +- k*step (k = 1..reach) carried from ids0 on frames[anchor].
    -> {offset: ids (numpy uint8)} for the offsets reached, logos that failed dropped."""
    area0 = np.bincount(ids0.ravel(), minlength=256)
    out = {}
    tol = 1.0 * w / 640
    for sign in (1, -1):
        cur = torch.from_numpy(ids0).to(dev)
        alive = set(np.nonzero(area0[1:])[0] + 1)
        prev = anchor
        for k in range(1, reach + 1):
            nxt = anchor + sign * k * step
            if not alive or nxt < 0 or nxt >= len(frames):
                break
            fl = flow(np.stack([frames[prev], frames[nxt]]), np.stack([frames[nxt], frames[prev]]), w, h)
            fwd, bwd = fl[0], fl[1]
            ok = consistent(fwd, bwd, tol)
            if ok.float().mean().item() < 0.5:
                break  # a cut, or motion the flow cannot follow
            moved = warp_ids(cur, bwd)
            kept = torch.where(ok, moved, torch.zeros_like(moved))
            a_moved = torch.bincount(moved.flatten().long(), minlength=256).cpu().numpy()
            a_kept = torch.bincount(kept.flatten().long(), minlength=256).cpu().numpy()
            for j in list(alive):
                if a_moved[j] == 0 or a_kept[j] < 0.75 * a_moved[j] or not (0.6 <= a_kept[j] / max(area0[j], 1) <= 1.6):
                    alive.discard(j)
            keep = torch.zeros(256, dtype=torch.bool, device=dev)
            for j in alive:
                keep[j] = True
            cur = torch.where(keep[kept.long()], kept, torch.zeros_like(kept))
            if alive:
                out[sign * k] = cur.cpu().numpy()
            prev = nxt
    return out


def boxes_of(ids):
    """{id: (x0, y0, x1, y1, area)} of the instances in ids."""
    res = {}
    for j in np.unique(ids):
        if j == 0:
            continue
        ys, xs = np.nonzero(ids == j)
        res[int(j)] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, len(xs))
    return res


def process(video, raw, ann, ctx):
    """Crops of one video -> (crops uint8 [n,128,128,3], rows dict of lists)."""
    a = ctx["a"]
    w, h, fps = probe(raw)
    s, ox, oy = letterbox(w, h)
    step = max(1, round(a.step * fps))
    span = (a.reach * step + 2) / fps
    crops, rows = [], {k: [] for k in FIELDS}
    rng = np.random.default_rng(zlib.crc32(video.encode()))
    split = ctx["split"](video)
    vi = ctx["vi"]
    stats = ctx["stats"]

    def add(c, **kw):
        crops.append(c)
        for k in FIELDS:
            rows[k].append(kw[k])

    for fname, entry in sorted(ann.items()):
        t = int(fname[1:]) / 10
        ref_p = ctx["root"] / "frames" / video / f"{fname}.png"
        if not ref_p.exists():
            stats["no reference frame"] += 1
            continue
        frames = decode_window(raw, t - span, 2 * span, w, h)
        if len(frames) == 0:
            stats["decode failed"] += 1
            continue
        # the frame the annotation was made on: closest to the 640x360 reference (content region)
        ref = np.asarray(Image.open(ref_p).convert("RGB")).astype(np.float32)
        rw, rh = round(w * s), round(h * s)
        ref = ref[oy:oy + rh, ox:ox + rw]
        small = [np.asarray(Image.fromarray(f).resize((rw, rh), Image.BOX)).astype(np.float32) for f in frames]
        mad = [np.abs(x - ref).mean() for x in small]
        anchor = int(np.argmin(mad))
        if mad[anchor] > 12:
            stats["anchor not found"] += 1
            continue
        brands = entry.get("brand", [])
        names = entry.get("brand_names", [None] * len(brands))
        nat = [to_native(sh, s, ox, oy) for sh in brands]
        ids0 = raster(nat, w, h)
        frame0 = frames[anchor]
        maps = {0: ids0}
        if a.reach > 0 and ids0.any():
            maps.update(carry(ctx["flow"], frames, anchor, ids0, step, a.reach, w, h, ctx["dev"]))
        fi = int(fname[1:])
        for off, ids in maps.items():
            img = frames[anchor + off * step]
            for j, (x0, y0, x1, y1, area) in boxes_of(ids).items():
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                slug = names[j - 1] if j - 1 < len(names) else None
                b = ctx["bidx"].get(ALIASES.get(slug, slug), -1) if slug else -1
                if slug and slug not in ctx["sidx"]:
                    ctx["sidx"][slug] = len(ctx["slugs"])
                    ctx["slugs"].append(slug)
                c, side = crop_square(img, (x0, y0, x1, y1))
                add(c, kind=KIND_POS if b >= 0 else KIND_UNK, brand=b, split=split, video=vi, frame=fi, side=side, shape_px=area,
                    slug=ctx["sidx"].get(slug, -1), offset=off, scale=1 / s)
                stats[f"logo crops, offset {off:+d}"] += 1
        for sh in entry.get("ignore", []):
            x0, y0, x1, y1 = shape_box(to_native(sh, s, ox, oy))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            c, side = crop_square(frame0, (x0, y0, x1, y1))
            add(c, kind=KIND_IGN, brand=-1, split=split, video=vi, frame=fi, side=side, shape_px=0.0, slug=-1, offset=0, scale=1 / s)
        occ = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(occ)
        for sh in nat + [to_native(x, s, ox, oy) for x in entry.get("ignore", [])]:
            x0, y0, x1, y1 = shape_box(sh)
            m = 4 / s
            d.rectangle([x0 - m, y0 - m, x1 + m, y1 + m], fill=255)
        occ = np.asarray(occ) > 0
        for _ in range(a.foot_per_frame):
            for _try in range(20):
                side = float(rng.uniform(16, 160)) / s
                cx, cy = rng.uniform(side / 2, w - side / 2), rng.uniform(side / 2, h - side / 2)
                x0, y0 = int(cx - side / 2), int(cy - side / 2)
                if not occ[max(0, y0):y0 + int(side), max(0, x0):x0 + int(side)].any():
                    add(crop_at(frame0, cx, cy, side), kind=KIND_FOOT, brand=-1, split=split, video=vi, frame=fi, side=side,
                        shape_px=0.0, slug=-1, offset=0, scale=1 / s)
                    break
    return (np.stack(crops) if crops else np.zeros((0, OUT, OUT, 3), np.uint8)), rows


def download(video, tmp):
    dst = Path(tmp) / f"{video}.mp4"
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", YTDLP_FORMAT, "-o", str(dst),
                    f"https://www.youtube.com/watch?v={video[-11:]}"], capture_output=True, text=True)
    return dst if dst.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--head", default="data/models/stage2/head.json")
    ap.add_argument("--out", default="data/real_ads/cls_export_flow")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--reach", type=int, default=2, help="frames carried each way")
    ap.add_argument("--step", type=float, default=1 / 6, help="seconds between carried frames")
    ap.add_argument("--foot-per-frame", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N videos only (smoke test)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    brands = json.load(open(a.head))["brands"]
    val = set((root / "val_videos.txt").read_text().split())
    videos = sorted(p.stem for p in (root / "ann").glob("*.json"))
    if a.limit:
        videos = videos[:a.limit]
    dev = torch.device("cuda")
    slugs_path = out / "slugs.json"
    slugs = json.loads(slugs_path.read_text()) if slugs_path.exists() else []
    ctx = {"a": a, "root": root, "dev": dev, "flow": Flow(dev), "bidx": {b: i for i, b in enumerate(brands)},
           "slugs": slugs, "sidx": {s: i for i, s in enumerate(slugs)}, "stats": Counter(),
           "split": lambda v: 1 if v in val else (2 if zlib.crc32(v.encode()) % 10 == 0 else 0)}
    todo = [(i, v) for i, v in enumerate(videos) if not (shards / f"{v}.npz").exists()]
    log(f"{len(videos)} masked videos, {len(videos) - len(todo)} already done; {a.jobs} downloads in flight")
    tmp = tempfile.mkdtemp(prefix="flowexp_")
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        # at most jobs + 1 videos downloaded ahead of processing (the disk is small)
        pending = [(i, v, ex.submit(download, v, tmp)) for i, v in todo[:a.jobs + 1]]
        nxt = len(pending)
        n = -1
        while pending:
            i, v, fut = pending.pop(0)
            if nxt < len(todo):
                ni, nv = todo[nxt]
                pending.append((ni, nv, ex.submit(download, nv, tmp)))
                nxt += 1
            n += 1
            raw = fut.result()
            if raw is None:
                failed.append(v)
                continue
            ctx["vi"] = i
            try:
                crops, rows = process(v, raw, json.loads((root / "ann" / f"{v}.json").read_text()), ctx)
                np.savez(shards / f"{v}.npz.tmp.npz", crops=crops, **{k: np.asarray(x, FIELDS[k]) for k, x in rows.items()})
                os.replace(shards / f"{v}.npz.tmp.npz", shards / f"{v}.npz")
                slugs_path.write_text(json.dumps(ctx["slugs"]))
            except Exception as e:  # one bad video must not stop the export
                failed.append(v)
                log(f"{v}: {type(e).__name__}: {e}")
            finally:
                raw.unlink(missing_ok=True)
            emit(video=n + 1, video_total=len(todo), crops=sum(c for k, c in ctx["stats"].items() if k.startswith("logo crops")))
            if (n + 1) % 25 == 0:
                el = time.time() - t0
                log(f"{n + 1}/{len(todo)} videos, {el / (n + 1):.1f} s each, ETA {el / (n + 1) * (len(todo) - n - 1) / 60:.0f} min; "
                    + ", ".join(f"{k} {c}" for k, c in sorted(ctx["stats"].items())))
    shutil.rmtree(tmp, ignore_errors=True)
    (out / "failed.txt").write_text("\n".join(failed) + "\n")
    log(f"downloads/processing failed for {len(failed)} videos (failed.txt)")

    # merge the shards (sequential writes; see npy_writer.py)
    parts = [shards / f"{v}.npz" for v in videos if (shards / f"{v}.npz").exists()]
    n = 0
    for p in parts:
        with np.load(p) as z:
            n += len(z["kind"])
    rows = {k: [] for k in FIELDS}
    with NpyWriter(out / "crops.npy.tmp", (n, OUT, OUT, 3), np.uint8) as wr:
        for p in parts:
            with np.load(p) as z:  # closed again: Windows keeps open files locked
                if len(z["kind"]):
                    wr.write(z["crops"])
                for k in FIELDS:
                    rows[k].append(z[k])
    os.replace(out / "crops.npy.tmp", out / "crops.npy")
    meta = {k: np.concatenate(v).astype(FIELDS[k]) for k, v in rows.items()}
    names = json.dumps({"brands": brands, "videos": videos, "slugs": ctx["slugs"], "splits": SPLITS,
                        "kinds": {"pos": KIND_POS, "unk": KIND_UNK, "foot": KIND_FOOT, "ign": KIND_IGN}, "aliases": ALIASES})
    np.savez(out / "meta.npz", names=np.array(names), **meta)
    k, off, sp = meta["kind"], meta["offset"], meta["split"]
    summary = {"crops": int(n), "videos": len(parts), "failed": len(failed),
               "by_kind": {name: int((k == v).sum()) for name, v in (("pos", KIND_POS), ("unk", KIND_UNK), ("foot", KIND_FOOT), ("ign", KIND_IGN))},
               "logo_crops_by_offset": {int(o): int(((off == o) & ((k == KIND_POS) | (k == KIND_UNK))).sum()) for o in np.unique(off)},
               "by_split": {SPLITS[s]: int((sp == s).sum()) for s in range(3)}, "stats": dict(ctx["stats"])}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary))
    shutil.rmtree(shards)


if __name__ == "__main__":
    main()
