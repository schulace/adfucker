"""End-to-end score of run2 against the hand masks of held-out real ads: what the masked video actually shows,
tracking, flow lock and hulls included (the per-frame evaluation of ml/train_joint.py cannot see those).

For each held-out video (data/heldout_videos/<video>.mp4) run2 wrote <run>/<video>/masks/NNNNNN.png (native
resolution) and detections.jsonl. For each hand-masked frame tNNNN (data/real_ads/ann/<video>.json):
  * the video frame it was made on: the 640x360 letterboxed decode (same rule as ml/real_ads.py) of the frames
    around t, matched against data/real_ads/frames/<video>/tNNNN.png (smallest mean abs difference);
  * run2's mask of that frame, letterboxed to 640x360 (nearest), against the hand labels (real_ads.labels):
    - masked: a hand-masked logo (>= 16 px at 640x360) with >= 50 % of its pixels under the mask;
    - small: logos under 80 px at 2560 wide (sqrt(area) x 4 < 80);
    - right brand: for logos of a classifier brand, a masked detection record of that frame whose box covers
      the logo's centre carries that brand;
    - false masks: 8-connected mask components with < 10 % of their pixels on hand-masked logos and not mostly
      in an ignore area, per frame; and the masked share of the frame off the logos (logos grown by 4 px and
      ignore areas excluded).

Usage: python ml/run2_e2e_eval.py --run DIR [--videos data/heldout_videos] [--root data/real_ads] [--out F.json]
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from dash import emit
from real_ads import H, W, labels as frame_labels
from real_ads_cls_export import ALIASES

WINDOW = 8  # frames searched each side of round(t * fps) for the annotated frame


def probe(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
                          "-of", "json", str(p)], capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    a, b = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(a) / float(b)


def letterbox(w, h):
    s = min(W / w, H / h)
    rw, rh = round(w * s), round(h * s)
    return s, (W - rw) // 2, (H - rh) // 2, rw, rh


def frames_640(video, needed):
    """{frame index: 640x360 letterboxed RGB} for the indices in `needed` (one sequential decode)."""
    vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=area,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
    last = max(needed) if needed else -1
    # -frames:v: ffmpeg stops after the last needed frame itself (closing the pipe early made it log broken pipes)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf, "-frames:v", str(last + 1),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out, i, n = {}, 0, W * H * 3
    while i <= last:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        if i in needed:
            out[i] = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        i += 1
    p.stdout.close()
    p.wait()
    return out


def mask_640(path, w, h):
    """run2's native-resolution mask letterboxed to 640x360 (bool)."""
    m = Image.open(path).convert("L")
    s, ox, oy, rw, rh = letterbox(w, h)
    small = np.asarray(m.resize((rw, rh), Image.NEAREST)) > 127
    out = np.zeros((H, W), bool)
    out[oy:oy + rh, ox:ox + rw] = small
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--videos", default="data/heldout_videos", type=Path)
    ap.add_argument("--root", default="data/real_ads", type=Path)
    ap.add_argument("--head", default=str(Path(__file__).resolve().parent.parent / "data/models/stage2/head.json"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    brands = set(json.load(open(a.head))["brands"])
    st = {"frames": 0, "logos": 0, "masked": 0, "small": 0, "small_masked": 0, "brand_logos": 0, "brand_ok": 0,
          "false_masks": 0, "false_area": 0.0, "masked_area": 0.0, "videos": 0, "unmatched_frames": 0}
    for vdir in sorted(d for d in a.run.iterdir() if (d / "masks").is_dir()):
        video = vdir.name
        vf = a.videos / f"{video}.mp4"
        annf = a.root / "ann" / f"{video}.json"
        if not vf.exists() or not annf.exists():
            continue
        ann = json.loads(annf.read_text())
        w, h, fps = probe(vf)
        s, ox, oy, rw, rh = letterbox(w, h)
        guess = {n: round(int(n[1:]) / 10 * fps) for n in ann}
        needed = {i for g in guess.values() for i in range(max(0, g - WINDOW), g + WINDOW + 1)}
        dec = frames_640(vf, needed)
        recs = {}
        for line in open(vdir / "detections.jsonl"):
            r = json.loads(line)
            if r["action"] == "mask" and r.get("bbox"):
                recs.setdefault(r["frame"], []).append(r)
        st["videos"] += 1
        for name, entry in sorted(ann.items()):
            ref_p = a.root / "frames" / video / f"{name}.png"
            if not ref_p.exists():
                continue
            ref = np.asarray(Image.open(ref_p).convert("RGB")).astype(np.int16)
            cands = [(np.abs(dec[i].astype(np.int16) - ref).mean(), i) for i in range(max(0, guess[name] - WINDOW), guess[name] + WINDOW + 1) if i in dec]
            if not cands or min(cands)[0] > 12:
                st["unmatched_frames"] += 1
                continue
            idx = min(cands)[1]
            mp = vdir / "masks" / f"{idx:06d}.png"
            if not mp.exists():
                st["unmatched_frames"] += 1
                continue
            m = mask_640(mp, w, h)
            y, inst, _ = frame_labels(entry)
            st["frames"] += 1
            st["masked_area"] += m.mean()
            logo = y == 250
            grown = ndimage.binary_dilation(logo, iterations=4) | (y == 255)
            st["false_area"] += (m & ~grown).mean()
            lab, n = ndimage.label(m, structure=np.ones((3, 3)))
            for k in range(1, n + 1):
                c = lab == k
                if (c & logo).sum() < 0.1 * c.sum() and ((y[c] == 255).sum() <= 0.5 * c.sum()):
                    st["false_masks"] += 1
            names = entry.get("brand_names", [None] * len(entry.get("brand", [])))
            area = np.bincount(inst.ravel(), minlength=256)
            for j in np.nonzero(area[1:])[0] + 1:
                if area[j] < 16:
                    continue
                st["logos"] += 1
                small = math.sqrt(area[j]) * 4 < 80
                st["small"] += small
                hit = (m & (inst == j)).sum() >= 0.5 * area[j]
                st["masked"] += hit
                st["small_masked"] += small and hit
                slug = names[j - 1] if j - 1 < len(names) else None
                b = ALIASES.get(slug, slug) if slug else None
                if b in brands:
                    st["brand_logos"] += 1
                    ys, xs = np.nonzero(inst == j)
                    cx, cy = (xs.mean() - ox) / s, (ys.mean() - oy) / s  # logo centre in native px
                    ok = any(r["brand"] == b and r["bbox"][0] <= cx <= r["bbox"][2] and r["bbox"][1] <= cy <= r["bbox"][3]
                             for r in recs.get(idx, []))
                    st["brand_ok"] += ok
        emit(video=st["videos"], frames=st["frames"], masked=st["masked"] / max(st["logos"], 1))
    F, L = max(st["frames"], 1), max(st["logos"], 1)
    res = {"videos": st["videos"], "frames": st["frames"], "unmatched_frames": st["unmatched_frames"], "logos": st["logos"],
           "masked": st["masked"] / L, "small_masked": st["small_masked"] / max(st["small"], 1),
           "brand_ok": st["brand_ok"] / max(st["brand_logos"], 1), "false_masks_per_frame": st["false_masks"] / F,
           "false_area_pct": 100 * st["false_area"] / F, "masked_area_pct": 100 * st["masked_area"] / F}
    emit(**{k: v for k, v in res.items()})
    out = a.out or a.run / "e2e.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
