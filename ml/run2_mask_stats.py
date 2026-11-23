"""Masking statistics of run2 outputs (no ground truth needed): per run dir, mask records per frame, masked
tracks, the mean share of the frame that is masked (from masks/*.png; blob size), and the top labels.

Usage: python ml/run2_mask_stats.py NAME=RUN_DIR [NAME=RUN_DIR ...] [--md OUT.md]
"""
import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from dash import emit


def area(p):
    return float((np.asarray(Image.open(p).convert("L")) > 127).mean())


def stats(d):
    frames, masked, tracks, labels = set(), 0, set(), collections.Counter()
    for line in open(d / "detections.jsonl"):
        r = json.loads(line)
        frames.add(r["frame"])
        if r["action"] == "mask":
            masked += 1
            tracks.add(r["track_id"])
            labels[r["brand"]] += 1
    masks = sorted((d / "masks").glob("*.png"))
    with ThreadPoolExecutor(8) as ex:
        areas = list(ex.map(area, masks))
    n = max(len(masks), max(frames) + 1 if frames else 1)
    return {"frames": n, "masks_per_frame": masked / n, "masked_tracks": len(tracks),
            "masked_area_pct": 100 * float(np.mean(areas)) if areas else 0.0,
            "frames_with_mask_pct": 100 * float(np.mean([a > 0 for a in areas])) if areas else 0.0,
            "top": labels.most_common(4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    rows = ["| run | masks/frame | masked tracks | masked area (% of frame) | frames with a mask | top labels |",
            "|---|---|---|---|---|---|"]
    for spec in a.runs:
        name, d = spec.split("=", 1)
        s = stats(Path(d))
        emit(run=name, masks_per_frame=s["masks_per_frame"], masked_tracks=s["masked_tracks"], masked_area_pct=s["masked_area_pct"])
        top = ", ".join(f"{k} {v}" for k, v in s["top"])
        rows.append(f"| {name} | {s['masks_per_frame']:.2f} | {s['masked_tracks']} | {s['masked_area_pct']:.1f}% | {s['frames_with_mask_pct']:.0f}% | {top} |")
    text = "\n".join(rows)
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
