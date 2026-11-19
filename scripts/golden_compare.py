"""Compare two scripts/golden.sh recordings: images pixel by pixel, JSON / JSONL record by record
(timing fields ignored). Prints one line per output folder and every differing file (up to a
limit); exit code 0 only if everything matches.

Usage: python scripts/golden_compare.py data/runs/golden-A data/runs/golden-B [--tolerance N] [--show 20]
  --tolerance N: image channel differences up to N (0-255) count as equal (default 0: exact).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE = {".png", ".jpg"}
TIMING_FILES = {"timing.json"}
# keys whose values are wall-clock measurements, not outputs
TIMING_KEYS = {"ms", "total_ms", "per_frame_ms", "stages", "elapsed_ms", "load_ms", "time", "timestamp"}


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in TIMING_KEYS}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def load_json(p: Path):
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        return [strip(json.loads(line)) for line in text.splitlines() if line.strip()]
    return strip(json.loads(text))


def compare_image(a: Path, b: Path, tol: int):
    x = np.asarray(Image.open(a))
    y = np.asarray(Image.open(b))
    if x.shape != y.shape:
        return f"shape {x.shape} vs {y.shape}"
    d = np.abs(x.astype(np.int16) - y.astype(np.int16))
    if d.max() <= tol:
        return None
    px = d.reshape(d.shape[0], d.shape[1], -1).max(axis=2) > tol
    return f"{int(px.sum())} px differ (max diff {int(d.max())})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--tolerance", type=int, default=0)
    ap.add_argument("--show", type=int, default=20)
    args = ap.parse_args()
    ok = True
    for top in sorted(p for p in args.a.iterdir() if p.is_dir()):
        files = sorted(f for f in top.rglob("*") if f.is_file())
        same = diff = missing = 0
        shown = 0
        for f in files:
            rel = f.relative_to(args.a)
            g = args.b / rel
            if f.name in TIMING_FILES or f.suffix in {".log", ".md", ".html"}:
                continue
            if not g.exists():
                missing += 1
                problem = "missing"
            elif f.suffix in IMAGE:
                problem = compare_image(f, g, args.tolerance)
            elif f.suffix in {".json", ".jsonl"}:
                problem = None if load_json(f) == load_json(g) else "content differs"
            else:
                problem = None if f.read_bytes() == g.read_bytes() else "bytes differ"
            if problem is None:
                same += 1
            else:
                diff += problem != "missing"
                ok = False
                if shown < args.show:
                    print(f"  {rel}: {problem}")
                    shown += 1
        status = "OK" if diff == 0 and missing == 0 else "DIFF"
        print(f"{status:4} {top.name}: {same} identical, {diff} differ, {missing} missing")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
