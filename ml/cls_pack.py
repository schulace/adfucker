"""Packs stage-2 training crops into one .npy array (read memory-mapped by the trainer), so that training sets larger than
host RAM (the distillation round: ~300k crops, ~15 GB at 128 px) need not be loaded at once.

Input: the per-clip shards of ml/cls_data.py (<cache>/<set>/clip_*.npz) and optionally rendered
template views (ml/cls_refs.py output, an npz or a directory with crops.npy + variant.npy; added as
clean positives, set index = len(sets) + i, clip = -1).
Output directory:
  crops.npy  uint8 [N,128,128,3]   (np.load(..., mmap_mode="r"))
  meta.npz   the shard fields (cls_common.FIELDS) + set (int8) + clip (int16) + src (int8:
             0 synth crop, 1 rendered view) + names of the sets / refs files (json string)
crops.npy is written sequentially with plain file writes (ml/npy_writer.py, fsync every 256 MB),
never through a writable memory map: flushing a 6 GB memmap crashed Windows. Peak RAM: one shard
or one 8192-row slice of rendered views (plus the views of an .npz refs file, ~1.5 GB for 40 views).
Writes into a temporary directory and renames at the end (a finished pack is never partial).

Usage: python cls_pack.py --cache C --out C/packs/NAME --sets cls_train_fg_a ... [--refs F.npz ...]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from cls_common import FIELDS, KIND_POS, log
from npy_writer import NpyWriter

DTYPES = {"kind": np.int8, "jit": np.int8, "variant": np.int16, "surface": np.int8, "vis": np.float32,
          "occ": np.float32, "side": np.float32, "frame": np.int16, "inst": np.int16, "font_split": np.int8,
          "bg": np.int8}


def load_refs(r):
    """(crops, variant) of a cls_refs.py output; the directory form is memory-mapped."""
    if Path(r).is_dir():
        return np.load(Path(r) / "crops.npy", mmap_mode="r"), np.load(Path(r) / "variant.npy")
    z = np.load(r)
    return z["crops"], z["variant"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--refs", nargs="*", default=[])
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out)
    if (out / "meta.npz").exists():
        log(f"have {out}")
        return
    files = []
    for si, s in enumerate(a.sets):
        fs = sorted((cache / s).glob("clip_*.npz"))
        log(f"{s}: {len(fs)} shards")
        files += [(si, f) for f in fs]
    # Pass 1: sizes (np.load of an npz is lazy; the 'kind' member is tiny).
    sizes = [len(np.load(f)["kind"]) for _, f in files]
    ref_sizes = [len(np.load(Path(r) / "variant.npy") if Path(r).is_dir() else np.load(r)["variant"]) for r in a.refs]
    n = sum(sizes) + sum(ref_sizes)
    log(f"{n} crops ({sum(sizes)} synth, {sum(ref_sizes)} rendered views), {n * 128 * 128 * 3 / 1e9:.2f} GB")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    crops = NpyWriter(tmp / "crops.npy", (n, 128, 128, 3), np.uint8)
    meta = {k: np.zeros(n, dt) for k, dt in DTYPES.items()}
    meta["set"] = np.zeros(n, np.int8)
    meta["clip"] = np.zeros(n, np.int16)
    meta["src"] = np.zeros(n, np.int8)
    o = 0
    for k, ((si, f), m) in enumerate(zip(files, sizes)):
        z = np.load(f)
        c = z["crops"]
        assert len(c) == m, (f, len(c), m)
        crops.write(c)
        for key in FIELDS:
            meta[key][o:o + m] = z[key]
        meta["set"][o:o + m] = si
        meta["clip"][o:o + m] = int(f.stem.split("_")[1])
        o += m
        if (k + 1) % 500 == 0:
            log(f"  {k + 1}/{len(files)} shards")
    for ri, r in enumerate(a.refs):
        rc, v = load_refs(r)
        m = len(v)
        for i in range(0, m, 8192):
            crops.write(rc[i:i + 8192])
        del rc
        meta["kind"][o:o + m] = KIND_POS
        meta["variant"][o:o + m] = v
        meta["surface"][o:o + m] = -1
        meta["font_split"][o:o + m] = -1
        meta["bg"][o:o + m] = -1
        meta["vis"][o:o + m] = 100.0
        meta["set"][o:o + m] = len(a.sets) + ri
        meta["clip"][o:o + m] = -1
        meta["src"][o:o + m] = 1
        o += m
        log(f"  + {m} rendered views from {r}")
    assert o == n
    crops.close()
    np.savez(tmp / "meta.npz", **meta, names=np.array(json.dumps({"sets": a.sets, "refs": a.refs})))
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
