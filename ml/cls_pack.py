"""Packs stage-2 training crops into one .npy array (read memory-mapped by the trainer), so that training sets larger than
host RAM (the distillation round: ~300k crops, ~15 GB at 128 px) need not be loaded at once.

Input: the per-clip shards of ml/cls_data.py (<cache>/<set>/clip_*.npz) and optionally rendered
template views (ml/cls_refs.py output, an npz or a directory with crops.npy + variant.npy; added as
clean positives, set index = len(sets) + i, clip = -1).
Output directory:
  crops.npy  uint8 [N,128,128,3]   (np.load(..., mmap_mode="r"))
  meta.npz   the shard fields (cls_common.FIELDS; fields a shard or base pack predates get
             cls_common.FIELD_DEFAULTS) + set (int8) + clip (int16) + src (int8: 0 synth crop,
             1 rendered view) + names of the sets / refs files (json string). Stage-1 segment crops
             (brandmask seg-crops) are synth crops with source = 1.
crops.npy is written sequentially with plain file writes (ml/npy_writer.py, fsync every 256 MB),
never through a writable memory map: flushing a 6 GB memmap crashed Windows. Peak RAM: one shard
or one 8192-row slice of rendered views (plus the views of an .npz refs file, ~1.5 GB for 40 views).
Writes into a temporary directory and renames at the end (a finished pack is never partial).

Storage: the pack is meant to be the ONE copy of the training crops. --base PACK starts the new pack
from an existing pack's rows (its sets keep their indices; its rendered views follow the new sets),
so a bigger pack can be built from the previous pack plus only the new sets' shards.
--delete-sources removes the per-set shard directories this pack consumed, and --delete-base the
base pack, once the new pack is complete (they would otherwise duplicate its crops).

Usage: python cls_pack.py --cache C --out C/packs/NAME --sets cls_train_fg_a ... [--refs F.npz ...]
           [--base C/packs/OLD] [--delete-sources] [--delete-base]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from cls_common import FIELD_DTYPES as DTYPES, FIELD_DEFAULTS, FIELDS, KIND_POS, field, log
from npy_writer import NpyWriter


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
    ap.add_argument("--base", default="", help="existing pack whose rows come first")
    ap.add_argument("--delete-sources", action="store_true", help="delete the consumed per-set shard dirs afterwards")
    ap.add_argument("--delete-base", action="store_true", help="delete the --base pack afterwards")
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out)
    if (out / "meta.npz").exists():
        log(f"have {out}")
        return
    base_crops, base_meta, base_names = None, None, {"sets": [], "refs": []}
    if a.base:
        with np.load(Path(a.base) / "meta.npz") as bm:  # closed: Windows can't delete open files
            base_meta = {k: bm[k] for k in bm.files if k != "names"}
            base_names = json.loads(str(bm["names"]))
        base_crops = np.load(Path(a.base) / "crops.npy", mmap_mode="r")  # read-only map: safe
        log(f"base {a.base}: {len(base_crops)} crops, sets {base_names['sets']}, refs {base_names['refs']}")
        dup = set(base_names["sets"]) & set(a.sets)
        if dup:
            raise SystemExit(f"sets {sorted(dup)} are already in the base pack")
    n_base = 0 if base_crops is None else len(base_crops)
    nb_sets = len(base_names["sets"])
    files = []
    for si, s in enumerate(a.sets):
        fs = sorted((cache / s).glob("clip_*.npz"))
        log(f"{s}: {len(fs)} shards")
        files += [(nb_sets + si, f) for f in fs]
    # Pass 1: sizes (np.load of an npz is lazy; the 'kind' member is tiny).
    def rows(f):
        with np.load(f) as z:
            return len(z["kind"])
    sizes = [rows(f) for _, f in files]
    ref_sizes = [len(np.load(Path(r) / "variant.npy") if Path(r).is_dir() else np.load(r)["variant"]) for r in a.refs]
    n = n_base + sum(sizes) + sum(ref_sizes)
    log(f"{n} crops ({n_base} from the base pack, {sum(sizes)} synth, {sum(ref_sizes)} rendered views), {n * 128 * 128 * 3 / 1e9:.2f} GB")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    crops = NpyWriter(tmp / "crops.npy", (n, 128, 128, 3), np.uint8)
    meta = {k: np.zeros(n, dt) for k, dt in DTYPES.items()}
    meta["set"] = np.zeros(n, np.int8)
    meta["clip"] = np.zeros(n, np.int16)
    meta["src"] = np.zeros(n, np.int8)
    o = 0
    all_sets = base_names["sets"] + list(a.sets)
    if n_base:
        for i in range(0, n_base, 8192):
            crops.write(base_crops[i:i + 8192])
        for key in list(DTYPES) + ["clip", "src"]:
            meta[key][:n_base] = field(base_meta, key, n_base) if key in FIELD_DEFAULTS else base_meta[key]
        # Base rendered views were indexed after the base sets; they now follow all sets.
        bset = base_meta["set"].astype(np.int16)
        meta["set"][:n_base] = np.where(bset >= nb_sets, bset + len(a.sets), bset).astype(np.int8)
        o = n_base
        log(f"  + {n_base} rows from the base pack")
    n_ref_base = len(base_names["refs"])
    for k, ((si, f), m) in enumerate(zip(files, sizes)):
        with np.load(f) as z:
            c = z["crops"]
            assert len(c) == m, (f, len(c), m)
            crops.write(c)
            for key in FIELDS:
                meta[key][o:o + m] = field(z, key, m)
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
        for key, v in FIELD_DEFAULTS.items():
            meta[key][o:o + m] = v
        meta["set"][o:o + m] = len(all_sets) + n_ref_base + ri
        meta["clip"][o:o + m] = -1
        meta["src"][o:o + m] = 1
        o += m
        log(f"  + {m} rendered views from {r}")
    assert o == n
    crops.close()
    del base_crops
    np.savez(tmp / "meta.npz", **meta, names=np.array(json.dumps({"sets": all_sets, "refs": base_names["refs"] + list(a.refs)})))
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    log(f"wrote {out}")
    # The finished pack holds every row: drop the duplicates it was built from.
    check = np.load(out / "crops.npy", mmap_mode="r")
    if len(check) != n:
        raise SystemExit(f"{out}: {len(check)} rows on disk, expected {n}; not deleting anything")
    del check
    if a.delete_sources:
        for s in a.sets:
            d = cache / s
            freed = sum(f.stat().st_size for f in d.glob("*") if f.is_file())
            shutil.rmtree(d)
            log(f"deleted shards {d} ({freed / 1e9:.2f} GB)")
    if a.delete_base and a.base and Path(a.base).resolve() != out.resolve():
        freed = sum(f.stat().st_size for f in Path(a.base).glob("*") if f.is_file())
        shutil.rmtree(a.base)
        log(f"deleted base pack {a.base} ({freed / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
