"""Copy of a crop pack (ml/cls_pack.py) at a smaller crop size, for student training.

train_student.py area-downscales every pack crop to --store px (default 80) once, into a
GPU-resident store, and never reads the packs again; a pack written at that size is copied into
the store as is. Same arithmetic as train_student.build_store (float in [0, 1], area resample,
x255, round, clamp, uint8), so the store's bytes are the same as from the 128 px pack (on the
same device). The 128 px pack stays the source for teacher training (input 112).

Usage: python pack_resize.py SRC_PACK_DIR DST_PACK_DIR [--size 80] [--device cuda]
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--size", type=int, default=80)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=4096)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    crops = np.load(src / "crops.npy", mmap_mode="r")
    n, h, w, c = crops.shape
    assert h == w and c == 3 and a.size <= h, crops.shape
    part = dst.with_name(dst.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    out = np.lib.format.open_memmap(part / "crops.npy", mode="w+", dtype=np.uint8, shape=(n, a.size, a.size, 3))
    dev = torch.device(a.device)
    t0 = time.time()
    for i in range(0, n, a.chunk):
        x = torch.from_numpy(np.ascontiguousarray(crops[i:i + a.chunk])).to(dev)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        if a.size != h:
            x = F.interpolate(x, size=(a.size, a.size), mode="area")
        y = (x * 255).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        out[i:i + len(y)] = y.cpu().numpy()
        if (i // a.chunk) % 20 == 0:
            log(f"  {i + len(y)}/{n}")
    out.flush()
    del out
    shutil.copy2(src / "meta.npz", part / "meta.npz")
    shutil.rmtree(dst, ignore_errors=True)
    part.rename(dst)
    log(f"{src} -> {dst}: {n} crops at {a.size} px ({(dst / 'crops.npy').stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
