"""Self-test of the stage-2 storage rules (run in the uv environment (scripts/py): python ml/test_cls_storage.py).

- cls_pack.py --base extends a pack with new sets' shards (set indices and names preserved,
  rendered views re-indexed after all sets), and --delete-sources / --delete-base remove the
  duplicates only after the new pack is complete.
- cls_data.prune_clip deletes a clip's image dirs only when its shard checks out.
Uses a throw-away directory with a few tiny fake shards.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cls_common import FIELDS  # noqa: E402
from cls_data import prune_clip  # noqa: E402


def fake_shard(path, n, marker):
    """n rows; every crop is filled with `marker` + row index so rows can be traced."""
    crops = np.zeros((n, 128, 128, 3), np.uint8)
    for i in range(n):
        crops[i] = (marker + i) % 256
    cols = {k: np.full(n, 0, np.float32 if k in ("vis", "occ", "side") else np.int16) for k in FIELDS}
    cols["kind"] = np.zeros(n, np.int8)
    np.savez(path, crops=crops, **cols)


def pack(cache, out, sets, refs=(), extra=()):
    cmd = [sys.executable, str(HERE / "cls_pack.py"), "--cache", str(cache), "--out", str(out), "--sets", *sets]
    if refs:
        cmd += ["--refs", *map(str, refs)]
    subprocess.run(cmd + list(extra), check=True)


def main():
    with tempfile.TemporaryDirectory() as t:
        cache = Path(t)
        for s, clips in (("a", 2), ("b", 1), ("c", 2)):
            (cache / s).mkdir()
            for i in range(clips):
                fake_shard(cache / s / f"clip_{i:04d}.npz", 3, marker=10 * ord(s) + 3 * i)
        refs = cache / "refs.npz"
        np.savez(refs, crops=np.full((4, 128, 128, 3), 7, np.uint8), variant=np.arange(4, dtype=np.int16))

        pack(cache, cache / "packs" / "p1", ["a", "b"], refs=[refs])
        p1 = np.load(cache / "packs" / "p1" / "crops.npy")
        with np.load(cache / "packs" / "p1" / "meta.npz") as m1:
            assert len(p1) == 6 + 3 + 4, len(p1)
            assert list(m1["set"]) == [0] * 6 + [1] * 3 + [2] * 4, list(m1["set"])

        pack(cache, cache / "packs" / "p2", ["c"], extra=["--base", str(cache / "packs" / "p1"), "--delete-sources", "--delete-base"])
        p2 = np.load(cache / "packs" / "p2" / "crops.npy")
        with np.load(cache / "packs" / "p2" / "meta.npz") as m:
            m2 = {k: m[k] for k in m.files}
        names = json.loads(str(m2["names"]))
        assert len(p2) == 13 + 6, len(p2)
        assert np.array_equal(p2[:13], p1), "base rows must come first, unchanged"
        assert names == {"sets": ["a", "b", "c"], "refs": [str(refs)]}, names
        # a=0, b=1 kept; base views (were 2) now follow all three sets (3); c's rows are set 2.
        assert list(m2["set"]) == [0] * 6 + [1] * 3 + [3] * 4 + [2] * 6, list(m2["set"])
        assert p2[13, 0, 0, 0] == (10 * ord("c")) % 256
        assert not (cache / "c").exists(), "consumed shards of the new pack are deleted"
        assert not (cache / "packs" / "p1").exists(), "base pack deleted"
        assert (cache / "a").exists(), "shards not consumed by this pack stay"
        assert refs.exists(), "rendered views are never deleted"

        # prune_clip: deletes image dirs only when the shard matches.
        clip = cache / "synth" / "clip_0000"
        for sub in ("frames", "gt_sil", "gt_inst", "gt_rule"):
            (clip / sub).mkdir(parents=True)
            (clip / sub / "000000.png").write_bytes(b"x" * 100)
        (clip / "labels.jsonl").write_text("{}\n")
        assert prune_clip(clip, cache / "a" / "clip_0000.npz", nrows=99) == 0, "mismatched shard: keep frames"
        assert (clip / "frames").exists()
        assert prune_clip(clip, cache / "a" / "clip_0000.npz", nrows=3) == 400
        assert not (clip / "frames").exists() and (clip / "labels.jsonl").exists() and (clip / "PRUNED").exists()
    print("storage self-test: ok")


if __name__ == "__main__":
    main()
