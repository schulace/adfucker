"""Downloads the held-out real ads (the segmenter's real_val_abl: val_videos.txt + every video with
crc32(name) % 10 == 0; neither the segmenter nor the classifiers trained on them) as whole videos, for scoring
run2 end to end against their hand masks (ml/run2_e2e_eval.py).

Output data/heldout_videos/<video>.mp4 (<= 720p, video only, kept). Resumable. Progress as key=value records.

Usage: python ml/real_ads_heldout_videos.py [--root data/real_ads] [--out data/heldout_videos] [--jobs 3]
"""
import argparse
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dash import emit

YTDLP_FORMAT = "bv*[height<=720][ext=mp4]/b[height<=720]"


def heldout(root):
    val = set((root / "val_videos.txt").read_text().split())
    vids = sorted(p.stem for p in (root / "ann").glob("*.json"))
    return [v for v in vids if v in val or zlib.crc32(v.encode()) % 10 == 0]


def fetch(v, out):
    dst = out / f"{v}.mp4"
    if dst.exists():
        return v, True
    tmp = out / f"{v}.part.mp4"
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", YTDLP_FORMAT, "-o", str(tmp),
                    f"https://www.youtube.com/watch?v={v[-11:]}"], capture_output=True, text=True)
    if tmp.exists():
        tmp.replace(dst)
        return v, True
    return v, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--out", default="data/heldout_videos")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = heldout(root)
    print(f"[{time.strftime('%H:%M:%S')}] {len(vids)} held-out videos", flush=True)
    ok = failed = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, (v, good) in enumerate(ex.map(lambda v: fetch(v, out), vids), start=1):
            ok += good
            failed += not good
            emit(video=n, video_total=len(vids), ok=ok, failed=failed)
    print(f"[{time.strftime('%H:%M:%S')}] done: {ok} videos, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
