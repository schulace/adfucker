"""Native-resolution copies of the hand-masked real-ad frames, for training the classifier on crops from
full-resolution frames (ml/train_joint.py --hr).

For every masked ad (data/real_ads/ann/<video>.json): download it (yt-dlp, <= 720p, as ml/real_ads.py), take
each annotated frame tNNNN with the same seek as ml/real_ads.py (`ffmpeg -ss t -i video -frames:v 1`, so it is
the same frame) letterboxed to 1280x720 by the same rule as the 640x360 frames (scale to fit, pad centred),
so every annotation coordinate maps exactly x2; write it as JPEG (quality 2, ~200 KB); delete the video.
Resumable: videos whose frames all exist are skipped. Up to --jobs downloads in flight, bounded so few videos
sit on disk.

Output data/real_ads/frames_hr/<video>/tNNNN.jpg. Prints progress as key=value records (video / video_total).

Usage: python ml/real_ads_hr_frames.py [--root data/real_ads] [--jobs 3] [--limit N]
"""
import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dash import emit

HR_W, HR_H = 1280, 720
YTDLP_FORMAT = "bv*[height<=720][ext=mp4]/b[height<=720]"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def todo_frames(root, video):
    ann = json.loads((root / "ann" / f"{video}.json").read_text())
    out = root / "frames_hr" / video
    return [n for n in sorted(ann) if not (out / f"{n}.jpg").exists()]


def download(video, tmp):
    dst = Path(tmp) / f"{video}.mp4"
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", YTDLP_FORMAT, "-o", str(dst),
                    f"https://www.youtube.com/watch?v={video[-11:]}"], capture_output=True, text=True)
    return dst if dst.exists() else None


def extract(root, video, raw, names):
    out = root / "frames_hr" / video
    out.mkdir(parents=True, exist_ok=True)
    vf = f"scale={HR_W}:{HR_H}:force_original_aspect_ratio=decrease:flags=area,pad={HR_W}:{HR_H}:(ow-iw)/2:(oh-ih)/2"
    ok = 0
    for n in names:
        t = int(n[1:]) / 10
        dst = out / f"{n}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(raw), "-frames:v", "1", "-vf", vf,
                        "-q:v", "2", "-y", str(dst)])
        ok += dst.exists()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real_ads")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    videos = sorted(p.stem for p in (root / "ann").glob("*.json"))
    if a.limit:
        videos = videos[:a.limit]
    todo = [(v, todo_frames(root, v)) for v in videos]
    todo = [(v, n) for v, n in todo if n]
    log(f"{len(videos)} masked videos, {len(videos) - len(todo)} complete; {sum(len(n) for _, n in todo)} frames to extract")
    tmp = tempfile.mkdtemp(prefix="hrframes_")
    failed, frames = [], 0
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        pending = [(v, n, ex.submit(download, v, tmp)) for v, n in todo[:a.jobs + 1]]
        nxt = len(pending)
        done = 0
        while pending:
            v, names, fut = pending.pop(0)
            if nxt < len(todo):
                nv, nn = todo[nxt]
                pending.append((nv, nn, ex.submit(download, nv, tmp)))
                nxt += 1
            raw = fut.result()
            if raw is None:
                failed.append(v)
            else:
                frames += extract(root, v, raw, names)
                raw.unlink(missing_ok=True)
            done += 1
            el = time.time() - t0
            emit(video=done, video_total=len(todo), frames=frames, failed=len(failed), s_per_video=el / done)
    (root / "frames_hr_failed.txt").write_text("\n".join(failed) + "\n")
    log(f"done: {frames} frames, {len(failed)} videos failed to download (frames_hr_failed.txt)")


if __name__ == "__main__":
    main()
