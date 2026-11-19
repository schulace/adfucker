"""Movie lists for streamed synth backgrounds (brandmask synth --movies) from a Plex server.

Lists the server's movie libraries, keeps SDR movies at >= --min-width (HDR / Dolby Vision would
need tone mapping), drops --exclude-genres (default Animation: not real-world texture), picks
--max movies (seeded), splits them by title hash into train / test lists, and detects letterbox
bars with ffmpeg cropdetect at three points per movie (only a few seconds are read each).

Output TSV (crates/synth/src/movie.rs): name, source URL (no token), duration_s, crop W:H:X:Y.
The token comes from BRANDMASK_PLEX_TOKEN or ~/.config/brandmask/plex_token and is never written
or printed.

With --path-map SERVER_PREFIX=LOCAL_PREFIX the source is the movie's file under a local mount
(e.g. sshfs of the NAS share: /volume1/media/Plex/Movies=$HOME/mnt/plex) instead of the Plex
part URL: Plex's HTTP server refuses concurrent range requests (5xx, ~2.9 s per fetch), the
sshfs mount serves them in parallel (~0.5 s).

Usage: python3 ml/plex_movies.py --server http://192.168.1.14:32400 --out data/footage
           [--max 60] [--test-frac 0.2] [--min-width 1280] [--exclude-genres Animation] [--seed 1]
           [--path-map /volume1/media/Plex/Movies=$HOME/mnt/plex]
"""
import argparse
import hashlib
import os
import random
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HDR_TRC = {"smpte2084", "arib-std-b67"}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def token():
    t = os.environ.get("BRANDMASK_PLEX_TOKEN", "").strip()
    if not t:
        p = Path.home() / ".config/brandmask/plex_token"
        if p.exists():
            t = p.read_text().strip()
    if not t:
        sys.exit("no Plex token: set BRANDMASK_PLEX_TOKEN or write ~/.config/brandmask/plex_token")
    return t


def with_token(url, tok):
    return url + ("&" if "?" in url else "?") + "X-Plex-Token=" + urllib.parse.quote(tok)


def get(server, path, tok):
    req = urllib.request.Request(with_token(server + path, tok), headers={"Accept": "application/xml"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return ET.fromstring(r.read())


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def is_hdr(server, rating_key, tok):
    meta = get(server, f"/library/metadata/{rating_key}", tok)
    for st in meta.iter("Stream"):
        if st.get("streamType") == "1":
            if st.get("colorTrc", "") in HDR_TRC or st.get("DOVIPresent") == "1":
                return True
    return False


def cropdetect(url, duration_s, width, height):
    """Largest picture area cropdetect reports at 25 / 50 / 75 % (None: no bars); raises when
    nothing decodes (the movie is skipped)."""
    best = None
    for f in (0.25, 0.5, 0.75):
        cmd = ["ffmpeg", "-v", "info", "-nostdin", "-rw_timeout", "60000000", "-ss", f"{duration_s * f:.1f}", "-i", url,
               "-an", "-sn", "-dn", "-frames:v", "24", "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", r.stderr)
        if not found:
            continue
        w, h, x, y = map(int, found[-1])
        if best is None or w * h > best[0] * best[1]:
            best = (w, h, x, y)
    if best is None:
        # Not one frame decoded at any of the three points (missing file, 404, broken stream).
        raise RuntimeError("unreadable")
    w, h, x, y = best
    # Near-full frame (or a dark scene that cropdetect over-crops): no crop.
    if (w >= width - 8 and h >= height - 8) or w < width * 0.6 or h < height * 0.4:
        return None
    return f"{w}:{h}:{x}:{y}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--min-width", type=int, default=1280)
    ap.add_argument("--exclude-genres", default="Animation")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--path-map", default="", help="SERVER_PREFIX=LOCAL_PREFIX: sources are local files")
    a = ap.parse_args()
    pmap = tuple(a.path_map.split("=", 1)) if a.path_map else None
    tok = token()
    server = a.server.rstrip("/")
    excl = {g.strip().lower() for g in a.exclude_genres.split(",") if g.strip()}
    cands = []
    for d in get(server, "/library/sections", tok).iter("Directory"):
        if d.get("type") != "movie":
            continue
        items = get(server, f"/library/sections/{d.get('key')}/all?type=1", tok)
        n_lib = 0
        for v in items.iter("Video"):
            n_lib += 1
            genres = {g.get("tag", "").lower() for g in v.iter("Genre")}
            if genres & excl:
                continue
            media = v.find("Media")
            part = media.find("Part") if media is not None else None
            if media is None or part is None or not part.get("key"):
                continue
            w, h = int(media.get("width", 0)), int(media.get("height", 0))
            dur = int(v.get("duration", media.get("duration", 0)) or 0) / 1000.0
            if w < a.min_width or dur < 600:
                continue
            name = slug(f"{v.get('title', 'untitled')} {v.get('year', '')}")
            source = server + part.get("key")
            if pmap:
                fp = part.get("file", "")
                if not fp.startswith(pmap[0]):
                    continue
                source = pmap[1] + fp[len(pmap[0]):]
                if not os.path.exists(source):
                    continue
            cands.append(dict(name=name, key=v.get("ratingKey"), source=source, duration=dur, w=w, h=h))
        log(f"library {d.get('title')!r}: {n_lib} movies")
    log(f"{len(cands)} candidates (>= {a.min_width} px wide, >= 10 min, genres not in {sorted(excl)})")
    random.Random(a.seed).shuffle(cands)
    picked = []
    for c in cands:
        if len(picked) >= a.max:
            break
        try:
            if is_hdr(server, c["key"], tok):
                continue
            src = c["source"] if pmap else with_token(c["source"], tok)
            c["crop"] = cropdetect(src, c["duration"], c["w"], c["h"])
        except Exception as e:  # noqa: BLE001 - one bad item should not stop the list
            log(f"  skip {c['name']}: {type(e).__name__}")
            continue
        picked.append(c)
        log(f"  {len(picked):3d} {c['name']} {c['w']}x{c['h']} {c['duration'] / 60:.0f} min crop {c['crop'] or '-'}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = {"train": [], "test": []}
    for c in picked:
        hsh = int(hashlib.sha1(c["name"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split["test" if hsh < a.test_frac else "train"].append(c)
    for k, rows in split.items():
        p = out / f"movies_{k}.tsv"
        with open(p, "w") as f:
            f.write("# name\tsource\tduration_s\tcrop (ml/plex_movies.py; token not stored)\n")
            for c in rows:
                f.write(f"{c['name']}\t{c['source']}\t{c['duration']:.1f}\t{c['crop'] or ''}\n")
        log(f"{p}: {len(rows)} movies")


if __name__ == "__main__":
    main()
