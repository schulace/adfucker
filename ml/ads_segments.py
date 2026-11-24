"""Hand-labelled branding segments of YouTube ad clips (videos on the NAS, see scripts/ads_fetch.sh).

Per-clip label files <ads>/labels/<id>.tsv, one row per span, written by a person / agent reading
the contact sheets (scripts/ads_sheets.sh, 2 fps):

    start_s  end_s  label  brands  notes

  label   brand = a logo, wordmark or branded product/packaging is clearly visible somewhere in frame
          clean = nothing branded visible (no logo, wordmark, branded packaging, branded UI)
          maybe = possible branding too small / blurry / brief to call; excluded from training
  brands  ';'-separated brand names for `brand` rows (`unknown` if branded but unidentified), else '-'

Spans must tile the clip: first starts at 0, each starts where the previous ended, last ends at
the clip duration (within 0.5 s). `merge` snaps interior boundaries to the nearest shot cut
(<ads>/cuts/<id>.txt) within 0.3 s, validates, and writes <ads>/segments.tsv:

    id  start_s  end_s  label  brands  notes

Usage:
    python ads_segments.py merge [--ads DIR]       # labels/*.tsv -> segments.tsv (+ report)
    python ads_segments.py summary [--ads DIR]

Library use: load_segments(path) -> list[Segment]; frames_for(seg, fps) -> frame indices.
"""
import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

LABELS = ("brand", "clean", "maybe")
SNAP = 0.3
END_TOL = 0.5


@dataclass
class Segment:
    id: str
    start_s: float
    end_s: float
    label: str
    brands: list
    notes: str

    @property
    def dur(self):
        return self.end_s - self.start_s


def load_segments(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            b = [] if r["brands"] in ("", "-") else r["brands"].split(";")
            out.append(Segment(r["id"], float(r["start_s"]), float(r["end_s"]), r["label"], b, r["notes"]))
    return out


def frames_for(seg, fps, margin_s=0.25):
    """Frame indices inside the segment, `margin_s` away from both boundaries (labels are 0.5 s
    granular, so frames right at a boundary are unreliable)."""
    a, b = seg.start_s + margin_s, seg.end_s - margin_s
    if b <= a:
        return range(0)
    return range(int(-(-a * fps // 1)), int(b * fps) + 1)


def read_manifest(ads):
    with open(ads / "picked.tsv", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}


def duration(ads, vid):
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(ads / "videos" / f"{vid}.mp4")], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def read_label_file(p):
    rows = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#") or line.startswith("start_s"):
            continue
        c = line.split("\t")
        if len(c) < 3:
            raise ValueError(f"{p.name}:{i}: need start_s end_s label [brands] [notes]")
        c += ["-", ""][: max(0, 5 - len(c))]
        rows.append((float(c[0]), float(c[1]), c[2].strip(), c[3].strip() or "-", c[4].strip(), i))
    return rows


def snap(t, cuts):
    best = min(cuts, key=lambda c: abs(c - t), default=None)
    return round(best, 3) if best is not None and abs(best - t) <= SNAP else t


def merge(ads):
    errs, out = [], []
    for p in sorted((ads / "labels").glob("*.tsv")):
        vid = p.stem
        try:
            rows = read_label_file(p)
            dur = duration(ads, vid)
        except Exception as e:  # report and keep going
            errs.append(f"{vid}: {e}")
            continue
        cp = ads / "cuts" / f"{vid}.txt"
        cuts = [float(x) for x in cp.read_text().split()] if cp.exists() else []
        prev = 0.0
        for k, (a, b, lab, br, notes, ln) in enumerate(rows):
            where = f"{vid}:{ln}"
            if lab not in LABELS:
                errs.append(f"{where}: label {lab!r} not in {LABELS}")
            if lab == "brand" and br == "-":
                errs.append(f"{where}: brand row needs brands (or 'unknown')")
            if abs(a - prev) > 1e-6:
                errs.append(f"{where}: starts at {a}, previous span ended at {prev}")
            if b <= a:
                errs.append(f"{where}: empty span {a}-{b}")
            prev = b
            last = k == len(rows) - 1
            out.append([vid, 0.0 if k == 0 else None, dur if last else snap(b, cuts), lab, br, notes])
        if rows and abs(rows[-1][1] - dur) > END_TOL:
            errs.append(f"{vid}: last span ends at {rows[-1][1]}, clip is {dur:.2f} s")
    # starts follow the (snapped) previous end
    for i, r in enumerate(out):
        if r[1] is None:
            r[1] = out[i - 1][2]
    tmp = ads / "segments.tsv.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("id\tstart_s\tend_s\tlabel\tbrands\tnotes\n")
        for vid, a, b, lab, br, notes in out:
            f.write(f"{vid}\t{a:.3f}\t{b:.3f}\t{lab}\t{br}\t{notes}\n")
    os.replace(tmp, ads / "segments.tsv")
    for e in errs:
        print("ERROR", e, file=sys.stderr)
    summary(ads)
    return not errs


def summary(ads):
    segs = load_segments(ads / "segments.tsv")
    clips = sorted({s.id for s in segs})
    tot = {l: sum(s.dur for s in segs if s.label == l) for l in LABELS}
    n = {l: sum(1 for s in segs if s.label == l) for l in LABELS}
    all_s = sum(tot.values()) or 1
    print(f"{len(clips)} clips, {len(segs)} spans, {all_s / 60:.1f} min")
    for l in LABELS:
        print(f"  {l:5s} {n[l]:5d} spans {tot[l]:8.1f} s ({100 * tot[l] / all_s:4.1f}%)")
    brands = {}
    for s in segs:
        for b in s.brands:
            brands[b] = brands.get(b, 0) + s.dur
    top = sorted(brands.items(), key=lambda kv: -kv[1])[:15]
    print("  top brands (s):", ", ".join(f"{b} {t:.0f}" for b, t in top))
    no_clean = [c for c in clips if not any(s.id == c and s.label == "clean" for s in segs)]
    print(f"  clips with no clean span: {len(no_clean)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("merge", "summary"))
    ap.add_argument("--ads", default=os.environ.get("ADS_DIR", "X:/"),
                    help="NAS ad dir (X: = SSHFS-Win mount, scripts/_ads.sh)")
    a = ap.parse_args()
    ads = Path(a.ads)
    if a.cmd == "merge":
        sys.exit(0 if merge(ads) else 1)
    summary(ads)


if __name__ == "__main__":
    main()
