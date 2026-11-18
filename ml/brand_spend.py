"""Maps each library brand to its advertiser in data/brands.csv and splits the company's ad
spend equally among its library brands. Writes ml/brand_spend.tsv (brand, company, spend_usd,
share), share = spend / total over all library brands.

Usage: python3 ml/brand_spend.py [--library data/library_bench] [--csv data/brands.csv] [--out ml/brand_spend.tsv]
Stdlib only (runs with WSL python3).
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

# Library slug -> brands.csv brand name, for names the slug rule cannot reach.
# Empty as of 2026-11-17: accents (NFKD), apostrophes ("McDonald's" -> mcdonald-s), "+" -> plus
# and "A/B/C" alias splitting reach all 133 library brands.
MANUAL: dict = {}


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.replace("+", " plus").replace("&", " and ")
    s = s.lower().replace("’", "'")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def slug_variants(name: str):
    """Slug of the full name plus forms without a trailing qualifier or 'and'."""
    out = {slug(name), slug(name.replace("&", "")), slug(name.replace("'", ""))}
    for part in re.split(r"\s*/\s*", name):
        out.add(slug(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="data/library_bench")
    ap.add_argument("--csv", default="data/brands.csv")
    ap.add_argument("--out", default="ml/brand_spend.tsv")
    a = ap.parse_args()

    variants = json.load(open(Path(a.library) / "library.json"))["variants"]
    lib_brands = sorted({v.split("/")[0] for v in variants})

    by_slug = {}  # slug -> (company, spend)
    by_name = {}
    for row in csv.DictReader(open(a.csv, newline="", encoding="utf-8")):
        spend = float(row["ad_spend_usd"])
        for item in row["brands"].split("|"):
            name = item.split("(")[0].strip()
            if not name:
                continue
            by_name[name] = (row["company"], spend)
            for s in slug_variants(name):
                by_slug.setdefault(s, (row["company"], spend))

    mapping = {}
    missing = []
    for b in lib_brands:
        if b in MANUAL and MANUAL[b] in by_name:
            mapping[b] = by_name[MANUAL[b]]
        elif b in by_slug:
            mapping[b] = by_slug[b]
        else:
            missing.append(b)
    if missing:
        names = sorted(by_name)
        for m in missing:
            near = [n for n in names if m.split("-")[0] in slug(n)]
            print(f"unmapped: {m}  candidates: {near[:6]}", file=sys.stderr)
        sys.exit(1)

    per_company = defaultdict(list)
    for b, (c, _) in mapping.items():
        per_company[c].append(b)
    spend = {b: s / len(per_company[c]) for b, (c, s) in mapping.items()}
    total = sum(spend.values())
    with open(a.out, "w", newline="") as f:
        f.write("brand\tcompany\tspend_usd\tshare\n")
        for b in lib_brands:
            f.write(f"{b}\t{mapping[b][0]}\t{spend[b]:.0f}\t{spend[b] / total:.6g}\n")
    print(f"{len(lib_brands)} brands mapped to {len(per_company)} companies -> {a.out}")


if __name__ == "__main__":
    main()
