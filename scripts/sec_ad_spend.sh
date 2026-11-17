#!/usr/bin/env bash
# Pull SEC XBRL "frames" for advertising-expense concepts and rank US filers by value.
# Usage: scripts/sec_ad_spend.sh [out_dir]   (resumable: skips frames already downloaded)
set -euo pipefail
out="${1:-data/research/sec}"
mkdir -p "$out"
ua="brandmask-research/0.1"
concepts=(AdvertisingExpense MarketingAndAdvertisingExpense MarketingExpense AdvertisingCostsPolicyTextBlock)
periods=(CY2023 CY2024 CY2025)
for c in AdvertisingExpense MarketingAndAdvertisingExpense MarketingExpense; do
  for p in "${periods[@]}"; do
    f="$out/${c}_${p}.json"
    [[ -s "$f" ]] && continue
    code=$(curl -sS -A "$ua" -o "$f.tmp" -w '%{http_code}' \
      "https://data.sec.gov/api/xbrl/frames/us-gaap/$c/USD/$p.json")
    if [[ "$code" == 200 ]]; then mv "$f.tmp" "$f"; echo "got $c $p"; else rm -f "$f.tmp"; echo "skip $c $p ($code)"; fi
    sleep 0.3
  done
done
python3 -I - "$out" <<'PY'
import json, sys, glob, os
rows = {}
for f in glob.glob(os.path.join(sys.argv[1], "*.json")):
    d = json.load(open(f))
    concept, period = os.path.basename(f)[:-5].rsplit("_", 1)
    for r in d["data"]:
        key = (r["cik"], concept)
        if key not in rows or period > rows[key][0]:
            rows[key] = (period, r["val"], r["entityName"], r["accn"], r["end"])
best = {}
for (cik, concept), (period, val, name, accn, end) in rows.items():
    if cik not in best or val > best[cik][1]:
        best[cik] = (concept, val, name, period, accn, end)
with open(os.path.join(sys.argv[1], "ranked.tsv"), "w") as o:
    for cik, (concept, val, name, period, accn, end) in sorted(best.items(), key=lambda kv: -kv[1][1]):
        o.write(f"{cik}\t{name}\t{val}\t{concept}\t{period}\t{end}\t{accn}\n")
PY
echo "wrote $out/ranked.tsv"
