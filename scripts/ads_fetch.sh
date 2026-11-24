#!/usr/bin/env bash
# Download single TV/online ads from YouTube onto the NAS, one search per brand in data/brands.csv,
# then make the contact sheets for hand-labelling (scripts/ads_sheets.sh). Git Bash on Windows;
# runs in tab "ads" of the brandmask Windows Terminal window, log logs/ads.log.
# Rerunning resumes (picked.tsv + yt-dlp download archive + existing sheets are kept).
#
#   scripts/ads_fetch.sh [PER_BRAND=1]
#
# Layout under $ADS (X: = SSHFS-Win mount of shoeless@192.168.1.14:/home/adfucker-ads):
#   candidates/<rank>.tsv   raw search results per brand (id, duration, channel, title)
#   picked.tsv              chosen clips: id  rank  brand  duration_s  channel  title  url
#   videos/<id>.mp4         downloads (<=1080p, H.264 preferred)
#   archive.txt             yt-dlp download archive
set -euo pipefail
source "$(dirname "$0")/_ads.sh"
in_job_window ads "$@"
exec > >(tee -a "$LOG") 2>&1
PER_BRAND=${1:-1}
ads_mount
mkdir -p "$ADS/candidates" "$ADS/videos"
[ -f "$ADS/picked.tsv" ] || printf 'id\trank\tbrand\tduration_s\tchannel\ttitle\turl\n' > "$ADS/picked.tsv"

# rank<TAB>first brand name (text before " (" / " |") per company
brands() {
    "$PY" - "$(w "$BM_ROOT/data/brands.csv")" <<'EOF'
import csv, re, sys
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    b = re.split(r"\s*[(|]", r["brands"])[0].strip() or r["company"]
    print(f'{r["rank"]}\t{b}')
EOF
}

log "search"
while IFS=$'\t' read -r rank brand; do
    brand=${brand%$'\r'}
    if grep -q -P "^[^\t]+\t$rank\t" "$ADS/picked.tsv"; then continue; fi
    cand="$ADS/candidates/$rank.tsv"
    if [ ! -s "$cand" ]; then
        yt-dlp --flat-playlist --sleep-requests 1 \
            --print "%(id)s	%(duration)s	%(channel)s	%(title)s" \
            "ytsearch12:$brand commercial ad" 2>/dev/null | tr -d '\r' > "$cand.tmp" || true
        mv "$cand.tmp" "$cand"
    fi
    # single ads only: 10-120 s, no compilations / reviews / reactions / parodies
    awk -F'\t' -v n="$PER_BRAND" -v rank="$rank" -v brand="$brand" '
        BEGIN { IGNORECASE = 1 }
        $2 ~ /^[0-9.]+$/ && $2 >= 10 && $2 <= 120 &&
        $4 !~ /(compilation|all .*commercials|top [0-9]+|best .*commercials|[0-9]+ (funny|best)|react|review|parody|spoof|banned|funniest|every )/ {
            if (k++ < n) printf "%s\t%s\t%s\t%d\t%s\t%s\thttps://www.youtube.com/watch?v=%s\n",
                $1, rank, brand, $2, $3, $4, $1 }' "$cand" >> "$ADS/picked.tsv"
    got=$(grep -c -P "^[^\t]+\t$rank\t" "$ADS/picked.tsv" || true)
    printf '%3s %-28s %s picked\n' "$rank" "$brand" "$got"
done < <(brands)

log "download: $(($(wc -l < "$ADS/picked.tsv") - 1)) clips"
mkdir -p "$TEMP/ads_dl"
tail -n +2 "$ADS/picked.tsv" | cut -f7 > "$TEMP/ads_urls.txt"
# --ignore-errors: a removed/blocked video must not stop the rest; yt-dlp then exits 1
yt-dlp -a "$(w "$TEMP/ads_urls.txt")" \
    --download-archive "$(w "$ADS/archive.txt")" --no-overwrites --ignore-errors \
    -f 'bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]' \
    --merge-output-format mp4 --sleep-requests 1 --sleep-interval 2 --max-sleep-interval 5 \
    -P "$(w "$ADS/videos")" -P "temp:$(w "$TEMP/ads_dl")" -o '%(id)s.%(ext)s' --no-progress || true
log "downloaded: $(ls "$ADS/videos" | grep -c '\.mp4$') videos"

bash "$BM_ROOT/scripts/ads_sheets.sh"
log "done"
