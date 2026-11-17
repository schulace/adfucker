#!/usr/bin/env bash
# Fetches permissively licensed background footage from Wikimedia Commons for `brandmask synth`
# (training data for the branding-region proposal model, and realistic eval backgrounds).
#
# Only nature categories (forests, clouds, water, mountains): real footage of streets or shops
# contains real, unlabelled logos, which would teach the proposal model to ignore branding.
# Licences accepted: CC0, public domain, CC BY, CC BY-SA (internal use; recorded per clip).
#
#   data/footage/raw/<slug>.<ext>          downloaded video
#   data/footage/frames/<slug>/NNNNNN.png  decoded frames (evenly spread over the clip)
#   data/footage/SOURCES.tsv               slug, title, page URL, licence, artist
#
# Resumable: a clip with frames/<slug>/DONE is skipped. Runs in tmux window "footage".
# Usage: scripts/fetch_test_footage.sh [--per-category N] [--max-clips N] [--frames N] [--size WxH]
# Log: logs/footage.log
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_tmux.sh
in_tmux_window footage "$@"

per_cat=8; max_clips=48; frames=24; size=1280x720
while [[ $# -gt 0 ]]; do
    case "$1" in
        --per-category) per_cat="$2"; shift 2 ;;
        --max-clips) max_clips="$2"; shift 2 ;;
        --frames) frames="$2"; shift 2 ;;
        --size) size="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
w="${size%x*}"; h="${size#*x}"

UA="brandmask-footage-fetch/0.1 (internal research)"
API="https://commons.wikimedia.org/w/api.php"
categories=(
    "Videos_of_forests" "Videos_of_clouds" "Time-lapse_videos_of_clouds" "Videos_of_waterfalls"
    "Videos_of_rivers" "Videos_of_mountains" "Videos_of_lakes" "Videos_of_snow" "Videos_of_beaches"
)
root=data/footage
mkdir -p "$root/raw" "$root/frames"
[[ -f "$root/SOURCES.tsv" ]] || printf 'slug\ttitle\turl\tlicence\tartist\n' > "$root/SOURCES.tsv"

# Download with pacing: upload.wikimedia.org answers 429 + Retry-After when hit too fast.
download() {
    local url="$1" dst="$2" code wait
    for attempt in 1 2 3 4; do
        code=$(curl -sL -A "$UA" -D "$dst.hdr" -o "$dst.part" -w '%{http_code}' "$url" || echo 000)
        if [[ "$code" == 200 ]]; then
            mv "$dst.part" "$dst"; rm -f "$dst.hdr"; sleep 3; return 0
        fi
        wait=$(grep -i '^retry-after:' "$dst.hdr" 2>/dev/null | tail -n 1 | tr -dc '0-9')
        wait=${wait:-60}
        log "  HTTP $code, waiting ${wait}s (attempt $attempt)"
        rm -f "$dst.part"; sleep "$wait"
    done
    rm -f "$dst.hdr"
    return 1
}

# One TSV row per acceptable video in a category: title, url, licence, artist, duration.
list_category() {
    local cat="$1"
    curl -sf -A "$UA" "$API?action=query&format=json&generator=categorymembers&gcmtype=file&gcmlimit=200&gcmtitle=Category:$cat&prop=imageinfo&iiprop=url|size|mime|extmetadata&iiextmetadatafilter=LicenseShortName|Artist" \
        | jq -r '.query.pages // {} | .[] | .imageinfo[0] as $i
            | select(($i.mime == "video/webm" or $i.mime == "application/ogg") and $i.width >= 1280 and $i.width > $i.height
                     and $i.size <= 200000000 and ($i.duration // 0) >= 8)
            | ($i.extmetadata.LicenseShortName.value // "") as $lic
            | select($lic | test("^(CC0|Public domain|CC BY(-SA)? [0-9.]+)"))
            | [.title, $i.url, $lic, (($i.extmetadata.Artist.value // "") | gsub("<[^>]*>"; "") | gsub("[\t\n]"; " ")), ($i.duration | tostring)] | @tsv' \
        | sort
}

log "footage: ${#categories[@]} categories, <= $per_cat per category, <= $max_clips clips, $frames frames at ${w}x${h}"
total=0
for cat in "${categories[@]}"; do
    n=0
    while IFS=$'\t' read -r title url lic artist dur; do
        (( n >= per_cat || total >= max_clips )) && break
        slug="$(echo "${title#File:}" | sed 's/\.[^.]*$//' | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]\+/-/g; s/^-//; s/-$//' | cut -c1-60)"
        out="$root/frames/$slug"
        if [[ -e "$out/DONE" ]]; then
            n=$((n + 1)); total=$((total + 1))
            continue
        fi
        path="${url%%\?*}"; ext="${path##*.}"; raw="$root/raw/$slug.$ext"  # extension without the query string
        log "[$((total + 1))] $cat: $title ($lic)"
        if [[ ! -s "$raw" ]]; then
            download "$url" "$raw" || { log "  download failed"; continue; }
        fi
        mkdir -p "$out"
        # Evenly spread frames, cover-resized to WxH.
        fps=$(awk -v f="$frames" -v d="$dur" 'BEGIN { printf "%.5f", f / d }')
        if ffmpeg -nostdin -loglevel error -y -i "$raw" -vf "fps=$fps,scale=$w:$h:force_original_aspect_ratio=increase,crop=$w:$h" -frames:v "$frames" "$out/%06d.png"; then
            grep -q "^$slug	" "$root/SOURCES.tsv" || printf '%s\t%s\t%s\t%s\t%s\n' "$slug" "$title" "https://commons.wikimedia.org/wiki/${title// /_}" "$lic" "$artist" >> "$root/SOURCES.tsv"
            touch "$out/DONE"
            n=$((n + 1)); total=$((total + 1))
            log "  $(ls "$out" | grep -c png) frames"
        else
            log "  decode failed"; rm -rf "$out"
        fi
    done < <(list_category "$cat")
done
log "done: $(ls -d "$root"/frames/*/DONE 2>/dev/null | wc -l) clips in $root/frames (sources: $root/SOURCES.tsv)"
