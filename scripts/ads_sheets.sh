#!/usr/bin/env bash
# Contact sheets for hand-labelling ad clips: 2 fps, 6x8 tiles (24 s per sheet), each tile stamped
# with its time; plus shot cuts (ffmpeg scdet) that ml/ads_segments.py snaps span boundaries to.
# Skips clips that already have sheets. Git Bash on Windows (called by ads_fetch.sh).
#
#   scripts/ads_sheets.sh [ID...]     (default: every videos/*.mp4)
#
# Writes $ADS/sheets/<id>_<n>.jpg and $ADS/cuts/<id>.txt (one cut time in seconds per line).
set -euo pipefail
source "$(dirname "$0")/_ads.sh"
ads_mount
FONT="C\:/Windows/Fonts/consolab.ttf"
mkdir -p "$ADS/sheets" "$ADS/cuts"
ids=("$@")
[ ${#ids[@]} -gt 0 ] || mapfile -t ids < <(ls "$ADS/videos" | sed -n 's/\.mp4$//p')
n=0
for id in "${ids[@]}"; do
    v=$(w "$ADS/videos/$id.mp4")
    [ -f "$ADS/videos/$id.mp4" ] || { echo "missing $id.mp4"; continue; }
    if ! ls "$ADS/sheets/${id}_"*.jpg >/dev/null 2>&1; then
        tmp=$(mktemp -d)
        ffmpeg -nostdin -loglevel error -i "$v" -vf "fps=2,scale=320:-2,\
drawtext=fontfile='$FONT':text='%{pts\:hms}':x=4:y=4:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.7,\
tile=6x8:padding=4:margin=4:color=gray" -q:v 4 "$(w "$tmp")\\%02d.jpg"
        for f in "$tmp"/*.jpg; do mv "$f" "$ADS/sheets/${id}_$(basename "$f")"; done
        rmdir "$tmp"
    fi
    if [ ! -f "$ADS/cuts/$id.txt" ]; then
        ffmpeg -nostdin -hide_banner -i "$v" -vf "scale=320:-2,scdet=threshold=12" -an -f null - 2>&1 |
            tr -d '\r' | sed -n 's/.*lavfi\.scd\.time: *\([0-9.]*\).*/\1/p' > "$ADS/cuts/$id.txt.tmp"
        mv "$ADS/cuts/$id.txt.tmp" "$ADS/cuts/$id.txt"
    fi
    n=$((n + 1))
    echo "[$n/${#ids[@]}] $id: $(ls "$ADS/sheets/${id}_"*.jpg | wc -l) sheets, $(wc -l < "$ADS/cuts/$id.txt") cuts"
done
