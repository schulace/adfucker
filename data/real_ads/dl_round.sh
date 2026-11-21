#!/bin/sh
# dl_round.sh ROUND "QUERY TEMPLATE with {b}" [PARALLEL]
# One new ad per brand in ml/brand_spend.tsv; archive.txt skips every video already downloaded.
# Files: raw/<slug>__<id>.mp4, manifest.tsv gets "<slug> <id> <title> <dur> <url> r<ROUND>".
cd "$(dirname "$0")"
R=$1; T=$2; P=${3:-4}
tail -n +2 ../../ml/brand_spend.tsv | cut -f1 | sort -u > .brands_r$R
one() {
  slug=$1
  b=$(echo "$slug" | sed -e 's/-s$/s/' -e 's/-and-/ and /' -e 's/-/ /g')
  case $slug in at-and-t) b="AT&T";; p-and-g) b="Procter & Gamble";; hellmann-s) b="Hellmann's";; l-oreal) b="L'Oreal";; booking-com) b="Booking.com";; hotels-com) b="Hotels.com";; j-p-morgan) b="J.P. Morgan";; sam-s-club) b="Sam's Club";; mac) b="MAC Cosmetics";; sky) b="Sky TV";; galaxy) b="Samsung Galaxy";; ram) b="Ram Trucks";; abc) b="ABC network";; nbc) b="NBC";; mcdonald-s) b="McDonald's";; lay-s) b="Lay's";; esac
  q=$(echo "$T" | sed "s/{b}/$b/g")
  ( cd raw && yt-dlp -q --no-warnings --no-playlist --download-archive ../archive.txt -f "bv*[height<=720][ext=mp4]/b[height<=720]" \
      --match-filter "duration<100 & duration>10" --max-downloads 1 -o "${slug}__%(id)s.%(ext)s" \
      --print-to-file "${slug}	%(id)s	%(title)s	%(duration)s	%(webpage_url)s	r$R" ../manifest.tsv "ytsearch8:$q" >/dev/null 2>&1 )
}
i=0
while read s; do one "$s" & i=$((i+1)); [ $((i % P)) -eq 0 ] && wait; done < .brands_r$R
wait
echo "round $R done: $(ls raw/*.mp4 | wc -l) videos, $(du -sh raw | cut -f1)"
