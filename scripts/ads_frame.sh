#!/usr/bin/env bash
# Full-resolution frame(s) of an ad clip, for checking small logos the contact sheets can't resolve.
#   scripts/ads_frame.sh ID OUT_DIR T [T...]      -> OUT_DIR/<id>_<t>.jpg  (Git Bash on Windows)
set -euo pipefail
source "$(dirname "$0")/_ads.sh"
ads_mount
id=$1 out=$2; shift 2
mkdir -p "$out"
for t in "$@"; do
    ffmpeg -nostdin -loglevel error -y -ss "$t" -i "$(w "$ADS/videos/$id.mp4")" -frames:v 1 -q:v 3 "$(w "$out")\\${id}_$t.jpg"
    w "$out/${id}_$t.jpg"
done
