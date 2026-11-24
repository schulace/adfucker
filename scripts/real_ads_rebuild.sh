#!/usr/bin/env bash
# Re-downloads every hand-masked real ad and extracts only its masked frames (ml/real_ads.py
# rebuild: download, extract, delete the video), JOBS at a time (network-bound; frames are small).
# Resumable: videos whose masked frames all exist are skipped. Failures (removed / 403 videos) are
# listed in data/real_ads/rebuild_failed.txt.
# Usage: scripts/real_ads_rebuild.sh [JOBS]   (default 3) -> data/real_ads/frames/<video>/tNNNN.png
# Window brandmask:ads-rebuild, log logs/ads-rebuild.log.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
in_job_window ads-rebuild "$@"
jobs=${1:-3}
videos=$(ls data/real_ads/ann | sed 's/\.json$//')
n=$(echo "$videos" | wc -l)
log "rebuilding $n videos, $jobs at a time; C: $(c_free_gb) GB free"
export PYTHONUNBUFFERED=1
echo "$videos" | xargs -P "$jobs" -I{} "$PY" ml/real_ads.py rebuild {} 2>&1 | tr -d '\r' | tee -a "$LOG" | awk '{n++; if (n % 50 == 0) printf "[%d done]\n", n}'
grep -E "download failed|frames failed" "$LOG" | sort -u > data/real_ads/rebuild_failed.txt || true
log "failed: $(wc -l < data/real_ads/rebuild_failed.txt) (data/real_ads/rebuild_failed.txt); frames: $(find data/real_ads/frames -name 't*.png' | wc -l); C: $(c_free_gb) GB free"
log "done"
