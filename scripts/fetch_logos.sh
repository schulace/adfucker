#!/usr/bin/env bash
# Fetch reference logos for every brand in data/brands.csv (PLAN Step 1b).
# Resumable (data/fetch_state/fetch_state.json + per-variant sha256 check). Log: logs/fetch_logos.log
# Usage: scripts/fetch_logos.sh [--foreground]
# Without --foreground it (re)starts itself inside tmux session `brandmask`, window `fetch-logos`.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs data/brands data/fetch_state

if [[ "${1:-}" != "--foreground" ]]; then
  command -v tmux >/dev/null || { echo "tmux not found" >&2; exit 1; }
  tmux has-session -t brandmask 2>/dev/null || tmux new-session -d -s brandmask -n main
  if tmux list-windows -t brandmask -F '#W' | grep -qx fetch-logos; then
    echo "window brandmask:fetch-logos already exists (attach: tmux attach -t brandmask)"; exit 0
  fi
  tmux new-window -t brandmask -n fetch-logos "bash '$ROOT/scripts/fetch_logos.sh' --foreground; echo 'finished; press enter'; read"
  echo "started in tmux brandmask:fetch-logos; tail -f $ROOT/logs/fetch_logos.log"
  exit 0
fi

# Helper reads only untrusted API JSON; run isolated (-I). Network politeness lives in the helper (<=1 req/s, backoff, maxlag).
echo "=== fetch_logos start $(date -u +%FT%TZ) ===" >> logs/fetch_logos.log
python3 -I scripts/fetch_logos.py "$ROOT" 2>&1 | tee -a logs/fetch_logos.log
echo "=== fetch_logos end $(date -u +%FT%TZ) ===" >> logs/fetch_logos.log
