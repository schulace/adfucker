#!/usr/bin/env bash
# Fetch reference logos for every brand in data/brands.csv (PLAN Step 1b).
# Resumable (data/fetch_state/fetch_state.json + per-variant sha256 check). Log: logs/fetch_logos.log
# Usage: scripts/fetch_logos.sh [--foreground]
# Without --foreground it (re)starts itself in job window `fetch-logos-job` (scripts/_job.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs data/brands data/fetch_state

source scripts/_job.sh
[[ "${1:-}" == "--foreground" ]] || in_job_window fetch-logos-job "$@"

# Helper reads only untrusted API JSON; run isolated (-I). Network politeness lives in the helper (<=1 req/s, backoff, maxlag).
echo "=== fetch_logos start $(date -u +%FT%TZ) ===" >> logs/fetch_logos.log
"$PY" -I scripts/fetch_logos.py "$ROOT" 2>&1 | tee -a logs/fetch_logos.log
echo "=== fetch_logos end $(date -u +%FT%TZ) ===" >> logs/fetch_logos.log
