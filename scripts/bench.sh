#!/usr/bin/env bash
# The benchmark run before every commit: the extension in Chrome (only the browser's speed
# counts), rebuilt from this code, end to end and stage by stage, at 720p / 1080p and frame-time
# targets 16 / 33 ms (scripts/ext_test.sh perf; the stage times are the engine's own in-page
# timer). Writes <out>/{perf.json,chrome_adapter.json,summary.txt} and prints the summary, the
# block that goes into the commit message.
# Usage: scripts/bench.sh [out dir]   (default data/runs/bench/<short sha>[-dirty]-<time>)
set -euo pipefail
cd "$(dirname "$0")/.."
rev=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crates extension scripts || echo -dirty)
out=${1:-data/runs/bench/$rev-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
echo "bench: $out"
bash scripts/build_web.sh > "$out/build.log" 2>&1 || { tail -20 "$out/build.log"; exit 1; }
bash scripts/ext_test.sh perf > "$out/browser.log" 2>&1 || { tail -20 "$out/browser.log"; exit 1; }
cp extension/test/out/perf.json "$out/perf.json"
cp extension/test/out/chrome_adapter.json "$out/chrome_adapter.json"
bun run scripts/bench_summary.ts "$out" | tee "$out/summary.txt"
