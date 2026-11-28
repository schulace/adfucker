#!/usr/bin/env bash
# The scene-cut detector's per-step output (crates/track/src/bin/cut_probe.rs) for every video of a
# directory, plus ffmpeg's scene score per frame (the labels scripts/scenecut_calib.ts compares against).
# usage: scripts/scenecut_probe.sh <videos dir> <out dir>      (GPU: run it under claudash relay lock gpu0)
set -euo pipefail
cd "$(dirname "$0")/.."
vids=$1; out=$2; mkdir -p "$out"
cargo build --release -p brandmask-track --bin cut_probe
for f in "$vids"/*.mp4; do
  s=$(basename "$f" .mp4)
  [[ -f $vids/$s.scene ]] || ffmpeg -hide_banner -nostats -i "$f" -vf "scale=320:-2,select='gte(scene,0)',metadata=print:file=-" -an -f null - 2>/dev/null \
    | grep -o "scene_score=[0-9.]*" | sed 's/scene_score=//' > "$vids/$s.scene"
  ffmpeg -hide_banner -loglevel error -i "$f" -vf scale=640:360,format=gray -f rawvideo - | target/release/cut_probe.exe 640 360 "$out/$s.raw" > "$out/$s.txt"
  echo "probed $s"
done
echo "now: bun run scripts/scenecut_calib.ts $out $vids"
