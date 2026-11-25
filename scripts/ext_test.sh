#!/usr/bin/env bash
# Tests of the browser extension (extension/test/run.mjs: Puppeteer on the installed Chrome with the
# unpacked extension), every one under the GPU lock (with_gpu_lock: claudash lease on gpu0).
#   scripts/ext_test.sh media              test videos and parity frames from the held-out clips (no GPU)
#   scripts/ext_test.sh parity [CLIP...]   native run2 on the parity PNG frames (flags from
#                                          extension/models/config.json), then the browser engine on the same frames
#   scripts/ext_test.sh browser            local page: overlay, geometry, stacking, DRM, cross-origin, off
#   scripts/ext_test.sh nowebgpu           Chrome without a GPU: the popup refuses with a reason
#   scripts/ext_test.sh flow               optical flow self-test on WebGPU
#   scripts/ext_test.sh youtube [URL]      the same on a YouTube watch page
#   scripts/ext_test.sh perf               ms/frame and dropped frames at 720p / 1080p, targets 16 / 33 ms
#   scripts/ext_test.sh memory [MINUTES]   memory over a long run (default 10)
#   scripts/ext_test.sh demo [URL] [SECS]  screen recording with masking on (default: YouTube, 30 s)
#   scripts/ext_test.sh all                parity, browser, youtube, perf, memory
# Needs: scripts/package_extension.sh run once (extension/pkg), bun, extension/test/node_modules
# (cd extension/test && bun install). Results: extension/test/out/.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
MAIN=${BM_MAIN:-$BM_ROOT}
[[ -d $MAIN/data/heldout_videos ]] || MAIN=$(cd "$BM_ROOT/../../.." && pwd)
T=extension/test
BIN=${BIN:-target/release/brandmask.exe}
PARITY_CLIPS=(colgate-palmolive__UkUuaB5L7oU mattel__Ju2LGiIxYGA stuttgart__OcgCY45LthE)
YT=${YT:-https://www.youtube.com/watch?v=1VM2eLhvsSM}

# native run2 flags from config.json: every key with a flag of the same name (not the fixed settings)
native_flags() {
    bun -e '
        const c = JSON.parse(require("fs").readFileSync("extension/models/config.json", "utf8"));
        const fixed = new Set(["match_iou", "max_missing", "margin_frac", "seg_min_area_px"]);
        const out = [];
        for (const [k, v] of Object.entries(c)) {
            if (k.startsWith("_") || fixed.has(k) || v === null) continue;
            out.push("--" + k.replace(/_/g, "-"), String(v));
        }
        console.log(out.join("\n"));'
}

cmd=${1:-all}
shift || true
case $cmd in
media)
    H=$MAIN/data/heldout_videos
    mkdir -p $T/media
    ffmpeg -v error -y -i "$H/chevrolet__7WiYGojQHWA.mp4" -an -vf scale=1280:720 -r 30 -c:v libx264 -pix_fmt yuv420p -crf 18 $T/media/test720.mp4
    ffmpeg -v error -y -i "$H/chevrolet__7WiYGojQHWA.mp4" -an -vf scale=1920:1080:flags=lanczos -r 30 -c:v libx264 -pix_fmt yuv420p -crf 18 $T/media/test1080.mp4
    for c in "${PARITY_CLIPS[@]}"; do
        mkdir -p $T/media/parity/$c
        ffmpeg -v error -y -i "$H/$c.mp4" -frames:v 120 -start_number 0 -pix_fmt rgb24 $T/media/parity/$c/%06d.png
    done
    ;;
parity)
    (($#)) && PARITY_CLIPS=("$@")
    mapfile -t FLAGS < <(native_flags | tr -d '\r')
    echo "native flags: ${FLAGS[*]}"
    for c in "${PARITY_CLIPS[@]}"; do
        rm -rf "$T/media/parity_native/$c"
        with_gpu_lock "$BIN" run2 --input "$(w "$T/media/parity/$c")" --out "$(w "$T/media/parity_native/$c")" --masks-only --force \
            --segmenter "$(w extension/models)" --model "$(w extension/models/classifier)" "${FLAGS[@]}" 2>&1 | tr -d '\r' | grep -E "ms/frame|rror" || true
    done
    with_gpu_lock bun $T/run.mjs parity "${PARITY_CLIPS[@]}"
    ;;
browser | perf | flow | nowebgpu)
    with_gpu_lock bun $T/run.mjs "$cmd"
    ;;
youtube)
    with_gpu_lock bun $T/run.mjs youtube "${1:-$YT}"
    ;;
memory)
    with_gpu_lock bun $T/run.mjs memory "${1:-10}"
    ;;
demo)
    with_gpu_lock bun $T/run.mjs demo "${1:-$YT}" "${2:-30}"
    for f in $T/out/demo_*.webm; do
        ffmpeg -v error -y -i "$f" -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart "${f%.webm}.mp4"
    done
    ;;
all)
    for c in parity browser youtube perf memory; do bash "$0" $c; done
    ;;
*)
    echo "unknown command $cmd" >&2
    exit 2
    ;;
esac
