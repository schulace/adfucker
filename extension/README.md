# brandmask browser extension (spike)

Runs the stage-1 segmenter on `<video>` frames in Chrome and draws the kept segments over the
video. The segmenter is the native app's code compiled to wasm: `crates/web` is wasm-bindgen
glue over `brandmask-segment` / `brandmask-gpu` (same Burn model, same CubeCL kernels, same
segment post-processing), running on WebGPU.

- `manifest.json`, `content.js`: MV3 extension; the content script loads `src/overlay.js`.
- `src/overlay.js`: the page logic (find videos, capture frames, segment, draw the overlay),
  shared by the extension and the test page.
- `pkg/`: build output (`scripts/build_web.sh`), not committed (tens of MB).
- `test/index.html`: a local page running `src/overlay.js` on a local video.

## Build

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # = wasm-bindgen in Cargo.lock
scripts/build_web.sh                                        # -> extension/pkg/
```

## Test page (no extension)

WebGPU needs a secure context, so serve over localhost:

```sh
# a test video (gitignored): 2 fps slideshow of real-ad frames at 1280x720
mkdir -p extension/test/media
ffmpeg -framerate 2 -pattern_type glob -i 'data/real_ads/frames/abc__1M7bRIP_mr8/*.png' \
  -vf scale=1280:720,fps=30 -c:v libx264 -pix_fmt yuv420p extension/test/media/test.mp4
python3 -m http.server 8000 -d extension
```

Open <http://localhost:8000/test/> in Chrome, open DevTools' console. Or pick any local video
with the file input. `bm` in the console is the engine (`bm.opts`, `bm.seg.configure(threshold,
budget, minCells)`).

## Load the unpacked extension

1. `scripts/build_web.sh` (creates `extension/pkg/`).
2. `chrome://extensions`, enable Developer mode, "Load unpacked", choose `extension/`.
3. Open a page with a video (e.g. a YouTube watch page), play it, watch the console
   (`[brandmask]` lines; content-script logs show in the page's console).

## Behaviour

- Frames: `requestVideoFrameCallback` (else `requestAnimationFrame` on `currentTime` change).
  One frame in flight across all videos; frames arriving meanwhile are skipped.
- Capture: `drawImage` at 640 x (640 h / w) (height at most 384) on an `OffscreenCanvas`,
  `getImageData`, then `Segmenter.run` (RGBA upload + convert, area downscale/normalise into the
  net input, net, post kernel, read-back, connected components, top 4 by peak probability).
- Operating point: threshold 0.2, top 4 segments per frame by peak probability, 8-connected,
  at least 4 net pixels.
- Overlay: a `position: fixed` canvas over the video's box, the mask drawn into the picture
  rect (object-fit contain / cover / fill / none / scale-down, centred object-position),
  re-laid out on ResizeObserver, scroll, resize and fullscreenchange; when the player
  container is fullscreen the canvas moves into it.
- Cross-origin (tainted) video: `getImageData` throws SecurityError -> that video is skipped,
  logged once. DRM (`video.mediaKeys` set) -> skipped, logged once.
- Console: first-frame time (shader compilation, autotune), then every 60 frames mean ms for
  capture, upload, net + read-back, post (segments), draw, total, and skipped frames.

## Known limits

- WebGPU `subgroups` is required in practice (Chrome 134+ on a GPU that offers it): Burn's
  matmul (cubek-matmul) emits `subgroupAdd` kernels even on a device without the feature
  (CubeCL fakes a subgroup size range on WebGPU), and any WebGPU validation error is fatal in
  CubeCL. Deno's WebGPU (no subgroups in naga) fails this way; Chrome with subgroups should not.
- The wasm is ~39 MB (code ~34 MB, weights and data ~6 MB): the first load compiles it.
- Capture goes through the CPU (`drawImage` + `getImageData` + upload). A zero-copy path
  (`copyExternalImageToTexture` into the shared device) is future work.
- The browser's `drawImage` resampling differs slightly from the native area downscale when the
  video is larger than 640 wide (set `captureWidth` to the video width to let the GPU kernel do
  the area downscale instead, at a larger readback cost).
- object-position other than centred is not handled; a fullscreen `<video>` element itself
  (rather than its player container) cannot be overlaid.
