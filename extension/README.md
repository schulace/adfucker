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

## Bench page

`http://localhost:8000/test/bench.html` checks correctness and times the stages without
`requestVideoFrameCallback`, so it also runs in a background tab:

- the net on the exporter's hash input and the whole pipeline (both capture paths) on the two
  reference frames, against `crates/segment/model/reference.json` (the native tests' bounds);
- `runImage(<video>)` against `getImageData` of the same frame (should agree exactly);
- per-stage timings: capture, upload, queue (host time issuing the GPU work), GPU + read-back
  (`split=1`: GPU wait and read-back apart), post, total; sequential and pipelined (2 in
  flight, with a checksum check of the results); `trace=1` adds WebGPU call counts and GPU time
  from timestamp queries.

It needs in `test/media/` (gitignored): `reference.json` (copy of the model's), `ref0.png` and
`ref1.png` (the two frames `reference.json` names, from `data/synth/...`), `f0.png`, `f1.png`, ...
(any frames to time, e.g. `data/real_ads/frames/abc__1M7bRIP_mr8/*.png`) and `test.mp4`.
Query: `?n=200&split=1&pipe=1&trace=0&pkg=pkg` (`pkg`: another wasm-bindgen output directory
under `extension/`, to compare builds).

## Load the unpacked extension

1. `scripts/build_web.sh` (creates `extension/pkg/`).
2. `chrome://extensions`, enable Developer mode, "Load unpacked", choose `extension/`.
3. Open a page with a video (e.g. a YouTube watch page), play it, watch the console
   (`[brandmask]` lines; content-script logs show in the page's console).

## Behaviour

- Frames: `requestVideoFrameCallback` (else `requestAnimationFrame` on `currentTime` change).
  At most `maxInFlight` (2) frames in flight across all videos: frame N+1's net runs on the GPU
  while frame N is read back and post-processed. Frames arriving meanwhile are skipped, never
  queued. `maxInFlight: 1` gives the lowest latency per frame.
- Capture: `Segmenter.runImage(video)` copies the video's current frame on the GPU (WebGPU
  `copyExternalImageToTexture` into the segmenter's own device, then the RGBA convert kernel),
  at the video's resolution; the pixels never reach the CPU. Then area downscale/normalise into
  the net input, net, post kernel, read-back, connected components, top 4 by peak probability.
  Before the first copy of each source, a 1x1 `getImageData` probes for cross-origin taint (a
  tainted copy would throw inside wasm and abort the module). Fallback (`zeroCopy: false`):
  `drawImage` at 640 x (640 h / w) (height at most 384) on an `OffscreenCanvas`,
  `getImageData`, `Segmenter.run` (RGBA upload + convert).
- Operating point: threshold 0.2, top 4 segments per frame by peak probability, 8-connected,
  at least 4 net pixels.
- Overlay: a `position: fixed` canvas over the video's box, the mask drawn into the picture
  rect (object-fit contain / cover / fill / none / scale-down, centred object-position),
  re-laid out on ResizeObserver, scroll, resize and fullscreenchange; when the player
  container is fullscreen the canvas moves into it.
- Cross-origin (tainted) video: the probe's `getImageData` throws SecurityError -> that video is skipped,
  logged once. DRM (`video.mediaKeys` set) -> skipped, logged once.
- Console: first-frame time (shader compilation, autotune), then every 60 frames mean ms for
  capture, upload, net + read-back, post (segments), draw, total, and skipped frames.

## Known limits

- WebGPU `subgroups` is required in practice (Chrome 134+ on a GPU that offers it): Burn's
  matmul (cubek-matmul) emits `subgroupAdd` kernels even on a device without the feature
  (CubeCL fakes a subgroup size range on WebGPU), and any WebGPU validation error is fatal in
  CubeCL. Deno's WebGPU (no subgroups in naga) fails this way; Chrome with subgroups should not.
- The wasm is ~39 MB (code ~34 MB, weights and data ~6 MB): the first load compiles it.
- `getImageData` fallback only: the browser's `drawImage` resampling differs slightly from the
  native area downscale when the video is larger than 640 wide (set `captureWidth` to the video
  width to let the GPU kernel do the area downscale instead). The `runImage` path downscales on
  the GPU like native.
- The build must keep `__wasm_call_ctors` referenced (crates/web `start`): without it wasm-ld
  links the module command-style and re-runs every static constructor on each call into wasm,
  ~20x slower per frame.
- object-position other than centred is not handled; a fullscreen `<video>` element itself
  (rather than its player container) cannot be overlaid.
