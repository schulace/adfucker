# brandmask Chrome extension

Masks brand logos in the video you are watching. It runs the same two-stage pipeline as native
`brandmask run2` (segmenter, classifier, flow lock, policy, GPU masker): the shared engine
crate (`crates/engine`) compiled to wasm (`crates/web`), on WebGPU. Design: [DESIGN.md](DESIGN.md).
Privacy: [PRIVACY.md](PRIVACY.md) (everything runs locally; nothing is sent anywhere).

## Install

1. Get the extension: either the packed zip (`target/dist/brandmask-extension-<version>.zip`,
   unzip it to a folder) or this `extension/` folder after `scripts/package_extension.sh`.
2. Open `chrome://extensions`, turn on **Developer mode** (top right), click **Load unpacked**
   and choose the folder (the one with `manifest.json`).
3. Pin brandmask in the toolbar (puzzle icon > pin).

Needs a current Chrome (134 or later) with WebGPU and WebGPU `subgroups` on the GPU. Without
them the popup says the browser or GPU can't run it; there is no CPU fallback.

## Use

- Nothing runs until you ask. On a page with a video: click the toolbar button and **Mask
  brands in this video**, or right-click the video > **Mask brands in this video**, or press
  **Alt+Shift+M** (change it at `chrome://extensions/shortcuts`). The same again turns it off.
- It masks the largest playing, visible video in the tab and follows it through YouTube's
  in-page navigation and ad/content switches, until you turn it off or close the tab.
- The popup shows the status (masking, skipped (DRM), skipped (cross-origin), no video, not
  supported), the frame time and the classifier budget.
- **Options** (popup > Options, or the extension's details page): brands left visible (search
  over the classifier's brands), unknown branding on/off, fill style (blur, pixelate, solid),
  the frame-time target (8-33 ms, default 16), a debug overlay (boxes, brand names, frame time).
  Settings live in `chrome.storage.sync` and apply to a masked tab at once.
- Protected (DRM) video, e.g. Netflix, can't be read by any extension: "protected video can't be
  masked". Cross-origin video without CORS is skipped the same way. Embedded cross-origin
  player iframes are not handled in v1.

## How it works

- `background.js`: the context-menu entry and the shortcut; injects `content.js` into the tab
  with `chrome.scripting` under `activeTab` (no host permissions). `popup.js` injects on its own.
- `content.js`: the injected script; loads `src/overlay.js` and answers start / stop / status.
- `src/overlay.js`: picks the video, loads the wasm and the models, and per presented frame
  (`requestVideoFrameCallback`; never queued: a frame arriving while one is in flight is
  dropped) runs `Engine.process(video)`: GPU capture (`copyExternalImageToTexture`), the engine,
  the GPU masker, and a buffer-to-texture copy onto a WebGPU canvas. The canvas shows the whole
  processed frame exactly over the video's picture, as the video's next sibling with its
  z-index and `pointer-events: none`, so the site's controls, captions and ad UI stay above it,
  and it moves into fullscreen with the player. Paused and seeked videos are processed once.
- The frame-time controller (`crates/engine/src/budget.rs`) keeps a smoothed frame time under
  the target by setting the classifier budget between 4 and 16 crops per frame; at 4 and still
  over target it processes every other frame and carries masks by flow in between.
- Models are files, loaded at run time: `models/segmenter.safetensors` + `segmenter.json`
  (architecture `s1`), `models/classifier/` (the `stage2_*` export: `student_arch.json`,
  `student.safetensors`, `head.json` with `not_branding_bias`, `head.safetensors`) and the
  operating point `models/config.json` (native run2's flags, one key each).

## Build

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # = wasm-bindgen in Cargo.lock
scripts/package_extension.sh     # wasm -> extension/pkg/, then target/dist/brandmask-extension-<version>.zip
```

The model weights (`*.safetensors`, ~9 MB: `data/models/seg_closed_hr_kd` and
`data/models/stage2_closed_hr_kd`) are in Git LFS: run `git lfs pull` after cloning if they are
pointer files.

## Model swap (final weights)

1. Copy the final exports into `extension/models/`:
   - segmenter: `segmenter.safetensors` and `segmenter.json` from its export folder (arch `s1`);
   - classifier: `student_arch.json`, `student.safetensors`, `head.json`, `head.safetensors` into
     `extension/models/classifier/`, with the chosen `not_branding_bias` in `head.json`.
2. Edit `extension/models/config.json`: the operating point, one key per native run2 flag
   (`seg_threshold`, `top_segments`, `max_classify`, `lock_recheck`, ...), and the `_native` note.
   The engine refuses unknown or missing keys.
3. Re-run the tests and rebuild: `scripts/ext_test.sh parity` (native run2 with the same files
   and flags vs the browser engine), `scripts/ext_test.sh browser`, then
   `scripts/package_extension.sh`. For the native byte-identity gate of the engine itself:
   `scripts/engine_parity.sh`.

## Tests

`scripts/ext_test.sh` (every browser test under the GPU lock; results in `test/out/`):

- `media`: test videos (720p, 1080p) and parity frames from the held-out clips.
- `parity`: native run2 on decoded PNG frames of held-out ads, then the browser engine
  (`test/parity.html`, `Engine.process` on each frame as an `ImageBitmap`) on the same frames;
  detections compared frame by frame.
- `browser`: Puppeteer on the installed Chrome with this folder loaded: off by default, on via
  the toolbar popup (`activeTab`), overlay geometry in normal, theater and fullscreen views and
  for object-fit cover / fill, stacking under the page's controls and captions (screenshot
  pixels), paused video, stop, DRM (Clear Key MediaKeys), cross-origin and no-video pages.
- `youtube [URL]`, `perf`, `memory [MINUTES]`, `demo [URL] [SECONDS]`.

Setup: `cd extension/test && bun install`. Pages for manual checks (serve `extension/` over
localhost, e.g. `python -m http.server 8765 -d extension`): `test/index.html?standalone=1`
(the masker without the extension), `test/parity.html?clip=...`, `test/bench.html` (the
segmenter alone: correctness against the PyTorch reference and stage timings).

## Known limits

- WebGPU `subgroups` required (Chrome 134+): Burn's matmul emits subgroup kernels, and any
  WebGPU validation error is fatal in CubeCL.
- The build must keep `__wasm_call_ctors` referenced (crates/web `start`), else every call into
  wasm re-runs all static constructors (~20x slower). Burn autotune is native-only (a failing
  candidate poisons the WebGPU device).
- The picture lags the audio by the processing time (a few ms on a desktop GPU).
- A fullscreen `<video>` element itself (rather than its player container) can't be overlaid;
  object-position other than centred is not handled.
- Turning masking off destroys the tab's WebGPU device; Burn keeps a small per-device runtime
  for the life of the page, so many on/off cycles in one tab leak a little memory.
