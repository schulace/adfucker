# Logo masking in the browser: feasibility, alternatives, performance (2026-11-22)

**Goal:** a Chrome extension that reads raw pixels from a page's `<video>`, runs the segmenter, and draws
a mask over the video element.

**Status:** the code is being built (`crates/web`, `extension/`). Everything below is from the Chrome and
WebGPU platform rules. Anything not yet measured on this machine is marked *(unverified)*. Timings go in
§5 after the browser test.

## 1. Is it possible? Mostly yes

| Step | Possible? | How |
|---|---|---|
| Find the video, watch frames | yes | a content script (runs in every page) finds `<video>`. `video.requestVideoFrameCallback` fires once per *presented* frame and gives its media time. |
| Read the pixels | **yes, if the video isn't cross-origin-tainted or DRM-protected** | `drawImage(video)` onto a canvas → `getImageData`; or zero-copy into WebGPU with `importExternalTexture(video)` / `copyExternalImageToTexture` |
| Run the model | yes | Burn/CubeCL compiled to wasm, running on WebGPU (Chrome 113+). The same WGSL kernels as native. |
| Draw the mask | yes | a `<canvas>` absolutely positioned over the video's displayed area |

### Where it breaks

1. **DRM video (Netflix, Prime, Disney+, Max, paid YouTube movies; anything using EME/Widevine).**
   - Protected frames never reach page JavaScript. `drawImage` yields black, or the canvas becomes
     unreadable. With hardware-secure decoding the frames don't reach the browser's compositor in a
     readable form at all.
   - This is impossible by design, and no extension can get around it.
   - Note: **ordinary YouTube videos *and YouTube ads are not DRM*.** They play through Media Source
     Extensions as a same-origin `blob:` URL, so they are readable. YouTube is the main target and it
     works.
2. **Cross-origin video without CORS.**
   - Example: a `<video src="https://other-cdn/...">` with no `crossorigin` attribute and no CORS headers.
     The canvas becomes *tainted*: `getImageData` / WebGPU upload throw `SecurityError`.
   - The extension can sometimes work around it: re-fetch the media with host permissions, or rewrite
     headers with `declarativeNetRequest`. Both are fragile, per-site hacks.
   - Most big sites use MSE `blob:` URLs (same-origin), so this mainly hits small sites and embeds.
3. **Cross-origin iframes.**
   - Example: an embedded YouTube player on another site.
   - The content script must also be injected into the iframe (`all_frames: true`). It then works inside
     the iframe, where the video is same-origin with the player.

## 2. Closest alternatives when direct reading fails

| Alternative | Behaviour vs. the ask | Catches |
|---|---|---|
| **Tab capture**: `chrome.tabCapture` / `getDisplayMedia` into an offscreen document | reads the *rendered tab* instead of the video element, so it works on cross-origin video | **DRM still shows black.** Captures our own overlay, a feedback loop, unless we mask only in a second, separate view. Adds a capture-encode-decode hop (+1–3 frames of latency). Needs a user gesture or permission prompt. |
| **Replace the video**: hide the `<video>` and draw processed frames onto our own canvas (`video.captureStream()` → `MediaStreamTrackProcessor` → `VideoFrame` → draw) | **perfect mask/frame sync**: we show exactly the frame we analysed | delaying the picture by the inference time desyncs audio unless audio is delayed too. Breaks the site's own controls and overlays, captions and fullscreen. `captureStream` is also blocked on tainted or DRM video. |
| **Native companion app**: OS-level screen capture with a transparent always-on-top window | works on any app, not just Chrome | DRM is still black on macOS and Windows (protected surfaces are excluded from capture). Separate install. Much harder to align with page layout. |
| **Overlay with prediction**: the default plan | mask drawn as a separate layer, lags inference by ~1 frame | motion lag (§3.3). Optical-flow tracking (FUTURE_WORK §1) can predict the logo forward to the presented frame. |

## 3. Performance pitfalls

1. **GPU→CPU readback with `getImageData`.** It forces a synchronous GPU-to-CPU copy and stalls the
   pipeline.
   - Always downscale first: `drawImage(video, 0,0,640,360)` with `willReadFrequently`. Reading a full
     1080p frame is ~8 MB per frame.
   - The zero-copy path (`importExternalTexture(video)` → WebGPU compute → model input, never touching
     the CPU) removes this cost. It needs the wasm module and the capture code to share one WebGPU
     device. *(Follow-up; the spike uses getImageData.)*
2. **Reading back results.** WebGPU readback (`mapAsync`) is async and completes ≥1 frame later.
   - Read back only what's needed: segment boxes and masks at 640×384 u8 (≈250 KB), or better, draw the
     mask on the GPU straight into a WebGPU overlay canvas so nothing is read back.
   - Burn's `into_data_async` copies f32 (≈1 MB per frame), which is fine for a spike.
3. **Latency and sync.**
   - The overlay is composited separately from the video. Mask *N* lands on frame *N+k*, where *k* =
     inference time ÷ frame interval, rounded up.
   - At 30 fps (33 ms), anything over ~33 ms total means masks trail moving logos.
   - `requestVideoFrameCallback`'s `mediaTime` tells us exactly which frame a mask belongs to. Use flow to
     shift it, or skip stale masks.
4. **Main-thread blocking.**
   - Content scripts share the page's main thread. Synchronous work (preprocessing loops, connected
     components) janks the page's own JS and scrolling.
   - Keep per-frame JS small and let GPU work be async.
   - Moving everything to a Worker is awkward from a content script. Extension-origin workers are
     blocked by the page's CSP, and blob workers can't load `chrome-extension://` wasm easily.
     *(unverified per site)*
   - A `VideoFrame` can be transferred to a worker, but chrome.runtime messaging can't carry it.
4b. **Never queue frames.** If inference is slower than the frame rate, skip frames (one in flight at a
   time). Queuing grows latency without bound.
5. **Wasm size and startup.**
   - The raw release `.wasm` of Burn + CubeCL + embedded weights is ~79 MB before wasm-bindgen and
     stripping.
   - Expect tens of MB of download and compile on first load per page. Mitigations: wasm-opt, strip
     debug info, compile once in an offscreen/extension context and cache.
   - Autotune and shader compilation also run on first inference: expect a slow first few frames.
6. **WebGPU differences from native.**
   - No f16 unless the adapter exposes `shader-f16` (the f16-storage idea in FUTURE_WORK §2 still works
     via `pack2x16float`).
   - Tighter limits (workgroup storage, buffer sizes).
   - Mandatory bounds checks, which make kernels slightly slower than native Metal.
   - Timer queries may be disabled, so per-kernel timing in the browser is coarse.
7. **Resolution and fullscreen.**
   - The overlay must track the video's *content rect* (object-fit letterboxing), not the element box.
   - On fullscreen, only the fullscreen element and its children render: the overlay must live inside
     the element the site fullscreens (YouTube fullscreens the player container, which works), not as a
     sibling outside it.
8. **Power.** Continuous WebGPU inference at 30 fps keeps the GPU busy. On laptops that means battery
   drain and possible throttling. Run every Nth frame and track in between (FUTURE_WORK §1).
9. **Many videos.** Pages with several playing videos (feeds, autoplay previews) multiply the cost.
   Process only the visible, playing, largest video (IntersectionObserver + `paused`).

## 4. Design choices for the spike

- **One codebase.** The browser runs the same crates as native (`crates/gpu`, `crates/segment`, the same
  burn-onnx model and CubeCL kernels). Only `cfg(wasm)` seams for async-vs-blocking differ, plus a thin
  wasm-bindgen glue crate. No kernel is written twice.
- **Pipeline:**
  - capture with `requestVideoFrameCallback` → downscale to 640×360 → `getImageData`
  - segmenter on WebGPU
  - top-4 segments at threshold 0.2
  - overlay canvas

  One frame in flight; timings are logged.
- **Model:** the spike uses the native model file (same architecture and speed). Swapping in
  `seg_l6_aug` is a one-file change, pending the user's OK to regenerate the native reference tests.

## 5. Measurements (2026-11-22)

**Setup:** M2, Chrome 156 (the Claude desktop browser pane), test page `extension/test/` served from
localhost. Test video: a 1280×720 slideshow of real-ad frames. The model is the native
`crates/segment/model/segmenter.onnx` (same architecture and cost as `seg_l6_aug`). The adapter offers
WebGPU `subgroups` and `shader-f16`.

**It works end to end:** masks are drawn over the logos in the right place (checked visually on a Nexus
ad frame).

| per frame (steady state, 52 frames) | ms |
|---|---|
| capture (`drawImage` 640×360 + `getImageData`) | 8.5 |
| upload to GPU | 0.7 |
| network + async readback | 86.1 |
| post-processing (connected components, top-K) | 0.6 |
| overlay draw | 1.0 |
| **total** | **98.9** (max 116) |

- **Startup:** loading the wasm (35 MB, from localhost) took about 45 ms; device setup plus weights
  about 30 ms. The first frame took 224 ms, of which ~190 ms was shader compilation.
- **~10× slower than native** (~10 ms per 1440p frame on Metal). Likely causes, in order:
  1. Under WGSL every 3×3 conv falls back to Burn's naive direct kernel. Native Metal uses MSL
     simdgroup-matrix (CMMA) convs, already ~2× faster natively.
  2. Autotune is off on wasm (below).
  3. Async readback (`mapAsync`) adds roughly a frame of latency.
  4. WebGPU bounds checks.
- **At ~10 fps:** at 30 fps playback the engine processes about every 3rd frame. Frames are skipped, not
  queued, as designed. Masks trail motion by ~100 ms, so the flow carry (FUTURE_WORK §1) matters even
  more in the browser.

### Problems found and fixed during the test

1. **The WebGPU device died on the first frame.**
   - wgpu 30's browser backend maps only 16 WebGPU features, and `subgroups` isn't one of them, so our
     device is created without subgroups.
   - Burn's autotune still compiled a subgroup (`plane_sum`) matmul candidate. cubecl-wgpu treats any
     WebGPU validation error as fatal: the device is poisoned and every later call panics.
   - **Fix:** Burn `autotune` is enabled only for non-wasm targets (`crates/segment/Cargo.toml`, a
     feature switch, not a code fork).
   - **Proper fix (upstream):** wgpu maps `subgroups`, or cubecl skips plane kernels when the device
     lacks the feature.
2. **A JS bug:** `overlay.js` read result timings after `free()` ("null pointer passed to rust"). Fixed.

### Not yet tested

- The real extension on YouTube: content-script wasm loading under each site's CSP, fullscreen,
  ad/content switching.
- Cross-origin and DRM pages.
- A long-run memory check.
