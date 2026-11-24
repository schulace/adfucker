# Logo masking in the browser: feasibility, alternatives, performance (2026-11-22)

**Goal:** a Chrome extension that reads raw pixels from a page's `<video>`, runs the segmenter, and draws
a mask over the video element.

**Status:** built and measured (`crates/web`, `extension/`); §6 has the Windows numbers after the speed-up. Everything below is from the Chrome and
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
- **~10× slower than native** (~10 ms per 1440p frame on Metal). *(Superseded by §6: the main cause
  was none of the ones below but host time — every call into wasm re-ran all static constructors.
  On Windows the GPU part of the net took ~4.8 ms of the ~250 ms.)* Likely causes, in order:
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

## 6. Windows Chrome / D3D12: from ~256 ms to ~8 ms per frame (2026-11-22, evening)

**Setup:**
- Hardware: RTX 3080 Ti, Windows 11.
- Browser: Chrome 156 (the Claude desktop browser pane), WebGPU on D3D12. The adapter reports
  `nvidia`/`ampere` and offers `subgroups`, `shader-f16` and `timestamp-query`.
- Timings were taken under the shared GPU lock, with the GPU otherwise idle.
- The pane was hidden, so `requestVideoFrameCallback` never fires there. The numbers come from
  `extension/test/bench.html`, an await loop over the same `Segmenter` API that `overlay.js` uses
  (see `extension/README.md`).
- Inputs: still frames are 7 real-ad frames (`abc__1M7bRIP_mr8`) drawn at 640×360. Video capture
  is measured on `test/media/test.mp4` (1280×720).
- Means over 300 frames (60 for the baseline).

### Per-frame time by stage (ms)

The "before" and "constructors once" columns are earlier builds (pkg built from c8f3be8 and
826840f); the last three are the final code.

| stage | before (c8f3be8) | constructors once (826840f) | final: getImageData path | final: `runImage` (GPU capture) | final: `runImage`, 2 in flight |
|---|---|---|---|---|---|
| capture: `drawImage` + `getImageData` (still frame / `<video>` frame) | 0.8 / 2.6 | 0.9 / 2.6 | 0.9 / 2.6 | 0 (GPU copy) | 0 |
| upload + RGBA convert (host) | 1.0 | 0.7 | 0.5 | 0.16 | 0.15 |
| queue: host time issuing the net and post kernels | ~200 | 1.9 | 1.9 | 1.7 | 1.7 |
| net + read-back wait (includes the queue row) | 251.7 | 7.1 | 6.7 | 6.5 | (overlapped) |
| ... of which read-back (`mapAsync` round trip, split run) | 4.6 | 3.2 | 3.0 | | |
| post: connected components, top 4 (wasm) | 0.9 | 1.0 | 0.9 | 1.1 | 1.1 |
| **total per still frame** | **256.2** (3.9 fps) | **9.7** (103 fps) | **9.1** (110 fps) | **7.75** (129 fps) | **4.9** per frame (202 fps) |
| total for a `<video>` frame (capture from the video) | ~258 | ~11.4 | ~10.8 | **7.75** | **4.9** |
| GPU time in compute passes (timestamp queries) | 4.8 | 4.4 | 4.4 | 4.4 | 4.6 |

**Native reference on the same GPU** (DX12, autotune on, `crates/segment/benches/seg_bench.rs`,
one 2560×1440 frame):

| bench | ms |
|---|---|
| `net_only` | 5.29 |
| `gpu_infer` (11 MB upload + downscale + net + post kernel) | 6.12 |
| `upload_to_segments` (all of it, with read-back and components) | 6.89 |

**The browser now runs at about native speed:**
- The net's GPU time is ~4.4 ms in the browser (timestamp queries); the native `net_only` figure
  includes a CPU sync per run.
- A whole frame, from the `<video>` to segments, takes 7.75 ms sequentially and 4.9 ms per frame
  pipelined.
- The GPU work itself was never the problem: it was already 4.8 ms in the 256 ms baseline.

### What changed, and why

1. **Static constructors now run once, not on every call into wasm (≈26× by itself).**
   - The cause: nothing in the module referenced `__wasm_call_ctors`, so wasm-ld linked it
     "command-style". Every export first re-ran *all* static constructors (thousands of `inventory`
     registrations of cubecl's IR / pliron). That includes wasm-bindgen's internal
     `__externref_table_alloc`, which is called for every JS object handed to Rust: ~80 bind groups,
     encoders and passes per frame.
   - The evidence: a JS sampling profile showed ~70% of the frame inside `create_bind_group` →
     `__wasm_call_ctors`. The GPU was ~2% busy, and `queue` (host time) was ~180-220 ms.
   - The fix (`crates/web/src/lib.rs`): a `#[wasm_bindgen(start)]` that calls `__wasm_call_ctors`
     once. Referencing the symbol switches wasm-ld to reactor linkage (no wrappers). The
     `inventory` crate documents this pitfall ("WebAssembly and constructors").
   - It is probably most of the M2's 86 ms too *(not re-measured on the M2)*.
2. **Frames are captured on the GPU (`Segmenter.runImage`).**
   - How: the `<video>` element (or a `VideoFrame`, `ImageBitmap` or canvas) is copied with WebGPU
     `copyExternalImageToTexture` into a reused texture on our own device. A texture-to-buffer copy
     puts it in a CubeCL buffer, then the existing RGBA convert kernel produces the RGB frame.
   - Where: `GpuContext::upload_external` and `GpuFrameOps::upload_external`, wasm-only behind
     `cfg`. The convert kernel is shared with native `upload_frame`, factored out as
     `GpuFrameOps::convert`.
   - What it removes: `drawImage` + `getImageData` (2.6 ms from a 720p video here, 8.5 ms on the
     M2) and the CPU upload.
   - A side benefit: the area downscale now runs on the GPU from the full frame, as natively.
   - In the overlay: `overlay.js` uses it by default, after a 1×1 `getImageData` taint probe per
     video source. A tainted copy would throw inside wasm and abort the module. `getImageData`
     stays as the fallback (`zeroCopy: false`).
3. **Frames are pipelined.**
   - `Segmenter` methods now take `&self`: state lives in `Cell`/`RefCell` and is never borrowed
     across an await.
   - So frame N+1 can be submitted before frame N is awaited: N+1's net runs on the GPU while N is
     read back and post-processed.
   - Throughput: 202 frames/s against 129 sequentially. Latency per frame does not drop.
   - `overlay.js` keeps up to `maxInFlight` = 2 frames in flight (1 gives the lowest latency).
     Stale results are never drawn.
4. **Profiling seams.**
   - `setSplit(true)` waits for the GPU after the net, which splits GPU time from read-back.
   - Results carry `t_queue` (host time issuing the GPU work) and `t_net`.
   - `netOnHashInput()` returns the net's output on the exporter's hash input.
   - `bench.html?trace=1` counts WebGPU calls and reads per-pass timestamp queries.

### Tried and dropped, or not done

- **Conv weights stored channels-last: tried, reverted (7256f03).**
  - What: OHWI memory behind the OIHW view, laid out once at load by a small CubeCL kernel. Burn's
    convs run NHWC and copy every OIHW weight on every call, so this cut launches from 78 to 59 per
    frame.
  - Result: browser 9.70 → 9.48 ms per frame (host time only; GPU time unchanged); native
    `net_only` 5.29 → 5.38 ms.
  - A 2% browser gain does not justify the model plumbing plus a possible native regression.
- **Autotune on wasm (plane candidates excluded): not attempted.**
  - Under WGSL (WebGPU and native DX12 alike), Burn has no cooperative-matrix conv. The 3×3 convs
    run the direct kernel either way, and native DX12 autotune ends up there too.
  - The browser's GPU time already matches native, so autotune has little to win, and a failing
    candidate still poisons the device.
- **Faster conv kernels: not done.** The net is ~4.4 ms of the 7.75 ms. A tiled or implicit-GEMM
  3×3 conv in CubeCL is the next lever, for native and browser alike.
- **Smaller read-back: not done.**
  - It is already 2 × 230 KB of u8 maps, not f32.
  - Its ~3 ms is the `mapAsync` round trip, not bandwidth, so halving the bytes would not help.
    Pipelining hides it instead.
  - Drawing the mask from the GPU buffer into a WebGPU canvas would remove it, but needs the
    segments (connected components) on the GPU.
- **Host time** is now ~1.7 ms per frame, spread over Burn fusion and launch bookkeeping, with no
  single hotspot in a sampling profile.

### Correctness

- **Browser vs the PyTorch reference** (`crates/segment/model/reference.json`, same bounds as the
  native tests):
  - hash input: max |Δ| 7.7e-6 (bound 1e-4);
  - both reference frames: max |Δp| 0.002 (bound 0.01), through `getImageData` + `run` and through
    `runImage`.
- **`runImage(<video>)` vs `run` on `getImageData` of the same 1280×720 frame:** identical
  probability maps.
- **Pipelined vs sequential results:** identical (probability-map checksums, 0 of 300 differ).
- **The DX12 subgroup bug cannot occur here.** wgpu 30's WebGPU backend does not request
  `subgroups`, so CubeCL generates no plane kernels, even though Chrome offers the feature. The
  reference checks above pass.
- **Native:** `cargo test -p brandmask-gpu -p brandmask-segment --release` passes on DX12,
  including the PyTorch reference tests.
- **Visually:** `test/index.html` with `runImage` draws masks on the abc logos of the test video.

### Caveats

- **Hidden browser pane.** The page ran as a background tab. Timings were stable run to run, but a
  visible tab may differ slightly.
- **The overlay** (`overlay.js`) was exercised by calling `engine.process` directly, not through
  `requestVideoFrameCallback`.
- **`<video>` capture cost** was measured on a paused video (the same decoded frame each time).
- **Timestamp queries** are quantised by Chrome (100 µs by default). Per-pass totals are fine;
  per-kernel times are not available in the browser.
- **Startup is not re-measured** here (the first frame includes shader compilation).

## 7. The shippable extension: full run2 engine in the browser (2026-11-24)

**Setup:** RTX 3080 Ti, Windows 11, Chrome 157 (installed, headful, driven by Puppeteer with the
unpacked extension), WebGPU on D3D12. Placeholder models: segmenter `seg_closed_hr`, classifier
`stage2_closed_hr` (deskew student, not-branding bias 2), operating point `--seg-threshold 0.3
--max-classify 64 --top-segments 8 --lock-recheck 5 --lock-unlock-strikes 2 --unknown-reclassify 1`
(`extension/models/config.json`). Every GPU run under the claudash gpu0 lease. Results:
`extension/test/out/` (not in git).

### 7.1 Native gate: the engine move is byte-identical

`scripts/engine_parity.sh`: run2 of this branch (run2's per-frame logic now in `crates/engine`,
read-backs async, segmenter weights loaded at run time from `extension/models/` with `--segmenter`)
against `data/bin/brandmask-e2e.exe` (seg_closed_hr compiled in), same flags, 3 held-out clips:

| clip | frames | detections.jsonl | segments.jsonl | mask PNGs differing |
|---|---|---|---|---|
| stuttgart__OcgCY45LthE (1280×720) | 354 | identical (2985 lines) | identical | 0 |
| jordan__a_Rteh_bB6o (480×360) | 716 | identical (3803 lines) | identical | 0 |
| clinique__sbpWbX3jlf4 (1280×720) | 900 | identical (6522 lines) | identical | 0 |

- e2e.exe against itself (two runs): byte-identical too, so native run2 is deterministic.
- Re-run after the flow-kernel fix below: still byte-identical; native speed unchanged
  (stuttgart 14.6 ms/frame vs 14.7 before).
- This also proves the runtime weight loading: the safetensors export through the generated
  `s1` graph gives bit-identical segmenter output to the compiled-in ONNX weights.

### 7.2 Browser vs native on the same decoded frames

`scripts/ext_test.sh parity`: the first 120 frames of 3 held-out ads as PNGs; native run2 on the PNG
directory (flags derived from config.json) vs `Engine.process(ImageBitmap)` frame after frame in
Chrome (`test/parity.html`).

| clip | frames identical (brand, action, box px, score ±1e-3) before the first difference | max score diff until then | masked boxes matched over all 120 frames (IoU ≥ 0.5) | mean IoU | same brand |
|---|---|---|---|---|---|
| stuttgart__OcgCY45LthE | **120 / 120** | 8e-6 | 411 / 411 (100%) | 1.000 | 100% |
| mattel__Ju2LGiIxYGA | 89 / 120 | 1.5e-5 | 409 / 409 (100%) | 0.988 | 100% |
| colgate-palmolive__UkUuaB5L7oU | 65 / 120 | 3.5e-6 | 585 / 587 (99.7%) | 0.998 | 100% |

- Scores differ at float level (1e-6 to 1e-5: different shader compilers, autotune off in the
  browser). The first difference in mattel and colgate is a flow-moved box a pixel apart; from there
  the two runs' track states differ slightly, which is why "identical" is counted up to the first
  difference and the whole clip is compared by masked boxes.

**Bug found by this test:** the browser's optical flow tracked nothing (every point "lost"), so locks
never moved (browser 53 flow masks vs native 148 on mattel). The LK kernel had `sync_cube()` barriers
inside a branch and an early loop exit on shared-memory values; WebGPU's WGSL uniformity analysis
(Tint) rejects that, so the pipeline was invalid and its dispatches were skipped, silently. Native DX12
(naga) accepts it. Fix (`crates/gpu/src/flow.rs`): the loop always runs its iterations and the window
test / convergence only gate the updates (same values; native byte-identical). `test/flow.html`
(`scripts/ext_test.sh flow`) now checks the flow on WebGPU against the native unit test's bounds
(mean error 0.097 px on a (3.5, −2.25) px shift).

### 7.3 Performance

`scripts/ext_test.sh perf`: the extension on the local test page (`test/index.html`), a 30 fps clip
(held-out chevrolet ad) at 720p and 1080p, 40 s after a 5 s settle, frame-time controller at 16 and 33
ms. "presented" = the video's decoded frames (`getVideoPlaybackQuality`), "processed" = frames the
extension drew; a frame arriving while one is in flight is dropped (never queued). ms/frame = capture
to drawn on the canvas.

| video | target | presented | processed | dropped | flow-only frames | mean ms/frame (all) | smoothed ms of a full frame | classifier budget at the end |
|---|---|---|---|---|---|---|---|---|
| 720p | 16 ms | 1200 | 1200 | 0 (0%) | 600 | 15.2 | 26.9 | 4, every other frame |
| 720p | 33 ms | 1203 | 1185 | 18 (1.5%) | 14 | 27.5 | 26.4 | 16 |
| 1080p | 16 ms | 1203 | 1200 | 3 (0.2%) | 600 | 19.9 | 32.3 | 4, every other frame |
| 1080p | 33 ms | 1203 | 1170 | 33 (2.7%) | 399 | 23.9 | 31.9 | 4, every other frame |

Busy time per call inside the engine (browser): segmenter 8.8–9.6 ms, classifier 7.4–7.5 ms (per frame
that classifies), flow 2.6–4.0 ms; the rest of a full frame is capture, masker and canvas copy.
Native run2 on the same GPU (run2's stage timer, 1280×720): segmenter 6.7, classifier 4.0, flow 0.5,
masker 2.0 ms; 14.6–16 ms/frame in total.

- **A full frame costs ~27 ms (720p) / ~32 ms (1080p) in the browser against ~15 ms natively.** Each
  GPU read-back is a `mapAsync` round trip (~1–3 ms, §6) and run2 has 3–5 of them per frame
  (segmenter maps, one per classifier batch, flow), serialised by the pipeline's data dependencies.
- So the 16 ms target is met by the controller's last step (every other frame flow-only), with no
  dropped frames; 33 ms holds 720p at the full budget of 16 crops. 1080p at 33 ms stays in alternate
  mode by the hysteresis (its full frames are ~32 ms; the exit is below 29.7 ms).
- **YouTube** (Chevrolet video, the run mostly over YouTube ads, 60 s): 1801 frames processed,
  ~16 ms mean, the controller at budget 4, alternating.
- **Startup:** the first frames take ~270–300 ms (shader compilation of the masker, flow and remaining
  kernels); `Engine.create` (wasm, models, device, network warm-up) takes a few seconds.
- *Not measured:* other GPUs (the M2); these are in-page `performance.now()` timings, as in §6, not a
  criterion benchmark.

### 7.4 Browser tests (`scripts/ext_test.sh browser | youtube | nowebgpu | memory`)

All pass:
- off by default (no injected script, no canvas before the click); on via the toolbar popup
  (`activeTab`, through Puppeteer's `Extension.triggerAction`, which opens the real popup);
- overlay geometry against the video's picture: max error 0.00–0.01 px in the normal, theater and
  fullscreen views, for object-fit contain / cover / fill, on the local page and on YouTube; the canvas
  is the video's next sibling with its z-index, `pointer-events: none`, at the video's resolution, and
  inside the fullscreen element;
- stacking: the page's control bar and caption pixels are unchanged in a screenshot with the overlay
  on; on YouTube the canvas is inside `.html5-video-container`, below `.ytp-chrome-bottom`, and the demo
  shows YouTube's ad UI ("Visit site", "Skip") above the masked frame;
- a paused video stays masked; stop removes the canvas and the page attribute;
- DRM (Clear Key MediaKeys on the video): "Skipped (DRM) / protected video can't be masked";
  cross-origin video without CORS: "Skipped (cross-origin)"; no video: "No video"; Chrome without a
  GPU: "Not supported" with the reason; no overlay in any of them;
- memory over 10 minutes of masking (17,000+ frames): Chrome's private memory 831 → 874 MB (+5%) from
  minute 2 to 10, JS heap 7.2 → 8.6 MB (`test/out/memory.json`). Within the 10% bound; the slow drift
  is worth a longer run.

Not automated: the right-click menu and the keyboard shortcut are browser UI that Puppeteer can't
reach; both call the same `inject()` as the popup (background.js).

### 7.5 Demo

`extension/test/out/demo_youtube.mp4` (60 s; `scripts/ext_test.sh demo URL 60`): a YouTube watch page
with masking on. YouTube served ads for most of the run, so it shows logos and wordmarks in the ads
masked (blurred) with the site's ad UI above the overlay.
