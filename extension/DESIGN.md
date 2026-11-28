# brandmask Chrome extension: design and build brief

Status: decided with the user on 2026-11-24. This file is the build brief.

## 1. Goal

A Chrome extension the user could ship. It masks brand logos in videos playing in the browser, using the
same two-stage pipeline as native `brandmask run2`: segmenter, classifier, flow lock, policy and masker,
compiled to wasm and running on WebGPU.

Everything gets built and tested now, with the current models standing in. When the last training runs
finish, the only remaining step is dropping in the final weights and hyperparameters (§6).

## 2. What exists

- **`extension/`** (spike, MV3).
  - It runs the **segmenter only** on `<video>` frames and draws a coloured mask over the segments.
  - Frames are captured on the GPU with `copyExternalImageToTexture`, at ~4.9 ms/frame pipelined on the
    3080 Ti in Chrome. That is native speed (reports/web_extension.md §6).
  - The overlay follows object-fit, scroll, resize and fullscreen.
  - Cross-origin-tainted and DRM videos are detected and skipped.
- **`crates/web`**: wasm-bindgen glue over `brandmask-segment` / `brandmask-gpu`.
  - The segmenter model is compiled into the wasm (~39 MB).
  - Known pitfalls, already solved: `__wasm_call_ctors` and reactor linkage; Burn autotune off on wasm;
    WebGPU `subgroups` needed in practice (Chrome 134+).
- **Native run2** (`crates/cli/src/two_stage.rs`): the pipeline the extension must match. Per frame:
  1. segmenter;
  2. top-K segments;
  3. matching to tracks;
  4. classifier on new tracks and on due re-checks: 48 px crops, deskewed, biased argmax with
     not-branding bias;
  5. policy (profile: allow/mask rules per brand);
  6. hulls grouping the pieces of a logo;
  7. flow lock: masked named-brand tracks follow the logo by optical flow and are re-checked every N
     frames; a scene cut (block-matched change between frames that jumps) forgets every track;
  8. GPU masker: blur/fill.

  It is synchronous, and it lives in the CLI crate.
- **wasm readiness** (checked 2026-11-24, `cargo check --target wasm32-unknown-unknown`):
  - `brandmask-classify`, `-track`, `-mask` and `-policy` libraries already compile to wasm.
  - Only track's two evaluation binaries (`flow_eval`, `flow_real`) fail, because they use the blocking
    `GpuContext::new`.
  - So the engine move is mostly about making the blocking GPU read-backs awaitable, not about porting
    crates.
- **Profiles** (`profiles/*.toml`): default action, per-brand allow/mask rules, time windows, fill style.

## 3. Architecture

### 3.1 One engine, two front ends
- Move run2's per-frame logic out of `crates/cli` into a library crate (`crates/engine`). Native
  `run2` and the extension then run the same code. The engine is a state machine:
  `Engine::frame(&GpuRgb) -> FrameOut`.
- The GPU read-backs become await points: segmenter maps, classifier decisions, flow, and the mask if
  needed.
  - Native drives the engine with a blocking executor (pollster or similar).
  - Wasm awaits it.
- No logic is written twice. Native `run2` output must stay byte-identical after the move: same
  detections.jsonl and masks on the test clips. That is a gate.

### 3.2 Rendering in the page: whole-frame overlay (decided)
- **Whole frame, not patches.** The page's video pixels can't be changed, so the extension draws the
  whole processed frame (masked by the native GPU masker) on a WebGPU canvas exactly over the video's
  picture.
  - The picture shown is exactly the frame that was analysed: no mask lag, no stale patches.
  - The video underneath keeps playing, for audio and the site's own logic.
  - The picture lags audio by the processing time, ~5–10 ms at 720p on the 3080 Ti.
- **Same stacking position as the video (user requirement).** The site's controls, captions and
  overlays must stay above the canvas.
  - The canvas is inserted as the video's next sibling, inside the video's own parent.
  - It gets the video's computed `z-index` and `position` context, and `pointer-events: none`.
  - Whatever the site stacks above the video stays above the canvas. On YouTube that includes the
    control bar, captions, the ad UI and end screens.
  - It is *not* a `position: fixed` canvas on `<body>` (what the spike does), which covers controls.
  - Its box tracks the video's content rect (object-fit, the spike's code), and it moves with the
    video into fullscreen.
- **Paused video.** When the video pauses or seeks, the canvas shows the masked current frame, which is
  processed once on `seeked` / `pause`.

### 3.3 Off by default; loaded only on request (decided)
- **Nothing runs until the user asks.** No content script runs on page load: no wasm, no WebGPU device,
  no models.
- **Ways to ask**, all on the current tab through `activeTab` + `chrome.scripting.executeScript`:
  - the toolbar popup's "Mask brands in this video"
  - a right-click context-menu entry on a `<video>`
  - a keyboard shortcut
- **Permissions:** this needs no `<all_urls>` host permission, the minimal-permission setup. Embedded
  cross-origin player iframes may need an optional host permission, requested at that moment; v1 can
  skip them.
- **On request:**
  1. Inject the script and load the wasm and models.
  2. Mask the largest playing, visible video in that tab.
  3. Keep masking that video, including across YouTube's in-page navigation and ad/content switches,
     until the user turns it off or closes the tab.
- **Turning it off** removes the canvas and frees the GPU device, so the page is exactly as before.
- **Engine location:** it runs in the injected script, per frame on the page's main thread. The GPU work
  is async; the per-frame CPU work (segments, tracking, hulls) is ~1–2 ms. One WebGPU device and one
  model load per masked tab.

### 3.4 Models as files, not compiled in
- The final weights must be a drop-in. Classifier and segmenter weights are loaded at runtime from
  files in the extension package:
  - `models/segmenter.safetensors` + `segmenter.json`
  - `models/classifier/`: the `stage2_*` export, which is `student_arch.json`, safetensors and
    `head.json` with `not_branding_bias`
- The architecture stays in code. The segmenter is `s1`; the classifier is `s_plain` 1.6 M.
- Today the segmenter is burn-onnx with embedded weights. Making it load weights at runtime is part of
  the work. Native keeps its embedded default.

### 3.5 Frame scheduling and the frame-time target (decided)
- **Every presented frame gets a processed frame.** `requestVideoFrameCallback`. A frame arriving
  while one is in flight is held (one slot: a `VideoFrame` of it, the latest wins) and processed right
  after, so a slow full frame followed by a quick flow-only one keeps up with the video; a held frame
  replaced before its turn is dropped, so the picture never lags by more than one extra frame. With the
  whole-frame overlay, a frame that isn't processed leaves the previous processed frame on screen.
- **Frame-time target.** An options setting, default 16 ms (60 fps), adjustable from 8 to 33 ms. A
  controller adjusts the classifier budget live to meet it:
  - The budget is the most crops classified per frame (`max_classify_per_frame`), kept between 4 and 16.
    Crops past the budget wait for later frames: new tracks first, then the stalest re-checks, as
    native already does.
  - Above target, the budget drops; with headroom, it rises. Use a smoothed frame time (EMA) and
    hysteresis so it doesn't oscillate.
  - If the budget is at 4 and frames are still over target, process every other frame and carry masks
    by flow in between.
  - The popup shows the current frame time and budget.
  - This lives in the shared engine with the native `run2` defaults unchanged, so native can use the
    same controller with a flag.
- **One video per tab:** only the requested video is processed.

## 4. Product scope (decided)

- **Default when turned on:** mask every brand *and* unknown branding.
- **Options page:**
  - Per-brand allow list: a search box over the library brands, through the profile model (default
    mask, allow rules).
  - Unknown branding on/off.
  - Fill style: blur, pixelate or solid.
  - Frame-time target (§3.5).
  - Debug overlay toggle: boxes, brand names, frame time.
  - Settings live in `chrome.storage.sync`.
- **Popup:**
  - "Mask brands in this video" / stop.
  - Live status: masking, skipped (DRM), skipped (cross-origin), or no video.
  - Frame time and classifier budget.
- **Sites:** YouTube, including its ads, is first-class and tested. Any other same-origin `<video>` is
  best-effort. DRM video (Netflix and the like) can't be read by design: the popup says "protected video
  can't be masked".
- **No WebGPU, or no `subgroups`:** the popup says this browser or GPU can't run it and to use a
  current Chrome. No CPU fallback, and no code for one.
- **The deliverable** is a Chrome extension package that ends the project:
  - the unpacked `extension/` folder plus a packed `.zip`, built by one script
  - an install section in `extension/README.md`
  - a short privacy note: everything runs locally, nothing is sent anywhere
  - no store listing work, and nothing published

## 5. Testing

- **Native parity, the main gate.** The engine in Chrome must produce the same detections as native
  run2 on the same decoded frames, within float tolerance.
  - Use a fixed set of held-out ad clips decoded to frames, fed through `runImage` on still frames.
  - Compare boxes, brands and actions frame by frame.
- **Automated browser tests.**
  - Puppeteer driving real Chrome with WebGPU (headful on this machine) loads the unpacked extension.
  - On a local test page and a YouTube page:
    - the overlay appears
    - its geometry is right in normal, theater and fullscreen views
    - DRM and tainted videos are skipped cleanly
    - memory stays flat over 10 minutes
- **Performance.** ms/frame and dropped frames at 720p and 1080p, with the frame-time controller at 16
  and 33 ms targets, recorded in reports/web_extension.md.
- **GPU lock.** Every GPU test, browser tests included, runs under `with_gpu_lock` (scripts/_job.sh): wrap
  the Puppeteer run in it. If claudash is unreachable, stop and ask; don't use the directory lock alone.
- **Demo video.** A screen recording of YouTube with masking on, sent to the user.

## 6. The model swap at the end (what waits for training)

1. Copy the final segmenter and classifier exports into `extension/models/`, with the chosen
   not-branding bias in `head.json`.
2. Set the operating point (seg threshold, top-K, max classify, lock re-check) in one config file:
   `extension/models/config.json`, mirroring the native run2 flags.
3. Re-run the parity and browser tests; rebuild the package.

## 7. Constraints for the subagent

- **Code:**
  - Rust in Burn + CubeCL only, no WGSL; GPU-only, no CPU fallback paths.
  - Don't rewrite logic that exists natively: move it into the engine crate.
- **Workspace:**
  - Work in a git worktree on its own branch. Don't touch `data/`, running jobs, or the GPU without
    `with_gpu_lock`.
  - Long jobs go under the claudash relay.
- **Disk is fragile:**
  - Use one build target dir of your own (the worktree's `target/`). Ask before anything over ~10 GB.
  - No `timeout`-killed lock tests (memory: no-killed-lock-tests).
- **Records:** keep `decisions.md` updated, and write the measurements into reports/web_extension.md.
- **Stop and ask** before: publishing anything, changing native run2's output, adding a dependency
  outside the Rust/Burn/CubeCL/wasm-bindgen stack, or using a CPU fallback.
