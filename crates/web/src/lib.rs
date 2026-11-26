//! brandmask in the browser (extension/): wasm-bindgen glue only. [`Engine`] is the whole run2
//! pipeline (crates/engine, the code native `run2` runs: segmenter, tracks, classifier, policy,
//! hulls, flow lock) plus the GPU masker, drawing the masked frame on a WebGPU canvas; models
//! are loaded from files at run time. [`Segmenter`] is the segmenter alone (bench page). The
//! models, kernels and pre/post-processing are the native crates'; this crate converts JS
//! values and awaits the async variants (browsers forbid blocking the thread).
//!
//! Engine JS API:
//! ```js
//! const eng = await Engine.create(segSafetensors, segJson, studentArch, studentSafetensors,
//!                                 headJson, headSafetensors, configJson);   // WebGPU device
//! eng.setProfile(profileJson);        // brandmask_policy::Profile as JSON (allow list, fill)
//! eng.setFrameTarget(16);             // frame-time controller target, ms (0 = off)
//! eng.attachCanvas(canvas);           // where processed frames are drawn (sized w x h by JS)
//! const f = await eng.process(video); // one frame: capture, engine, masker, draw
//! f.records                           // JSON array of detections.jsonl records
//! f.flow_only, f.budget, f.ema_ms, f.t_total ...
//! eng.frameDone(ms);                  // the whole frame's time, for the controller
//! eng.destroy();                      // frees the GPU device
//! ```
//!
//! Segmenter JS API:
//! ```js
//! const seg = await Segmenter.create();          // WebGPU device + embedded weights
//! const r = await seg.run(rgba, w, h);            // RGBA bytes of a w x h frame (w = 640 best)
//! r.width, r.height                               // net resolution (640 x h*640/w)
//! r.mask                                          // Uint8Array w*h, 255 = top-K segment pixel
//! r.boxes, r.scores                               // Uint32Array [x0,y0,x1,y1]*k (net px), Float32Array peak p
//! r.prob                                          // Uint8Array w*h, round(p * 255)
//! r.t_upload, r.t_gpu, r.t_post                   // ms: upload+convert, net+read-back, segments
//! ```

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use anyhow::Result;
use wasm_bindgen::prelude::*;

use brandmask_core::frame::{FrameRef, PixelFormat};
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_segment::{segments_mask, top_by_peak, SegNet, SegmentConfig, NET_FRAME_W};

#[wasm_bindgen]
extern "C" {
    /// `performance.now()` (window or worker).
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn perf_now() -> f64;
}

// Static constructors (`inventory` registrations in cubecl's IR / pliron) run once, here.
//
// Without an explicit call to `__wasm_call_ctors`, wasm-ld links the module "command-style": it
// wraps *every* export, wasm-bindgen's internal ones included (`__externref_table_alloc`, called
// for each JS object handed to Rust), in a call to all constructors. With ~80 WebGPU objects per
// frame (bind groups, command encoders, ...) that re-ran thousands of registrations per frame:
// ~180 ms of host time per frame on a desktop CPU, more than the GPU work. Referencing the
// symbol switches the linker to "reactor" linkage (no wrappers); `start` runs the constructors
// once at instantiation. See the `inventory` crate docs, "WebAssembly and constructors".
#[cfg(target_family = "wasm")]
unsafe extern "C" {
    fn __wasm_call_ctors();
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen(start)]
fn start() {
    // SAFETY: called once, by wasm-bindgen's init, before any other export.
    unsafe { __wasm_call_ctors() }
}

fn js_err(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

/// The browser's operating point (data/real_ads/models/seg_l6_aug.json): threshold 0.2, the 4
/// segments with the highest peak probability, 8-connected (no merge), at least 4 net pixels.
const THRESHOLD: f32 = 0.2;
const BUDGET: usize = 4;
const MIN_CELLS: f64 = 4.0;

#[wasm_bindgen]
pub struct Segmenter {
    /// Borrowed only between awaits (never across one), so several frames can be in flight.
    seg: RefCell<brandmask_segment::Segmenter>,
    ctx: Arc<GpuContext>,
    ops: GpuFrameOps,
    budget: Cell<usize>,
    min_cells: Cell<f64>,
    /// Profiling: wait for the GPU queue after the net, before the read-back, so `t_gpu`
    /// splits into `t_net` and `t_read` (costs one extra round trip per frame).
    split: Cell<bool>,
}

#[wasm_bindgen]
impl Segmenter {
    /// Requests the WebGPU adapter and device and uploads the embedded weights.
    pub async fn create() -> Result<Segmenter, JsError> {
        #[cfg(target_family = "wasm")]
        console_error_panic_hook::set_once();
        let ctx = Arc::new(GpuContext::new_async().await.map_err(js_err)?);
        let cfg = SegmentConfig { threshold: THRESHOLD, merge_px: 0, min_area_px: MIN_CELLS };
        let seg = brandmask_segment::Segmenter::new(ctx.clone(), cfg).map_err(js_err)?;
        Ok(Segmenter {
            seg: RefCell::new(seg),
            ops: GpuFrameOps::new(ctx.clone()),
            ctx,
            budget: Cell::new(BUDGET),
            min_cells: Cell::new(MIN_CELLS),
            split: Cell::new(false),
        })
    }

    /// Adapter name, backend and type.
    pub fn describe(&self) -> String {
        self.ctx.describe()
    }

    /// Changes the operating point: probability threshold, segments kept per frame, smallest
    /// segment (net pixels).
    pub fn configure(&self, threshold: f32, budget: usize, min_cells: f64) {
        self.seg.borrow_mut().cfg.threshold = threshold;
        self.budget.set(budget);
        self.min_cells.set(min_cells);
    }

    /// Profiling switch: split `t_gpu` into `t_net` (net done on the GPU) and `t_read`.
    #[wasm_bindgen(js_name = setSplit)]
    pub fn set_split(&self, on: bool) {
        self.split.set(on);
    }

    /// Correctness check (test/bench.html): the net's output on the exporter's hash input
    /// (crates/segment/tests/segmenter.rs `hash_input`), to compare with model/reference.json.
    #[wasm_bindgen(js_name = netOnHashInput)]
    pub async fn net_on_hash_input(&self) -> Result<Vec<f32>, JsError> {
        let ctx = &self.ctx;
        let net = brandmask_segment::BurnSegNet::new(ctx).map_err(js_err)?;
        let (w, h) = net.size();
        let n = (w * h) as usize;
        let hash: Vec<f32> = (0..3 * n as u64).map(|i| ((((i * 2654435761) & 0xFFFF_FFFF) >> 13) & 255) as f32 / 255.0 - 0.5).collect();
        let input = net.new_input().map_err(js_err)?;
        ctx.write(&input.buffer.handle, &hash);
        let out = net.run(input).map_err(js_err)?;
        ctx.read_async(&out.handle, n).await.map_err(js_err)
    }

    /// One frame: RGBA bytes of a `w` x `h` frame (row-major, no padding). The GPU work and
    /// the read-back are queued before the first await, so a caller may submit the next frame
    /// before awaiting this one (pipelining: frame N+1's net runs while frame N is read back
    /// and post-processed).
    pub async fn run(&self, rgba: Vec<u8>, w: u32, h: u32) -> Result<FrameResult, JsError> {
        let t0 = perf_now();
        let frame = FrameRef::packed(w, h, PixelFormat::Rgba8, &rgba).map_err(js_err)?;
        let rgb = self.ops.upload_frame(&frame).map_err(js_err)?;
        self.segment(rgb, t0).await.map_err(js_err)
    }

    /// [`Segmenter::run`] on an image the browser holds, copied on the GPU (no getImageData,
    /// no CPU copy of the pixels): an `HTMLVideoElement` (its current frame), a `VideoFrame`,
    /// an `ImageBitmap`, an `HTMLCanvasElement`, an `OffscreenCanvas`, an `HTMLImageElement` or
    /// `ImageData`, at its own resolution (the GPU area-downscales it to the net, like native).
    ///
    /// The caller must make sure the source is readable: a cross-origin (tainted) source, or a
    /// video without a decoded frame (`readyState < 2`), makes the browser throw inside the
    /// copy, which aborts the module.
    #[wasm_bindgen(js_name = runImage)]
    pub async fn run_image(&self, source: JsValue) -> Result<FrameResult, JsError> {
        let t0 = perf_now();
        let rgb = self.upload_image(source)?;
        self.segment(rgb, t0).await.map_err(js_err)
    }
}

/// The JS image object as a WebGPU external image source.
#[cfg(target_family = "wasm")]
fn external_source(v: JsValue) -> Result<wgpu::ExternalImageSource, JsError> {
    use wasm_bindgen::JsCast;
    use wgpu::ExternalImageSource as S;
    let v = match v.dyn_into::<web_sys::HtmlVideoElement>() {
        Ok(x) => return Ok(S::HTMLVideoElement(x)),
        Err(v) => v,
    };
    let v = match v.dyn_into::<web_sys::VideoFrame>() {
        Ok(x) => return Ok(S::VideoFrame(x)),
        Err(v) => v,
    };
    let v = match v.dyn_into::<web_sys::ImageBitmap>() {
        Ok(x) => return Ok(S::ImageBitmap(x)),
        Err(v) => v,
    };
    let v = match v.dyn_into::<web_sys::HtmlCanvasElement>() {
        Ok(x) => return Ok(S::HTMLCanvasElement(x)),
        Err(v) => v,
    };
    let v = match v.dyn_into::<web_sys::OffscreenCanvas>() {
        Ok(x) => return Ok(S::OffscreenCanvas(x)),
        Err(v) => v,
    };
    let v = match v.dyn_into::<web_sys::HtmlImageElement>() {
        Ok(x) => return Ok(S::HTMLImageElement(x)),
        Err(v) => v,
    };
    match v.dyn_into::<web_sys::ImageData>() {
        Ok(x) => Ok(S::ImageData(x)),
        Err(_) => Err(JsError::new("runImage: not a video, VideoFrame, ImageBitmap, canvas, image or ImageData")),
    }
}

impl Segmenter {
    #[cfg(target_family = "wasm")]
    fn upload_image(&self, source: JsValue) -> Result<brandmask_gpu::GpuRgb, JsError> {
        self.ops.upload_external(external_source(source)?).map_err(js_err)
    }

    #[cfg(not(target_family = "wasm"))]
    fn upload_image(&self, _: JsValue) -> Result<brandmask_gpu::GpuRgb, JsError> {
        Err(JsError::new("runImage is browser-only"))
    }

    /// Net, read-back and segments of an uploaded frame (`t0`: when its upload started).
    async fn segment(&self, rgb: brandmask_gpu::GpuRgb, t0: f64) -> Result<FrameResult> {
        let (w, h) = (rgb.w, rgb.h);
        let t1 = perf_now();
        let (buf, (nw, nh), words) = self.seg.borrow().infer(&rgb)?;
        drop(rgb);
        let t_queue = perf_now() - t1;
        let mut t_net = f64::NAN;
        if self.split.get() {
            self.ctx.client.sync().await.map_err(|e| anyhow::anyhow!("GPU sync: {e:?}"))?;
            t_net = perf_now() - t1;
        }
        let packed: Vec<u32> = self.ctx.read_async(&buf, 2 * words as usize).await?;
        let (prob, raw_mask) = brandmask_segment::unpack_maps(&packed, (nw, nh), words);
        let t2 = perf_now();
        let mut seg = self.seg.borrow_mut();
        // min_area_px is in frame pixels: MIN_CELLS net pixels at this frame's scale.
        let scale = w as f64 / NET_FRAME_W as f64;
        seg.cfg.min_area_px = self.min_cells.get() * scale * scale;
        let out = seg.segments_of(w, h, prob, raw_mask);
        let top = top_by_peak(out.segments, self.budget.get());
        let mask = segments_mask(&top, nw, nh).into_raw();
        let boxes = top.iter().flat_map(|s| s.cells).collect();
        let scores = top.iter().map(|s| s.max_prob).collect();
        let t3 = perf_now();
        Ok(FrameResult { width: nw, height: nh, mask, prob: out.prob.into_raw(), boxes, scores, t_upload: t1 - t0, t_gpu: t2 - t1, t_queue, t_net, t_post: t3 - t2 })
    }
}

/// One frame's result at net resolution.
#[wasm_bindgen(getter_with_clone)]
pub struct FrameResult {
    pub width: u32,
    pub height: u32,
    /// 255 on the pixels of the kept (top-K) segments.
    pub mask: Vec<u8>,
    /// round(p * 255).
    pub prob: Vec<u8>,
    /// [x0, y0, x1, y1) per kept segment, net pixels, best first.
    pub boxes: Vec<u32>,
    /// Peak probability per kept segment.
    pub scores: Vec<f32>,
    pub t_upload: f64,
    pub t_gpu: f64,
    /// Host time queuing the net and the post kernel (part of `t_gpu`).
    pub t_queue: f64,
    /// With `setSplit(true)`: upload end to net done (NaN otherwise); read-back = t_gpu - t_net.
    pub t_net: f64,
    pub t_post: f64,
}

/// Self-test of the optical flow on this device (bench / parity pages): a smooth texture
/// shifted by (3.5, -2.25) px at 640x360; returns JSON `[[dx, dy, err, min_eig, ok], ...]` for
/// 20 points (native: crates/gpu flow tests).
#[wasm_bindgen(js_name = flowSelfTest)]
pub async fn flow_self_test() -> Result<String, JsError> {
    let ctx = Arc::new(GpuContext::new_async().await.map_err(js_err)?);
    let ops = GpuFrameOps::new(ctx.clone());
    let flow = brandmask_gpu::GpuFlow::new(ctx, brandmask_gpu::FlowConfig::default());
    let tex = |ox: f32, oy: f32| {
        image::GrayImage::from_fn(640, 360, |x, y| {
            let (x, y) = (x as f32 - ox, y as f32 - oy);
            let v = 128.0 + 40.0 * (x * 0.21 + 1.3).sin() * (y * 0.17 + 0.4).cos() + 35.0 * (x * 0.07 - y * 0.11 + 2.1).sin() + 25.0 * ((x + 2.0 * y) * 0.31).sin();
            image::Luma([v.clamp(0.0, 255.0).round() as u8])
        })
    };
    let prev = flow.pyramid(&ops.upload_gray(&tex(0.0, 0.0)));
    let cur = flow.pyramid(&ops.upload_gray(&tex(3.5, -2.25)));
    let pts: Vec<[f32; 2]> = (0..20).map(|i| [260.0 + 10.0 * (i % 5) as f32, 150.0 + 15.0 * (i / 5) as f32]).collect();
    let r = flow.track_async(&prev, &cur, &pts).await.map_err(js_err)?;
    let v: Vec<[f32; 5]> = r.iter().map(|f| [f.dx, f.dy, f.err, f.min_eig, f.ok as u32 as f32]).collect();
    serde_json::to_string(&v).map_err(|e| JsError::new(&e.to_string()))
}

/// The run2 engine on WebGPU with its own device (see the module docs).
#[wasm_bindgen]
pub struct Engine {
    models: brandmask_engine::Models,
    /// The convolution paths the warm-up timed and kept.
    conv: brandmask_engine::ConvChoice,
    /// Borrowed across awaits by [`Engine::process`] only (one frame at a time: `busy`).
    engine: RefCell<brandmask_engine::Engine>,
    profile: RefCell<brandmask_policy::Profile>,
    timer: brandmask_core::timing::StageTimer,
    #[cfg(target_family = "wasm")]
    canvas: RefCell<Option<brandmask_gpu::CanvasSurface>>,
    busy: Cell<bool>,
    /// Settings changed while a frame was in flight, applied before the next one.
    pending_target: Cell<Option<f64>>,
    pending_reset: Cell<bool>,
    destroyed: Cell<bool>,
}

#[wasm_bindgen]
impl Engine {
    /// Requests the WebGPU device, loads the models from the given file contents (an export's
    /// `segmenter.safetensors` + `segmenter.json`, the classifier's `student_arch.json`,
    /// `student.safetensors`, `head.json`, `head.safetensors`) and the operating point
    /// (`config.json`), and warms the networks up.
    #[allow(clippy::too_many_arguments)]
    pub async fn create(seg_safetensors: Vec<u8>, seg_json: String, student_arch: String, student: Vec<u8>, head_json: String, head: Vec<u8>, config_json: String) -> Result<Engine, JsError> {
        #[cfg(target_family = "wasm")]
        console_error_panic_hook::set_once();
        let cfg = brandmask_engine::RunConfig::parse(&config_json).map_err(js_err)?;
        let opts = cfg.engine_options().map_err(js_err)?;
        let ctx = Arc::new(GpuContext::new_async().await.map_err(js_err)?);
        let segmenter = brandmask_segment::Segmenter::from_export(ctx.clone(), &seg_safetensors, &seg_json, opts.segment.clone()).map_err(js_err)?;
        let gpu = brandmask_classify::BurnGpu::new(ctx.clone()).map_err(js_err)?;
        let cls = brandmask_classify::Classifier::from_bytes(&gpu, &student_arch, student, &head_json, head).map_err(js_err)?;
        let models = brandmask_engine::Models::new(ctx, segmenter, gpu, cls);
        let conv = models.warm_up_async(&perf_now).await.map_err(js_err)?;
        let engine = brandmask_engine::Engine::new(opts, 30.0, Box::new(perf_now));
        Ok(Engine {
            models,
            conv,
            engine: RefCell::new(engine),
            profile: RefCell::new(brandmask_policy::Profile::default()),
            timer: Default::default(),
            #[cfg(target_family = "wasm")]
            canvas: RefCell::new(None),
            busy: Cell::new(false),
            pending_target: Cell::new(None),
            pending_reset: Cell::new(false),
            destroyed: Cell::new(false),
        })
    }

    /// The convolution paths the warm-up chose (JSON: the classifier's `mode` and `ms` per
    /// candidate; `segmenter_kernel` and `segmenter_ms` for Burn's graph and the kernel).
    #[wasm_bindgen(js_name = convChoice)]
    pub fn conv_choice(&self) -> String {
        let c = &self.conv;
        serde_json::json!({ "mode": format!("{:?}", c.mode), "ms": c.ms.iter().map(|(m, t)| (format!("{m:?}"), *t)).collect::<std::collections::BTreeMap<_, _>>(), "segmenter_kernel": c.seg_kernel, "segmenter_ms": { "burn": c.seg_ms[0], "kernel": c.seg_ms[1] } }).to_string()
    }

    /// Span profiling of the frame path on (`brandmask_gpu::profile`, clock `performance.now()`)
    /// or off.
    #[wasm_bindgen(js_name = setProfiling)]
    pub fn set_profiling(&self, on: bool) {
        fn clock() -> f64 {
            perf_now()
        }
        brandmask_gpu::profile::enable(on.then_some(clock as fn() -> f64));
    }

    /// The spans recorded since the last call (JSON array of `[name, start_ms, end_ms]`).
    #[wasm_bindgen(js_name = takeSpans)]
    pub fn take_spans(&self) -> String {
        let v: Vec<(&str, f64, f64)> = brandmask_gpu::profile::take().into_iter().map(|s| (s.name, s.start, s.end)).collect();
        serde_json::to_string(&v).unwrap_or_default()
    }

    /// Adapter name, backend and type.
    pub fn describe(&self) -> String {
        self.models.ctx.describe()
    }

    /// The policy: a `brandmask_policy::Profile` as JSON (`{"default": "mask", "fill": {"mode":
    /// "blur_mean", ...}, "rule": [{"action": "allow", "brand": "nike"}]}`).
    #[wasm_bindgen(js_name = setProfile)]
    pub fn set_profile(&self, json: &str) -> Result<(), JsError> {
        let p: brandmask_policy::Profile = serde_json::from_str(json).map_err(|e| JsError::new(&format!("profile: {e}")))?;
        p.validate().map_err(js_err)?;
        *self.profile.borrow_mut() = p;
        Ok(())
    }

    /// The brands the classifier knows (JSON array of slugs), for the options page.
    pub fn brands(&self) -> String {
        serde_json::to_string(&self.models.cls.head.labels.brands).unwrap_or_default()
    }

    /// The frame-time controller's target in ms (8-33); 0 or less turns it off (the fixed
    /// `max_classify` of config.json).
    #[wasm_bindgen(js_name = setFrameTarget)]
    pub fn set_frame_target(&self, ms: f64) {
        self.pending_target.set(Some(ms));
    }

    /// Forgets all tracks (seek, a new video source).
    pub fn reset(&self) {
        self.pending_reset.set(true);
    }

    /// The canvas processed frames are drawn on. Its width and height must be the video's.
    #[wasm_bindgen(js_name = attachCanvas)]
    pub fn attach_canvas(&self, canvas: JsValue) -> Result<(), JsError> {
        self.attach(canvas)
    }

    /// One frame of `source` (a `<video>`, `VideoFrame`, `ImageBitmap`, canvas, image or
    /// `ImageData`; it must be readable, see [`Segmenter::run_image`]): copied on the GPU, run
    /// through the engine, masked and filled, and drawn on the attached canvas (if any).
    pub async fn process(&self, source: JsValue) -> Result<EngineFrame, JsError> {
        if self.destroyed.get() {
            return Err(JsError::new("engine destroyed"));
        }
        if self.busy.replace(true) {
            return Err(JsError::new("a frame is still in flight"));
        }
        let r = self.process_inner(source).await;
        self.busy.set(false);
        r
    }

    /// The whole frame's time in ms (capture to drawn, as the page measures it), for the
    /// frame-time controller.
    #[wasm_bindgen(js_name = frameDone)]
    pub fn frame_done(&self, ms: f64) {
        if let Ok(mut e) = self.engine.try_borrow_mut() {
            e.frame_done(ms);
        }
    }

    /// Accumulated stage times (JSON: stage -> {ms, calls}).
    pub fn stages(&self) -> String {
        serde_json::to_string(&self.timer.snapshot()).unwrap_or_default()
    }

    /// Frees the GPU device (turning masking off). The engine is unusable afterwards.
    pub fn destroy(&self) {
        self.destroyed.set(true);
        #[cfg(target_family = "wasm")]
        {
            self.canvas.borrow_mut().take();
            self.models.ctx.destroy();
        }
    }
}

impl Engine {
    #[cfg(target_family = "wasm")]
    fn attach(&self, canvas: JsValue) -> Result<(), JsError> {
        use wasm_bindgen::JsCast;
        let target = match canvas.dyn_into::<web_sys::HtmlCanvasElement>() {
            Ok(c) => wgpu::SurfaceTarget::Canvas(c),
            Err(v) => match v.dyn_into::<web_sys::OffscreenCanvas>() {
                Ok(c) => wgpu::SurfaceTarget::OffscreenCanvas(c),
                Err(_) => return Err(JsError::new("attachCanvas: not a canvas")),
            },
        };
        *self.canvas.borrow_mut() = Some(self.models.ctx.canvas_surface(target).map_err(js_err)?);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn attach(&self, _: JsValue) -> Result<(), JsError> {
        Err(JsError::new("attachCanvas is browser-only"))
    }

    #[cfg(target_family = "wasm")]
    fn upload(&self, source: JsValue) -> Result<brandmask_gpu::GpuRgb, JsError> {
        self.models.ops.upload_external(external_source(source)?).map_err(js_err)
    }

    #[cfg(not(target_family = "wasm"))]
    fn upload(&self, _: JsValue) -> Result<brandmask_gpu::GpuRgb, JsError> {
        Err(JsError::new("process is browser-only"))
    }

    async fn process_inner(&self, source: JsValue) -> Result<EngineFrame, JsError> {
        let t0 = perf_now();
        let mut engine = self.engine.borrow_mut();
        if let Some(t) = self.pending_target.take() {
            engine.set_frame_target((t > 0.0).then_some(t));
        }
        if self.pending_reset.replace(false) {
            engine.reset();
        }
        let profile = self.profile.borrow().clone();
        let rgb = self.upload(source)?;
        let t1 = perf_now();
        brandmask_gpu::profile::record("upload", t0);
        let out = engine.frame(&self.models, &rgb, &profile, &self.timer).await.map_err(js_err)?;
        let t2 = perf_now();
        brandmask_gpu::profile::record("engine", t1);
        #[cfg(target_family = "wasm")]
        if let Some(canvas) = self.canvas.borrow_mut().as_mut() {
            let (buf, stride) = self.models.masker.render_rgba(&rgb, &out.jobs).map_err(js_err)?;
            self.models.ctx.present(canvas, &buf, rgb.w, rgb.h, stride).map_err(js_err)?;
        }
        let t3 = perf_now();
        brandmask_gpu::profile::record("render+present", t2);
        let masked = out.records.iter().filter(|r| r.action.masks()).count() as u32;
        Ok(EngineFrame {
            width: rgb.w,
            height: rgb.h,
            records: serde_json::to_string(&out.records).map_err(|e| JsError::new(&e.to_string()))?,
            masked,
            classified: out.classified as u32,
            flow_only: out.flow_only,
            budget: engine.classify_budget() as u32,
            ema_ms: engine.controller().and_then(|c| c.ema_ms()).unwrap_or(f64::NAN),
            alternating: engine.controller().is_some_and(|c| c.alternating()),
            t_upload: t1 - t0,
            t_engine: t2 - t1,
            t_render: t3 - t2,
            t_total: t3 - t0,
        })
    }
}

/// One processed frame.
#[wasm_bindgen(getter_with_clone)]
pub struct EngineFrame {
    pub width: u32,
    pub height: u32,
    /// JSON array of this frame's detection records (the lines of native detections.jsonl).
    pub records: String,
    /// Records that are masked.
    pub masked: u32,
    /// Crops classified this frame.
    pub classified: u32,
    /// Frame-time controller: this frame was flow-only (no segmenter or classifier).
    pub flow_only: bool,
    /// Most crops the next frame may classify.
    pub budget: u32,
    /// Smoothed time of a full frame (ms; NaN without the controller).
    pub ema_ms: f64,
    /// Every other frame is flow-only (the budget is at its minimum).
    pub alternating: bool,
    /// ms: capture + upload, engine (segmenter, classifier, flow, CPU work), mask + draw, total.
    pub t_upload: f64,
    pub t_engine: f64,
    pub t_render: f64,
    pub t_total: f64,
}
