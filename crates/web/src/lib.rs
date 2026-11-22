//! The stage-1 segmenter in the browser (spike for extension/): wasm-bindgen glue only. The
//! model, kernels and pre/post-processing are brandmask-segment's and brandmask-gpu's, the same
//! code the native app runs; this crate converts JS values and awaits the async variants
//! (browsers forbid blocking the thread).
//!
//! JS API:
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
