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

use std::sync::Arc;

use anyhow::Result;
use wasm_bindgen::prelude::*;

use brandmask_core::frame::{FrameRef, PixelFormat};
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_segment::{segments_mask, top_by_peak, SegmentConfig, NET_FRAME_W};

#[wasm_bindgen]
extern "C" {
    /// `performance.now()` (window or worker).
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn perf_now() -> f64;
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
    seg: brandmask_segment::Segmenter,
    ops: GpuFrameOps,
    budget: usize,
    min_cells: f64,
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
        Ok(Segmenter { seg, ops: GpuFrameOps::new(ctx), budget: BUDGET, min_cells: MIN_CELLS })
    }

    /// Adapter name, backend and type.
    pub fn describe(&self) -> String {
        self.seg.ctx().describe()
    }

    /// Changes the operating point: probability threshold, segments kept per frame, smallest
    /// segment (net pixels).
    pub fn configure(&mut self, threshold: f32, budget: usize, min_cells: f64) {
        self.seg.cfg.threshold = threshold;
        self.budget = budget;
        self.min_cells = min_cells;
    }

    /// One frame: RGBA bytes of a `w` x `h` frame (row-major, no padding).
    pub async fn run(&mut self, rgba: Vec<u8>, w: u32, h: u32) -> Result<FrameResult, JsError> {
        self.run_inner(&rgba, w, h).await.map_err(js_err)
    }
}

impl Segmenter {
    async fn run_inner(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<FrameResult> {
        let t0 = perf_now();
        let frame = FrameRef::packed(w, h, PixelFormat::Rgba8, rgba)?;
        let rgb = self.ops.upload_frame(&frame)?;
        let t1 = perf_now();
        let (prob, raw_mask) = self.seg.maps_async(&rgb).await?;
        let t2 = perf_now();
        // min_area_px is in frame pixels: MIN_CELLS net pixels at this frame's scale.
        let scale = w as f64 / NET_FRAME_W as f64;
        self.seg.cfg.min_area_px = self.min_cells * scale * scale;
        let (nw, nh) = (prob.width(), prob.height());
        let out = self.seg.segments_of(w, h, prob, raw_mask);
        let top = top_by_peak(out.segments, self.budget);
        let mask = segments_mask(&top, nw, nh).into_raw();
        let boxes = top.iter().flat_map(|s| s.cells).collect();
        let scores = top.iter().map(|s| s.max_prob).collect();
        let t3 = perf_now();
        Ok(FrameResult { width: nw, height: nh, mask, prob: out.prob.into_raw(), boxes, scores, t_upload: t1 - t0, t_gpu: t2 - t1, t_post: t3 - t2 })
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
    pub t_post: f64,
}
