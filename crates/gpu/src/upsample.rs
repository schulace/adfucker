//! Edge-aware, coverage-preserving upsampling of a low-resolution mask alpha to the frame's
//! resolution, guided by the full-resolution RGB frame.
//!
//! Detection, tracking and region drawing can run at a working resolution (e.g. 640x360 or
//! 1280x720); this turns the low-res alpha into a full-res alpha in three passes recorded into
//! the caller's encoder (no host round trips):
//!
//! 1. `upsample_prep` (per low-res cell): the cell's area-average guide colour, and a flag for
//!    "the 5x5 cells around this one have one alpha value".
//! 2. `upsample_edge` (per full-res pixel): flagged cells are copied (almost the whole frame).
//!    In the band around the low-res boundary:
//!    - *base*: bilinear over the pixel's cell between corner values that are each the max of
//!      the 4 cells sharing the corner. Fully covered cells stay 255; a step gets a smooth,
//!      monotone one-cell ramp outwards (where the guide has no edge, this is the output).
//!    - *snap*: a two-colour model of the 5x5 window (tent-weighted inside / outside mean
//!      colours, weighted by the cell alphas). Where the populations are clearly separated
//!      (contrast and Fisher ratio), the pixel's alpha is its position between the two colours
//!      (nearest-mean, = linear coverage on an anti-aliased edge), blended with base by that
//!      confidence. This moves the boundary onto the guide's real edge, inward or outward.
//!    - *cap*: snapping reaches at most one cell past the low-res mask (ramping out over the
//!      next), so colour-alike background further out is not swallowed.
//!    - *floor*: 255 wherever the pixel overlaps a fully covered low-res cell: a pixel whose
//!      parent cell was inside the mask is never uncovered.
//! 3. `upsample_grow` (optional, default 1 px): max filter, so the anti-aliased edge pixels
//!    the snap left partly covered become fully covered (errors fall on covering too much).
//!
//! Any scale factor works (integer or not, different in x and y); the low-res alpha must not
//! be larger than the guide.

use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};

use crate::context::GpuContext;
use crate::frame::{GpuGray, GpuRgb};

/// Per-word kernels: 256 invocations per group, folded into y past this many groups.
const WORDS_PER_GROUP: u32 = 256;
const MAX_GROUPS_X: u32 = 65535;

#[derive(Clone, Debug)]
pub struct UpsampleConfig {
    /// Euclidean RGB distance (0..441) between the window's inside and outside mean colours
    /// where snapping starts, and where it is at full strength.
    pub contrast: [f32; 2],
    /// Fisher ratio sep^2 / (var_in + var_out + noise^2) where snapping starts / is full. Low
    /// when either side is itself multi-coloured (texture, or an edge inside the mask), which
    /// keeps the conservative base there.
    pub fisher: [f32; 2],
    /// Expected per-pixel colour noise (Euclidean RGB) in the Fisher ratio.
    pub noise: f32,
    /// Final full-res max-filter radius (0 = none).
    pub grow_px: u32,
}

impl Default for UpsampleConfig {
    fn default() -> Self {
        UpsampleConfig { contrast: [16.0, 32.0], fisher: [1.5, 4.0], noise: 8.0, grow_px: 1 }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrepParams {
    gw: u32,
    gh: u32,
    lw: u32,
    lh: u32,
    fx: f32,
    fy: f32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeParams {
    gw: u32,
    gh: u32,
    lw: u32,
    lh: u32,
    sx: f32,
    sy: f32,
    noise2: f32,
    _pad: f32,
    contrast_lo: f32,
    contrast_hi: f32,
    fisher_lo: f32,
    fisher_hi: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GrowParams {
    w: u32,
    h: u32,
    r: i32,
    _pad: u32,
}

fn word_groups(words: u64) -> (u32, u32) {
    let groups = words.div_ceil(WORDS_PER_GROUP as u64) as u32;
    (groups.min(MAX_GROUPS_X), groups.div_ceil(MAX_GROUPS_X).max(1))
}

/// Edge-aware low-res -> full-res mask alpha upsampler (see the module docs).
///
/// Bench body for `crates/cli/benches/pipeline.rs` (uses its `gpu()` / `frame_ops()`
/// helpers; add `bench_mask_upsample` to `criterion_group!`). It waits for the GPU instead of
/// reading back, so it times the three dispatches (plus per-call buffer allocation):
///
/// ```ignore
/// fn bench_mask_upsample(c: &mut Criterion) {
///     use brandmask_gpu::{wgpu, GpuMaskUpsampler, UpsampleConfig};
///     use image::{GrayImage, Luma, Rgb, RgbImage};
///     let ops = frame_ops();
///     let up = GpuMaskUpsampler::new(gpu(), UpsampleConfig::default());
///     // 1440p guide with a 600x300 px logo-coloured block; low-res alpha covering it.
///     let logo = |x: u32, y: u32| (800..1400).contains(&x) && (500..800).contains(&y);
///     let guide = RgbImage::from_fn(2560, 1440, |x, y| if logo(x, y) { Rgb([220, 30, 30]) } else { Rgb([60, 90, 140]) });
///     let g = ops.upload_rgb(&guide);
///     let mut grp = c.benchmark_group("mask_upsample_to_1440p");
///     for (lw, lh) in [(640u32, 360u32), (1280, 720)] {
///         let s = 2560 / lw;
///         let low = GrayImage::from_fn(lw, lh, |x, y| Luma([if logo(x * s + s / 2, y * s + s / 2) { 255 } else { 0 }]));
///         let l = ops.upload_gray(&low);
///         grp.bench_function(format!("from_{lw}x{lh}"), |b| {
///             b.iter(|| {
///                 let mut enc = ops.encoder();
///                 let out = up.upsample(&mut enc, &g, &l).unwrap();
///                 ops.submit(enc);
///                 ops.ctx().device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
///                 black_box(out)
///             })
///         });
///     }
///     grp.finish();
/// }
/// ```
pub struct GpuMaskUpsampler {
    ctx: Arc<GpuContext>,
    cfg: UpsampleConfig,
    prep: wgpu::ComputePipeline,
    edge: wgpu::ComputePipeline,
    grow: wgpu::ComputePipeline,
}

impl GpuMaskUpsampler {
    pub fn new(ctx: Arc<GpuContext>, cfg: UpsampleConfig) -> GpuMaskUpsampler {
        GpuMaskUpsampler {
            prep: ctx.pipeline("upsample-prep", include_str!("shaders/upsample_prep.wgsl")),
            edge: ctx.pipeline("upsample-edge", include_str!("shaders/upsample_edge.wgsl")),
            grow: ctx.pipeline("upsample-grow", include_str!("shaders/upsample_grow.wgsl")),
            cfg,
            ctx,
        }
    }

    pub fn config(&self) -> &UpsampleConfig {
        &self.cfg
    }

    fn dispatch(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], groups: (u32, u32)) {
        let bg = self.ctx.bind_group(pipe, buffers);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("upsample"), timestamp_writes: None });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    /// Records the upsampling of `low` (alpha 0..255, any size up to the guide's) to the
    /// guide's resolution into `enc`; returns the full-res alpha (valid once `enc` is
    /// submitted).
    pub fn upsample(&self, enc: &mut wgpu::CommandEncoder, guide: &GpuRgb, low: &GpuGray) -> Result<GpuGray> {
        let (gw, gh, lw, lh) = (guide.w, guide.h, low.w, low.h);
        if lw == 0 || lh == 0 || lw > gw || lh > gh {
            bail!("upsample: low-res alpha {lw}x{lh} for a {gw}x{gh} guide");
        }
        let ctx = &self.ctx;
        let cells = ctx.storage_rw("upsample-cells", lw as u64 * lh as u64 * 4);
        let pp = ctx.uniform("upsample-prep-params", &PrepParams { gw, gh, lw, lh, fx: gw as f32 / lw as f32, fy: gh as f32 / lh as f32, _pad: [0; 2] });
        self.dispatch(enc, &self.prep, &[&pp, &guide.buf, &low.buf, &cells], (lw.div_ceil(16), lh.div_ceil(16)));

        let words = (gw as u64 * gh as u64).div_ceil(4);
        let c = &self.cfg;
        let ep = ctx.uniform(
            "upsample-edge-params",
            &EdgeParams {
                gw,
                gh,
                lw,
                lh,
                sx: lw as f32 / gw as f32,
                sy: lh as f32 / gh as f32,
                noise2: c.noise * c.noise,
                _pad: 0.0,
                contrast_lo: c.contrast[0],
                contrast_hi: c.contrast[1].max(c.contrast[0] + 1e-3),
                fisher_lo: c.fisher[0],
                fisher_hi: c.fisher[1].max(c.fisher[0] + 1e-3),
            },
        );
        let edge = GpuGray { w: gw, h: gh, buf: ctx.storage_rw("upsample-alpha", words * 4) };
        self.dispatch(enc, &self.edge, &[&ep, &guide.buf, &low.buf, &cells, &edge.buf], word_groups(words));
        if c.grow_px == 0 {
            return Ok(edge);
        }
        let out = GpuGray { w: gw, h: gh, buf: ctx.storage_rw("upsample-grown", words * 4) };
        let gp = ctx.uniform("upsample-grow-params", &GrowParams { w: gw, h: gh, r: c.grow_px as i32, _pad: 0 });
        self.dispatch(enc, &self.grow, &[&gp, &edge.buf, &out.buf], word_groups(words));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::GpuFrameOps;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    const IN: [f32; 3] = [200.0, 40.0, 30.0];
    const OUT: [f32; 3] = [40.0, 90.0, 160.0];

    struct Rig {
        ops: GpuFrameOps,
    }

    impl Rig {
        fn new() -> Rig {
            Rig { ops: GpuFrameOps::new(Arc::new(GpuContext::new().expect("GPU adapter"))) }
        }

        fn run(&self, cfg: UpsampleConfig, guide: &RgbImage, low: &GrayImage) -> GrayImage {
            let up = GpuMaskUpsampler::new(self.ops.ctx().clone(), cfg);
            let g = self.ops.upload_rgb(guide);
            let l = self.ops.upload_gray(low);
            let mut enc = self.ops.encoder();
            let out = up.upsample(&mut enc, &g, &l).unwrap();
            self.ops.submit(enc);
            self.ops.read_gray(&out).unwrap()
        }
    }

    fn cfg(grow_px: u32) -> UpsampleConfig {
        UpsampleConfig { grow_px, ..Default::default() }
    }

    /// Fraction of the unit pixel at (x, y) inside `inside(u, v)`, by 16x16 supersampling
    /// (exact for the axis-aligned edges used, to 1/16, and close for diagonal ones).
    fn coverage(x0: f64, y0: f64, w: f64, h: f64, inside: &dyn Fn(f64, f64) -> bool) -> f64 {
        let n = 16;
        let mut c = 0;
        for j in 0..n {
            for i in 0..n {
                if inside(x0 + (i as f64 + 0.5) / n as f64 * w, y0 + (j as f64 + 0.5) / n as f64 * h) {
                    c += 1;
                }
            }
        }
        c as f64 / (n * n) as f64
    }

    /// Two flat colours, anti-aliased by area at the region boundary.
    fn guide(w: u32, h: u32, inside: &dyn Fn(f64, f64) -> bool) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let f = coverage(x as f64, y as f64, 1.0, 1.0, inside) as f32;
            Rgb([0, 1, 2].map(|k| (IN[k] * f + OUT[k] * (1.0 - f)).round() as u8))
        })
    }

    /// The region's exact area coverage of each low-res cell (cell = scale x scale full px).
    fn low_coverage(lw: u32, lh: u32, sx: f64, sy: f64, inside: &dyn Fn(f64, f64) -> bool) -> GrayImage {
        GrayImage::from_fn(lw, lh, |x, y| Luma([(coverage(x as f64 * sx, y as f64 * sy, sx, sy, inside) * 255.0).round() as u8]))
    }

    /// Every full-res pixel overlapping a fully covered low-res cell is 255.
    fn assert_interior_kept(low: &GrayImage, out: &GrayImage, sx: f64, sy: f64) {
        for (x, y, p) in out.enumerate_pixels() {
            let cx0 = (x as f64 / sx).floor() as u32;
            let cx1 = (((x + 1) as f64 / sx).ceil() as u32 - 1).min(low.width() - 1);
            let cy0 = (y as f64 / sy).floor() as u32;
            let cy1 = (((y + 1) as f64 / sy).ceil() as u32 - 1).min(low.height() - 1);
            let full = (cy0..=cy1).any(|cy| (cx0..=cx1).any(|cx| low.get_pixel(cx, cy)[0] == 255));
            if full {
                assert_eq!(p[0], 255, "({x}, {y}) overlaps a fully covered cell");
            }
        }
    }

    /// Where along row `y` the alpha crosses 128 (linear between pixel centres), scanning
    /// from the left; None if it never does.
    fn crossing(out: &GrayImage, y: u32) -> Option<f64> {
        (1..out.width()).find_map(|x| {
            let (a, b) = (out.get_pixel(x - 1, y)[0] as f64, out.get_pixel(x, y)[0] as f64);
            (a >= 128.0 && b < 128.0).then(|| x as f64 - 0.5 + (a - 128.0) / (a - b))
        })
    }

    #[test]
    fn vertical_edge_snaps_to_the_guide_at_integer_and_fractional_scales() {
        let rig = Rig::new();
        // (full w, low w, edge x): 2x, 4x, 2.25x (full px per cell), edge mid-cell.
        for (gw, lw, e) in [(96u32, 48u32, 41.3f64), (96, 24, 50.6), (144, 64, 61.7), (144, 64, 58.1)] {
            let (gh, lh) = (gw / 2, lw / 2);
            let (sx, sy) = (gw as f64 / lw as f64, gh as f64 / lh as f64);
            let inside = move |u: f64, _: f64| u < e;
            let g = guide(gw, gh, &inside);
            let low = low_coverage(lw, lh, sx, sy, &inside);
            let out = rig.run(cfg(0), &g, &low);
            assert_interior_kept(&low, &out, sx, sy);
            for y in 0..gh {
                let c = crossing(&out, y).expect("a boundary");
                assert!((c - e).abs() <= 1.0, "scale {sx}: row {y} boundary at {c:.2}, edge at {e}");
                for x in 0..gw {
                    let a = out.get_pixel(x, y)[0];
                    if (x + 1) as f64 <= e {
                        assert!(a >= 250, "scale {sx}: ({x}, {y}) inside = {a}");
                    } else if x as f64 >= e + 1.0 {
                        assert!(a <= 8, "scale {sx}: ({x}, {y}) outside = {a}");
                    }
                }
            }
            // With the default 1 px grow the partly covered edge pixel is fully covered and
            // nothing beyond the next pixel is.
            let grown = rig.run(cfg(1), &g, &low);
            assert_interior_kept(&low, &grown, sx, sy);
            for y in 0..gh {
                for x in 0..gw {
                    let a = grown.get_pixel(x, y)[0];
                    if (x as f64) < e {
                        assert_eq!(a, 255, "scale {sx}: ({x}, {y}) partly inside, grown");
                    } else if x as f64 >= e + 2.0 {
                        assert!(a <= 8, "scale {sx}: ({x}, {y}) outside, grown = {a}");
                    }
                }
            }
        }
    }

    #[test]
    fn diagonal_edge_snaps_within_a_pixel() {
        let rig = Rig::new();
        // Half-plane below the line through (20, 10) with slope 0.37 ... mask is the left side:
        // signed distance d = (n . p - c), inside where d < 0.
        let (nx, ny) = (0.93f64, -0.37f64);
        let norm = (nx * nx + ny * ny).sqrt();
        let (nx, ny) = (nx / norm, ny / norm);
        let c = nx * 70.2 + ny * 40.0;
        let dist = move |u: f64, v: f64| nx * u + ny * v - c;
        let inside = move |u: f64, v: f64| dist(u, v) < 0.0;
        for (gw, gh, lw, lh) in [(160u32, 90u32, 40u32, 20u32), (144, 81, 64, 36)] {
            let (sx, sy) = (gw as f64 / lw as f64, gh as f64 / lh as f64);
            let g = guide(gw, gh, &inside);
            let low = low_coverage(lw, lh, sx, sy, &inside);
            let out = rig.run(cfg(0), &g, &low);
            assert_interior_kept(&low, &out, sx, sy);
            for (x, y, p) in out.enumerate_pixels() {
                let d = dist(x as f64 + 0.5, y as f64 + 0.5);
                if d < -1.0 {
                    assert!(p[0] >= 250, "{gw}x{gh}<-{lw}x{lh}: ({x}, {y}) {d:.2} inside = {}", p[0]);
                } else if d > 1.0 {
                    assert!(p[0] <= 8, "{gw}x{gh}<-{lw}x{lh}: ({x}, {y}) {d:.2} outside = {}", p[0]);
                }
            }
        }
    }

    #[test]
    fn flat_guide_gives_a_smooth_monotone_outward_ramp() {
        let rig = Rig::new();
        // Hard low-res step (cells x < 10 solid) on a flat guide: 255 over the solid cells,
        // then a ramp over one cell outwards with no jumps, then 0.
        for (gw, lw) in [(64u32, 32u32), (96, 24), (117, 52)] {
            let (gh, lh) = (16u32, 8u32);
            let s = gw as f64 / lw as f64;
            let g = RgbImage::from_pixel(gw, gh, Rgb([90, 100, 110]));
            let low = GrayImage::from_fn(lw, lh, |x, _| Luma([if x < 10 { 255 } else { 0 }]));
            let out = rig.run(cfg(0), &g, &low);
            let edge = 10.0 * s;
            for y in 0..gh {
                let row: Vec<u8> = (0..gw).map(|x| out.get_pixel(x, y)[0]).collect();
                assert!(row.windows(2).all(|p| p[1] <= p[0]), "scale {s}: not monotone {row:?}");
                for (x, &a) in row.iter().enumerate() {
                    let xc = x as f64 + 0.5;
                    if xc < edge {
                        assert_eq!(a, 255, "scale {s}: x = {x}");
                    } else if xc > edge + s {
                        assert_eq!(a, 0, "scale {s}: x = {x}");
                    } else {
                        // Linear 255 -> 0 across the cell past the edge (bilinear of corners).
                        let want = 255.0 * (1.0 - (xc - edge) / s);
                        assert!((a as f64 - want).abs() <= 2.0, "scale {s}: x = {x}: {a} vs {want:.1}");
                    }
                }
                let steps = row.windows(2).map(|p| p[0] as f64 - p[1] as f64).fold(0.0, f64::max);
                assert!(steps <= 255.0 / s + 3.0, "scale {s}: step {steps} in {row:?}");
            }
        }
    }

    #[test]
    fn strong_guide_edges_inside_the_mask_never_uncover_it() {
        let rig = Rig::new();
        // Low-res mask: a solid 6x6-cell block with a 50% ring; the guide has a strong edge
        // through the middle of the block and pseudo-random speckle everywhere.
        let (gw, gh, lw, lh) = (90u32, 90u32, 40u32, 40u32);
        let mut seed = 12345u32;
        let g = RgbImage::from_fn(gw, gh, |x, _| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (seed >> 24) as u8 / 4;
            if x < 40 { Rgb([250 - n, 10 + n, 10]) } else { Rgb([10, 10 + n, 250 - n]) }
        });
        let low = GrayImage::from_fn(lw, lh, |x, y| {
            let inner = (14..20).contains(&x) && (14..20).contains(&y);
            let ring = (13..21).contains(&x) && (13..21).contains(&y);
            Luma([if inner { 255 } else if ring { 128 } else { 0 }])
        });
        let (sx, sy) = (gw as f64 / lw as f64, gh as f64 / lh as f64);
        for grow in [0, 1] {
            let out = rig.run(cfg(grow), &g, &low);
            assert_interior_kept(&low, &out, sx, sy);
            // Far from the mask stays clear.
            assert_eq!(out.get_pixel(5, 5)[0], 0);
            assert_eq!(out.get_pixel(85, 85)[0], 0);
        }
    }

    #[test]
    fn snap_follows_the_edge_under_a_hard_or_feathered_low_res_mask() {
        let rig = Rig::new();
        // The low-res mask as GpuMasker draws it at 4x down: cells whose centre is inside are
        // solid, then an outward feather of 0.6, 0.2 (or none). With the edge at 41.8 the
        // boundary cell [40, 44) is 45% inside but clear in the low-res mask.
        let (gw, gh, lw, lh) = (96u32, 32u32, 24u32, 8u32);
        let e = 41.8;
        let g = guide(gw, gh, &|u: f64, _: f64| u < e);
        for feather in [[0u8, 0], [153, 51]] {
            let low = GrayImage::from_fn(lw, lh, |x, _| {
                Luma([match x {
                    0..=9 => 255,
                    10 => feather[0],
                    11 => feather[1],
                    _ => 0,
                }])
            });
            for grow in [0, 1] {
                let out = rig.run(cfg(grow), &g, &low);
                assert_interior_kept(&low, &out, 4.0, 4.0);
                for y in 0..gh {
                    let c = crossing(&out, y).expect("a boundary");
                    assert!(c >= e - 1.0 && c <= e + 1.0 + grow as f64, "feather {feather:?} grow {grow}: row {y} boundary at {c:.2}");
                    for x in 0..gw {
                        let a = out.get_pixel(x, y)[0];
                        if grow == 1 && (x as f64) < e {
                            assert_eq!(a, 255, "feather {feather:?}: ({x}, {y})");
                        } else if x as f64 >= e + 1.0 + grow as f64 {
                            assert!(a <= 8, "feather {feather:?} grow {grow}: ({x}, {y}) = {a}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_a_low_res_alpha_larger_than_the_guide() {
        let rig = Rig::new();
        let up = GpuMaskUpsampler::new(rig.ops.ctx().clone(), UpsampleConfig::default());
        let g = rig.ops.upload_rgb(&RgbImage::new(8, 8));
        let l = rig.ops.upload_gray(&GrayImage::new(9, 4));
        let mut enc = rig.ops.encoder();
        assert!(up.upsample(&mut enc, &g, &l).is_err());
    }
}
