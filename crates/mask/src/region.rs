//! Step 3.2, 3.3 and 3.5: warp hulls into the frame, add margin + feather, clip, enforce a
//! minimum size. Only the geometry is computed here (polygons, margins, minimum-size
//! rectangles, ROI); the per-pixel region (margin, feather, occlusion cut-out) is rendered on
//! the GPU from it ([`RegionGeometry::job`] -> brandmask_gpu::GpuMasker).

use image::GrayImage;

use brandmask_core::geom::{convex_hull, min_width, BBox, Pt};
use brandmask_core::raster::fill_polygon;
use brandmask_core::warp::Warp;
use brandmask_gpu::{GpuFill, MaskJob, MaskPoly};

use crate::hull::TemplateHull;

#[derive(Clone, Debug)]
pub struct RegionConfig {
    /// Margin = max(margin_min_px, margin_frac x warped hull's shorter side).
    pub margin_frac: f64,
    pub margin_min_px: f64,
    /// Outward feather width (1-2 px).
    pub feather_px: f64,
    /// Regions smaller than this (bbox side) are grown to it.
    pub min_side_px: f64,
    /// Max frame-space segment length when sampling non-linear warps.
    pub max_seg_px: f64,
}

impl Default for RegionConfig {
    fn default() -> Self {
        RegionConfig { margin_frac: 0.06, margin_min_px: 2.0, feather_px: 1.5, min_side_px: 8.0, max_seg_px: 2.0 }
    }
}

/// One detection's masking region as geometry (frame px).
#[derive(Clone, Debug)]
pub struct RegionGeometry {
    /// Warped hull polygons and each one's margin.
    pub hulls_frame: Vec<Vec<Pt>>,
    pub margins: Vec<f64>,
    /// Always-solid rectangles (x0, y0, x1, y1): the minimum-size rule.
    pub rects: Vec<[f64; 4]>,
    /// ROI x0, y0, w, h inside the frame: everything the region can touch.
    pub roi: (u32, u32, u32, u32),
    /// Bounding box (x0, y0, x1, y1 inclusive) of the non-zero alpha, inside the ROI.
    pub alpha_box: (u32, u32, u32, u32),
    /// Largest per-hull margin, px.
    pub margin_px: f64,
}

impl RegionGeometry {
    /// Binary union of the warped hulls without margin over the ROI (255 inside; pixel
    /// centres): the occlusion evidence's "core".
    pub fn core(&self) -> GrayImage {
        let (x0, y0, w, h) = self.roi;
        let mut core = GrayImage::new(w, h);
        for poly in &self.hulls_frame {
            fill_polygon(&mut core, poly, (x0 as f64, y0 as f64), 255);
        }
        core
    }

    /// Merge another region of the same object (e.g. the unsmoothed fit): the union of both.
    pub fn union(mut self, other: RegionGeometry) -> RegionGeometry {
        let (ax0, ay0, aw, ah) = self.roi;
        let (bx0, by0, bw, bh) = other.roi;
        let (x0, y0) = (ax0.min(bx0), ay0.min(by0));
        let (x1, y1) = ((ax0 + aw).max(bx0 + bw), (ay0 + ah).max(by0 + bh));
        self.roi = (x0, y0, x1 - x0, y1 - y0);
        let (a, b) = (self.alpha_box, other.alpha_box);
        self.alpha_box = (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3));
        self.hulls_frame.extend(other.hulls_frame);
        self.margins.extend(other.margins);
        self.rects.extend(other.rects);
        self.margin_px = self.margin_px.max(other.margin_px);
        self
    }

    /// The GPU mask job. `exclude` (ROI-sized, non-zero = cut out) is the occlusion indent;
    /// `fill` None keeps the object (no mask, no fill).
    pub fn job(&self, exclude: Option<&GrayImage>, fill: Option<GpuFill>, seed: u32) -> MaskJob {
        let (x0, y0, w, h) = self.roi;
        MaskJob {
            roi: [x0, y0, w, h],
            polys: self.hulls_frame.iter().zip(&self.margins).map(|(p, &m)| MaskPoly { pts: p.iter().map(|q| [q.x as f32, q.y as f32]).collect(), margin: m as f32 }).collect(),
            rects: self.rects.iter().map(|r| r.map(|v| v as f32)).collect(),
            exclude: exclude.map(|e| e.as_raw().clone()),
            alpha_box: [self.alpha_box.0, self.alpha_box.1, self.alpha_box.2, self.alpha_box.3],
            fill,
            seed,
        }
    }
}

/// The masking region of one detection, as geometry. `None` if it is entirely off-frame.
pub fn region_geometry(hulls: &[TemplateHull], warp: &dyn Warp, frame_w: u32, frame_h: u32, cfg: &RegionConfig) -> Option<RegionGeometry> {
    let mut polys = Vec::new();
    let mut margins = Vec::new();
    for h in hulls {
        if h.polygon.len() < 3 {
            continue;
        }
        let poly = warp.warp_polygon(&h.polygon, cfg.max_seg_px);
        if poly.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
            continue;
        }
        let width = min_width(&convex_hull(&poly));
        margins.push(cfg.margin_min_px.max(cfg.margin_frac * width));
        polys.push(poly);
    }
    if polys.is_empty() {
        return None;
    }
    // Solid extent: each polygon grown by its own margin.
    let mut solid: Option<BBox> = None;
    for (poly, &m) in polys.iter().zip(&margins) {
        let b = BBox::of(poly)?.expand(m);
        solid = Some(match solid {
            Some(s) => BBox { x0: s.x0.min(b.x0), y0: s.y0.min(b.y0), x1: s.x1.max(b.x1), y1: s.y1.max(b.y1) },
            None => b,
        });
    }
    let mut solid = solid?;
    let mut rects = Vec::new();
    if solid.width() < cfg.min_side_px || solid.height() < cfg.min_side_px {
        let (cx, cy) = (0.5 * (solid.x0 + solid.x1), 0.5 * (solid.y0 + solid.y1));
        let (hw, hh) = (0.5 * solid.width().max(cfg.min_side_px), 0.5 * solid.height().max(cfg.min_side_px));
        let r = [cx - hw, cy - hh, cx + hw, cy + hh];
        solid = BBox { x0: solid.x0.min(r[0]), y0: solid.y0.min(r[1]), x1: solid.x1.max(r[2]), y1: solid.y1.max(r[3]) };
        rects.push(r);
    }
    let max_margin = margins.iter().cloned().fold(0.0, f64::max);
    // ROI: the solid extent plus the feather reach and a pixel of slack, clipped.
    let reach = cfg.feather_px + 2.0;
    let x0 = (solid.x0 - reach).floor().max(0.0) as i64;
    let y0 = (solid.y0 - reach).floor().max(0.0) as i64;
    let x1 = ((solid.x1 + reach).ceil() as i64).min(frame_w as i64 - 1);
    let y1 = ((solid.y1 + reach).ceil() as i64).min(frame_h as i64 - 1);
    if x1 < x0 || y1 < y0 {
        return None;
    }
    let roi = (x0 as u32, y0 as u32, (x1 - x0 + 1) as u32, (y1 - y0 + 1) as u32);
    let feather = cfg.feather_px + 1.0;
    let clip = |v: f64, lo: i64, hi: i64| (v.max(lo as f64) as i64).min(hi) as u32;
    let alpha_box = (clip((solid.x0 - feather).floor(), x0, x1), clip((solid.y0 - feather).floor(), y0, y1), clip((solid.x1 + feather).ceil(), x0, x1), clip((solid.y1 + feather).ceil(), y0, y1));
    Some(RegionGeometry { hulls_frame: polys, margins, rects, roi, alpha_box, margin_px: max_margin })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::geom::pt;
    use brandmask_core::warp::{Cylinder, Homography, Similarity};

    fn square_hull(s: f64) -> TemplateHull {
        let polygon = vec![pt(0.0, 0.0), pt(s, 0.0), pt(s, s), pt(0.0, s)];
        TemplateHull { area: s * s, polygon, components: vec![0] }
    }

    #[test]
    fn margin_is_six_percent_of_shorter_side() {
        let h = Homography::from_similarity(&Similarity { scale: 2.0, angle: 0.0, tx: 100.0, ty: 100.0 });
        let g = region_geometry(&[square_hull(100.0)], &h, 640, 480, &RegionConfig::default()).unwrap();
        // 200 px side -> 12 px margin; the ROI reaches margin + feather + slack.
        assert!((g.margin_px - 12.0).abs() < 1e-6);
        assert!(g.rects.is_empty());
        assert_eq!(g.roi.0, (100.0f64 - 12.0 - 3.5).floor() as u32);
        assert!(g.alpha_box.0 <= 100 - 14 && g.alpha_box.2 >= 300 + 14);
    }

    #[test]
    fn small_logo_gets_min_margin_and_min_size() {
        let h = Homography::from_similarity(&Similarity { scale: 0.03, angle: 0.0, tx: 50.0, ty: 50.0 });
        let g = region_geometry(&[square_hull(100.0)], &h, 200, 200, &RegionConfig::default()).unwrap();
        assert_eq!(g.margin_px, 2.0);
        let r = g.rects[0];
        assert!(r[2] - r[0] >= 8.0 - 1e-9 && r[3] - r[1] >= 8.0 - 1e-9);
    }

    #[test]
    fn clipped_at_frame_border_and_offframe_is_none() {
        let h = Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: -50.0, ty: 10.0 });
        let g = region_geometry(&[square_hull(100.0)], &h, 200, 200, &RegionConfig::default()).unwrap();
        assert_eq!(g.roi.0, 0);
        let far = Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: -5000.0, ty: 10.0 });
        assert!(region_geometry(&[square_hull(100.0)], &far, 200, 200, &RegionConfig::default()).is_none());
    }

    #[test]
    fn core_and_roi_cover_every_warped_silhouette_point() {
        let post = Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: 40.0, ty: 40.0 });
        let c = Cylinder { axis_u: 50.0, v_center: 50.0, radius: 45.0, focal: 300.0, post };
        let g = region_geometry(&[square_hull(100.0)], &c, 300, 300, &RegionConfig::default()).unwrap();
        let core = g.core();
        let (x0, y0, w, h) = g.roi;
        // Interior points (pixel centres strictly inside) are in the core.
        for i in 1..20 {
            for j in 1..20 {
                let p = c.map(&pt(i as f64 * 5.0, j as f64 * 5.0));
                let (x, y) = (p.x.floor() as u32 - x0, p.y.floor() as u32 - y0);
                assert!(x < w && y < h);
                assert_eq!(core.get_pixel(x, y)[0], 255, "({i}, {j})");
            }
        }
    }
}
