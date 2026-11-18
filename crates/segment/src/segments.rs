//! Probability map -> segments: connected components of the thresholded mask at net
//! resolution (640x360 for a 16:9 frame), on the CPU (the map is small: ~1 ms).
//!
//! Mask pixels closer than `merge_px` net pixels (Chebyshev) join one segment (components of
//! the mask dilated by `merge_px`, though a segment keeps only its undilated pixels), so a
//! logo broken into letters or split by a thin occluder stays one segment. Segments smaller
//! than `min_area_px` frame pixels are dropped.

use image::{GrayImage, Luma};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentConfig {
    /// Probability at or above which a net pixel is branding.
    pub threshold: f32,
    /// Mask pixels within this many net pixels join one segment.
    pub merge_px: u32,
    /// Smallest kept segment, in full-frame pixels (net pixels times the scale squared).
    pub min_area_px: f64,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        SegmentConfig { threshold: 0.5, merge_px: 1, min_area_px: 64.0 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segment {
    /// Bounding box in full-frame pixels, [x0, y0, x1, y1) (net-pixel edges times the scale).
    pub bbox: [f32; 4],
    /// Bounding box in net pixels, [x0, y0, x1, y1).
    pub cells: [u32; 4],
    /// Net pixels in the segment.
    pub area_cells: u32,
    /// Area in full-frame pixels.
    pub area_px: f64,
    pub mean_prob: f32,
    pub max_prob: f32,
    /// Segment pixels over `cells`, row-major, 255 = in the segment.
    #[serde(skip)]
    pub mask: Vec<u8>,
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let p = parent[i as usize];
        parent[i as usize] = parent[p as usize];
        i = p;
    }
    i
}

fn union(parent: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parent[hi as usize] = lo;
    }
}

/// Square max filter of radius r (separable).
fn dilate(on: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    if r == 0 {
        return on.to_vec();
    }
    let mut rows = vec![false; w * h];
    for y in 0..h {
        let row = &on[y * w..(y + 1) * w];
        // running count of set pixels in the window
        let mut count = row[..r.min(w)].iter().filter(|v| **v).count();
        for x in 0..w {
            if x + r < w && row[x + r] {
                count += 1;
            }
            if x > r && row[x - r - 1] {
                count -= 1;
            }
            rows[y * w + x] = count > 0;
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        let mut count = (0..r.min(h)).filter(|&y| rows[y * w + x]).count();
        for y in 0..h {
            if y + r < h && rows[(y + r) * w + x] {
                count += 1;
            }
            if y > r && rows[(y - r - 1) * w + x] {
                count -= 1;
            }
            out[y * w + x] = count > 0;
        }
    }
    out
}

/// Segments of `mask` (net resolution, 255 = branding), with `prob` (same size, p * 255) for
/// their scores; `scale` = frame pixels per net pixel in x and y. Also returns the mask of the
/// kept segments.
pub fn find_segments(mask: &GrayImage, prob: &GrayImage, scale: [f64; 2], cfg: &SegmentConfig) -> (Vec<Segment>, GrayImage) {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let on: Vec<bool> = mask.as_raw().iter().map(|v| *v >= 128).collect();
    let grown = dilate(&on, w, h, cfg.merge_px as usize);
    // Union-find over the grown mask, 8-connectivity, labels = pixel index of the root.
    let mut parent: Vec<u32> = (0..(w * h) as u32).collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !grown[i] {
                continue;
            }
            if x > 0 && grown[i - 1] {
                union(&mut parent, i as u32, (i - 1) as u32);
            }
            if y > 0 {
                for dx in [-1i64, 0, 1] {
                    let nx = x as i64 + dx;
                    if nx >= 0 && (nx as usize) < w && grown[(y - 1) * w + nx as usize] {
                        union(&mut parent, i as u32, ((y - 1) * w + nx as usize) as u32);
                    }
                }
            }
        }
    }
    struct Acc {
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        n: u32,
        psum: f64,
        pmax: u8,
    }
    let mut slot = vec![u32::MAX; w * h];
    let mut accs: Vec<Acc> = Vec::new();
    let mut root_of = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !on[i] {
                continue;
            }
            let r = find(&mut parent, i as u32) as usize;
            root_of[i] = r as u32;
            if slot[r] == u32::MAX {
                slot[r] = accs.len() as u32;
                accs.push(Acc { x0: x, y0: y, x1: x + 1, y1: y + 1, n: 0, psum: 0.0, pmax: 0 });
            }
            let a = &mut accs[slot[r] as usize];
            a.x0 = a.x0.min(x);
            a.y0 = a.y0.min(y);
            a.x1 = a.x1.max(x + 1);
            a.y1 = a.y1.max(y + 1);
            a.n += 1;
            let p = prob.as_raw()[i];
            a.psum += p as f64;
            a.pmax = a.pmax.max(p);
        }
    }
    let cell_area = scale[0] * scale[1];
    let mut keep_slot = vec![u32::MAX; accs.len()];
    let mut segs = Vec::new();
    for (k, a) in accs.iter().enumerate() {
        let area_px = a.n as f64 * cell_area;
        if area_px < cfg.min_area_px {
            continue;
        }
        keep_slot[k] = segs.len() as u32;
        segs.push(Segment {
            bbox: [(a.x0 as f64 * scale[0]) as f32, (a.y0 as f64 * scale[1]) as f32, (a.x1 as f64 * scale[0]) as f32, (a.y1 as f64 * scale[1]) as f32],
            cells: [a.x0 as u32, a.y0 as u32, a.x1 as u32, a.y1 as u32],
            area_cells: a.n,
            area_px,
            mean_prob: (a.psum / a.n as f64 / 255.0) as f32,
            max_prob: a.pmax as f32 / 255.0,
            mask: vec![0; (a.x1 - a.x0) * (a.y1 - a.y0)],
        });
    }
    let mut kept = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !on[i] {
                continue;
            }
            let s = keep_slot[slot[root_of[i] as usize] as usize];
            if s == u32::MAX {
                continue;
            }
            kept.put_pixel(x as u32, y as u32, Luma([255]));
            let seg = &mut segs[s as usize];
            let sw = (seg.cells[2] - seg.cells[0]) as usize;
            seg.mask[(y - seg.cells[1] as usize) * sw + (x - seg.cells[0] as usize)] = 255;
        }
    }
    (segs, kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rects(w: u32, h: u32, rs: &[[u32; 4]]) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| Luma([if rs.iter().any(|r| x >= r[0] && x < r[2] && y >= r[1] && y < r[3]) { 255 } else { 0 }]))
    }

    #[test]
    fn components_merge_across_small_gaps_and_drop_tiny_ones() {
        // two blocks 1 px apart (merge), one far block, one 1-px speck
        let m = rects(64, 32, &[[2, 2, 10, 10], [11, 2, 20, 10], [40, 5, 50, 25], [60, 30, 61, 31]]);
        let p = GrayImage::from_fn(64, 32, |x, _| Luma([if x < 30 { 200 } else { 100 }]));
        let cfg = SegmentConfig { threshold: 0.5, merge_px: 1, min_area_px: 4.0 * 16.0 * 2.0 };
        let (segs, kept) = find_segments(&m, &p, [4.0, 4.0], &cfg);
        assert_eq!(segs.len(), 2, "{segs:?}");
        assert_eq!(segs[0].cells, [2, 2, 20, 10]);
        assert_eq!(segs[0].area_cells, 64 + 72);
        assert_eq!(segs[0].bbox, [8.0, 8.0, 80.0, 40.0]);
        assert!((segs[0].mean_prob - 200.0 / 255.0).abs() < 1e-6);
        assert_eq!(segs[1].cells, [40, 5, 50, 25]);
        assert_eq!(segs[1].area_px, 200.0 * 16.0);
        assert_eq!(kept.get_pixel(60, 30)[0], 0);
        assert_eq!(kept.get_pixel(10, 5)[0], 0, "the gap stays out of the mask");
        assert_eq!(segs[0].mask.iter().filter(|v| **v == 255).count(), 136);
        // without merging the two left blocks are separate
        let (segs, _) = find_segments(&m, &p, [4.0, 4.0], &SegmentConfig { merge_px: 0, ..cfg });
        assert_eq!(segs.len(), 3);
    }
}
