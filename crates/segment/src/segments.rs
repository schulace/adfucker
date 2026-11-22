//! Probability map -> segments: connected components of the thresholded mask at net
//! resolution (640x360 for a 16:9 frame), on the CPU (the map is small: ~1 ms).
//!
//! Mask pixels closer than `merge_px` net pixels (Chebyshev) join one segment (components of
//! the mask dilated by `merge_px`, though a segment keeps only its undilated pixels), so a
//! logo broken into letters or split by a thin occluder stays one segment. Segments smaller
//! than `min_area_px` frame pixels are dropped.
//!
//! [`merge_fragments`] then joins segments that are pieces of one logo (shared by
//! `brandmask run2` and `brandmask seg-crops`, so stage 2 trains on the boxes it gets).

use std::collections::HashMap;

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
    // vertical pass row by row (cache friendly): OR of the 2r+1 rows around each row
    let mut out = vec![false; w * h];
    for y in 0..h {
        let dst = &mut out[y * w..(y + 1) * w];
        for sy in y.saturating_sub(r)..(y + r + 1).min(h) {
            for (d, s) in dst.iter_mut().zip(&rows[sy * w..(sy + 1) * w]) {
                *d |= *s;
            }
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

/// The `k` segments with the highest peak probability (ties: larger first), best first: the
/// per-frame budget of the operating point (ml/seg_export.py's `operating_point.budget`).
pub fn top_by_peak(mut segs: Vec<Segment>, k: usize) -> Vec<Segment> {
    segs.sort_by(|a, b| b.max_prob.total_cmp(&a.max_prob).then(b.area_cells.cmp(&a.area_cells)));
    segs.truncate(k);
    segs
}

/// The pixels of `segs` (255) on a `w` x `h` net-resolution mask.
pub fn segments_mask(segs: &[Segment], w: u32, h: u32) -> GrayImage {
    let mut out = GrayImage::new(w, h);
    for s in segs {
        let sw = (s.cells[2] - s.cells[0]) as usize;
        for (k, &v) in s.mask.iter().enumerate() {
            let (x, y) = (s.cells[0] + (k % sw) as u32, s.cells[1] + (k / sw) as u32);
            if v > 0 && x < w && y < h {
                out.put_pixel(x, y, Luma([255]));
            }
        }
    }
    out
}

/// Smallest gap (frame px) at which [`merge_fragments`] still joins two segments.
pub const MERGE_MIN_GAP_PX: f32 = 6.0;

/// Gap between two boxes (0 when they overlap), in frame px.
fn box_gap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    dx.max(dy)
}

/// Merges segments that are pieces of one logo (letters of a wordmark, parts of a symbol):
/// boxes closer than `gap_frac` of the larger box height (at least `min_gap_px`) join, as do
/// their masks. One stage-1 logo often comes out as several segments; classifying the pieces
/// separately is both slower and much less accurate than classifying the whole logo.
pub fn merge_fragments(segs: Vec<Segment>, gap_frac: f32, min_gap_px: f32) -> Vec<Segment> {
    let n = segs.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (&segs[i].bbox, &segs[j].bbox);
            let h = (a[3] - a[1]).max(b[3] - b[1]);
            if box_gap(a, b) <= (gap_frac * h).max(min_gap_px) {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                parent[ri.max(rj)] = ri.min(rj);
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = root(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut keys: Vec<usize> = groups.keys().copied().collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| {
            let members = &groups[&k];
            if members.len() == 1 {
                return segs[members[0]].clone();
            }
            let cells = members.iter().fold([u32::MAX, u32::MAX, 0, 0], |c, &i| {
                let s = segs[i].cells;
                [c[0].min(s[0]), c[1].min(s[1]), c[2].max(s[2]), c[3].max(s[3])]
            });
            let bbox = members.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |c, &i| {
                let s = segs[i].bbox;
                [c[0].min(s[0]), c[1].min(s[1]), c[2].max(s[2]), c[3].max(s[3])]
            });
            let cw = (cells[2] - cells[0]) as usize;
            let mut mask = vec![0u8; cw * (cells[3] - cells[1]) as usize];
            for &i in members {
                let s = &segs[i];
                let sw = (s.cells[2] - s.cells[0]) as usize;
                for (k, &v) in s.mask.iter().enumerate() {
                    if v > 0 {
                        let (x, y) = (s.cells[0] as usize + k % sw - cells[0] as usize, s.cells[1] as usize + k / sw - cells[1] as usize);
                        mask[y * cw + x] = 255;
                    }
                }
            }
            let area_cells: u32 = members.iter().map(|&i| segs[i].area_cells).sum();
            let area_px: f64 = members.iter().map(|&i| segs[i].area_px).sum();
            let mean_prob = members.iter().map(|&i| segs[i].mean_prob * segs[i].area_cells as f32).sum::<f32>() / area_cells.max(1) as f32;
            let max_prob = members.iter().map(|&i| segs[i].max_prob).fold(0.0, f32::max);
            Segment { bbox, cells, area_cells, area_px, mean_prob, max_prob, mask }
        })
        .collect()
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

    #[test]
    fn fragments_close_to_each_other_merge() {
        // three letters 2 cells apart (8 frame px at scale 4, under half their 40 px height), one far block
        let m = rects(64, 32, &[[2, 2, 6, 12], [8, 2, 12, 12], [14, 2, 18, 12], [40, 2, 50, 12]]);
        let p = GrayImage::from_pixel(64, 32, Luma([200]));
        let cfg = SegmentConfig { threshold: 0.5, merge_px: 0, min_area_px: 1.0 };
        let (segs, _) = find_segments(&m, &p, [4.0, 4.0], &cfg);
        assert_eq!(segs.len(), 4);
        let merged = merge_fragments(segs, 0.5, MERGE_MIN_GAP_PX);
        assert_eq!(merged.len(), 2, "{merged:?}");
        assert_eq!(merged[0].cells, [2, 2, 18, 12]);
        assert_eq!(merged[0].area_cells, 120);
        assert_eq!(merged[0].mask.iter().filter(|v| **v == 255).count(), 120);
        assert_eq!(merged[1].cells, [40, 2, 50, 12]);
    }

    #[test]
    fn top_by_peak_keeps_the_strongest_and_paints_their_pixels() {
        let m = rects(64, 32, &[[2, 2, 6, 6], [20, 2, 24, 6], [40, 2, 44, 6]]);
        let p = GrayImage::from_fn(64, 32, |x, _| Luma([if x < 10 { 100 } else if x < 30 { 250 } else { 180 }]));
        let cfg = SegmentConfig { threshold: 0.2, merge_px: 0, min_area_px: 4.0 };
        let (segs, kept) = find_segments(&m, &p, [1.0, 1.0], &cfg);
        let top = top_by_peak(segs, 2);
        assert_eq!(top.iter().map(|s| s.cells[0]).collect::<Vec<_>>(), vec![20, 40]);
        let mask = segments_mask(&top, 64, 32);
        assert_eq!(mask.get_pixel(21, 3)[0], 255);
        assert_eq!(mask.get_pixel(3, 3)[0], 0);
        assert_eq!(mask.as_raw().iter().filter(|v| **v == 255).count(), 32);
        assert_eq!(kept.as_raw().iter().filter(|v| **v == 255).count(), 48);
    }
}
