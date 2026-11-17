//! Colour evidence for a detection. Logos are made of a few flat colours (or simple
//! gradients) with sharp edges against their surroundings, and grayscale throws most of that
//! away. Per variant, [`PaletteProbe`] picks sample points from each of the template's
//! dominant colours plus a band just outside the silhouette; [`PaletteProbe::score`] samples
//! the (host-side, already decoded) frame at those points through a detection's geometry and
//! measures how well the template's colour partition explains the frame's colours:
//! R^2 = 1 - within-group variance / total variance. A true logo's colour regions come out
//! uniform and distinct from each other and from the surround (R^2 near 1); a pose landed on
//! clutter whose edges happen to line up does not. Hue-independent, so mono / inverted
//! variants and colour shifts score like the original.

use image::{imageops, GrayImage, RgbImage, RgbaImage};

use brandmask_core::geom::{pt, Pt};
use brandmask_core::raster::edt_sq;
use brandmask_core::rng::Rng;
use brandmask_core::warp::Warp;

/// Templates are analysed at this longest side (cheap at load time for every variant).
const PROBE_SIDE: u32 = 128;
const MAX_COLOURS: usize = 4;
/// Colours covering less of the silhouette than this are merged away.
const MIN_COLOUR_FRAC: f64 = 0.03;
const POINTS_PER_GROUP: usize = 48;
/// Surround band, as a fraction of the template's longest side, outside the silhouette.
const SURROUND_IN: f64 = 0.03;
const SURROUND_OUT: f64 = 0.08;
/// Fewest samples a group needs to count.
const MIN_GROUP_SAMPLES: usize = 6;

/// Sample points (canonical template px) and their group: 0..k = template colours, k =
/// the surround band.
#[derive(Clone, Debug, Default)]
pub struct PaletteProbe {
    pub points: Vec<(Pt, u8)>,
    pub groups: u8,
}

fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum()
}

/// k-means (farthest-point init) of the silhouette colours; returns a label per pixel.
fn quantise(cols: &[[f64; 3]]) -> (Vec<usize>, usize) {
    if cols.is_empty() {
        return (Vec::new(), 0);
    }
    let mut centres = vec![cols[0]];
    while centres.len() < MAX_COLOURS {
        let (far, d) = cols.iter().map(|c| centres.iter().map(|m| dist2(*c, *m)).fold(f64::MAX, f64::min)).enumerate().fold((0, 0.0), |acc, (i, d)| if d > acc.1 { (i, d) } else { acc });
        // Stop when every pixel is already within ~12 levels of a centre (flat palette).
        if d < 3.0 * 12.0f64.powi(2) {
            break;
        }
        centres.push(cols[far]);
    }
    let mut labels = vec![0usize; cols.len()];
    for _ in 0..10 {
        for (l, c) in labels.iter_mut().zip(cols) {
            *l = (0..centres.len()).min_by(|&a, &b| dist2(*c, centres[a]).total_cmp(&dist2(*c, centres[b]))).unwrap();
        }
        let mut acc = vec![([0.0f64; 3], 0usize); centres.len()];
        for (l, c) in labels.iter().zip(cols) {
            for k in 0..3 {
                acc[*l].0[k] += c[k];
            }
            acc[*l].1 += 1;
        }
        for (m, (s, n)) in centres.iter_mut().zip(&acc) {
            if *n > 0 {
                *m = [s[0] / *n as f64, s[1] / *n as f64, s[2] / *n as f64];
            }
        }
    }
    // Merge tiny colours into their nearest big one, then renumber 0..k.
    let n = cols.len() as f64;
    let counts: Vec<usize> = (0..centres.len()).map(|k| labels.iter().filter(|&&l| l == k).count()).collect();
    let big: Vec<usize> = (0..centres.len()).filter(|&k| counts[k] as f64 >= MIN_COLOUR_FRAC * n).collect();
    let big = if big.is_empty() { vec![(0..centres.len()).max_by_key(|&k| counts[k]).unwrap()] } else { big };
    let remap: Vec<usize> = (0..centres.len()).map(|k| big.iter().position(|&b| b == k).unwrap_or_else(|| (0..big.len()).min_by(|&a, &b| dist2(centres[k], centres[big[a]]).total_cmp(&dist2(centres[k], centres[big[b]]))).unwrap())).collect();
    (labels.into_iter().map(|l| remap[l]).collect(), big.len())
}

impl PaletteProbe {
    /// From the template (RGBA, canonical size) and its silhouette.
    pub fn new(rgba: &RgbaImage, silhouette: &GrayImage, seed: u64) -> PaletteProbe {
        let (w, h) = rgba.dimensions();
        let k = PROBE_SIDE as f64 / w.max(h) as f64;
        let (sw, sh) = (((w as f64 * k).round() as u32).max(1), ((h as f64 * k).round() as u32).max(1));
        let small = imageops::resize(rgba, sw, sh, imageops::FilterType::Triangle);
        let sil = imageops::resize(silhouette, sw, sh, imageops::FilterType::Triangle);
        let inside: Vec<(u32, u32)> = sil.enumerate_pixels().filter(|(x, y, p)| p[0] >= 200 && small.get_pixel(*x, *y)[3] >= 200).map(|(x, y, _)| (x, y)).collect();
        let cols: Vec<[f64; 3]> = inside.iter().map(|&(x, y)| {
            let p = small.get_pixel(x, y);
            [p[0] as f64, p[1] as f64, p[2] as f64]
        }).collect();
        let (labels, groups) = quantise(&cols);
        let mut rng = Rng::new(seed);
        let mut points = Vec::new();
        let to_canon = |x: u32, y: u32| pt((x as f64 + 0.5) / k, (y as f64 + 0.5) / k);
        let mut pick = |cands: Vec<(u32, u32)>, g: u8, points: &mut Vec<(Pt, u8)>| {
            let mut c = cands;
            for i in 0..POINTS_PER_GROUP.min(c.len()) {
                let j = i + rng.below(c.len() - i);
                c.swap(i, j);
                points.push((to_canon(c[i].0, c[i].1), g));
            }
        };
        for g in 0..groups {
            pick(inside.iter().zip(&labels).filter(|(_, &l)| l == g).map(|(p, _)| *p).collect(), g as u8, &mut points);
        }
        // Surround: outside the silhouette, between SURROUND_IN and SURROUND_OUT of the side.
        let d2 = edt_sq(&sil, 100);
        let side = sw.max(sh) as f64;
        let (lo, hi) = ((SURROUND_IN * side).max(1.5).powi(2), (SURROUND_OUT * side).max(3.0).powi(2));
        let ring: Vec<(u32, u32)> = (0..sh).flat_map(|y| (0..sw).map(move |x| (x, y))).filter(|&(x, y)| {
            let d = d2[(y * sw + x) as usize] as f64;
            d >= lo && d <= hi
        }).collect();
        pick(ring, groups as u8, &mut points);
        PaletteProbe { points, groups: groups as u8 + 1 }
    }

    /// R^2 of the template's colour groups over the frame colours sampled through `warp`,
    /// whose output is in units of 1 / `scale` frame px (the detector may work at a lower
    /// resolution than `frame`). NaN when fewer than two groups have enough in-frame samples.
    pub fn score(&self, warp: &dyn Warp, frame: &RgbImage, scale: f64) -> f64 {
        let (w, h) = (frame.width() as f64, frame.height() as f64);
        let mut sums = vec![([0.0f64; 3], [0.0f64; 3], 0usize); self.groups as usize];
        for &(p, g) in &self.points {
            let f = warp.map(&p) * scale;
            if !(f.x >= 0.0 && f.y >= 0.0 && f.x < w - 1.0 && f.y < h - 1.0) {
                continue;
            }
            let c = bilinear_rgb(frame, f.x, f.y);
            let e = &mut sums[g as usize];
            for k in 0..3 {
                e.0[k] += c[k];
                e.1[k] += c[k] * c[k];
            }
            e.2 += 1;
        }
        let used: Vec<&([f64; 3], [f64; 3], usize)> = sums.iter().filter(|s| s.2 >= MIN_GROUP_SAMPLES).collect();
        if used.len() < 2 {
            return f64::NAN;
        }
        let n: usize = used.iter().map(|s| s.2).sum();
        let mut within = 0.0;
        let mut total_sum = [0.0f64; 3];
        let mut total_sq = 0.0;
        for (s, q, m) in &used {
            for k in 0..3 {
                within += q[k] - s[k] * s[k] / *m as f64;
                total_sum[k] += s[k];
                total_sq += q[k];
            }
        }
        let total = total_sq - (0..3).map(|k| total_sum[k] * total_sum[k]).sum::<f64>() / n as f64;
        // Flat frame patch: no colour structure at all.
        if total < 1e-6 * n as f64 {
            return 0.0;
        }
        (1.0 - within / total).clamp(0.0, 1.0)
    }
}

fn bilinear_rgb(img: &RgbImage, x: f64, y: f64) -> [f64; 3] {
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let p = |xx: u32, yy: u32| img.get_pixel(xx, yy).0;
    let (a, b, c, d) = (p(x0, y0), p(x0 + 1, y0), p(x0, y0 + 1), p(x0 + 1, y0 + 1));
    let mut out = [0.0; 3];
    for k in 0..3 {
        out[k] = (a[k] as f64 * (1.0 - fx) + b[k] as f64 * fx) * (1.0 - fy) + (c[k] as f64 * (1.0 - fx) + d[k] as f64 * fx) * fy;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::warp::{Homography, Similarity};
    use image::{Luma, Rgb, Rgba};

    /// Two-colour logo: red left half, blue right half of an 80x40 box, on transparent.
    fn logo() -> (RgbaImage, GrayImage) {
        let rgba = RgbaImage::from_fn(120, 80, |x, y| {
            if (20..100).contains(&x) && (20..60).contains(&y) {
                if x < 60 { Rgba([220, 30, 30, 255]) } else { Rgba([30, 40, 210, 255]) }
            } else {
                Rgba([0, 0, 0, 0])
            }
        });
        let sil = GrayImage::from_fn(120, 80, |x, y| Luma([if rgba.get_pixel(x, y)[3] > 0 { 255 } else { 0 }]));
        (rgba, sil)
    }

    #[test]
    fn true_pose_scores_high_clutter_and_shifted_pose_low() {
        let (rgba, sil) = logo();
        let probe = PaletteProbe::new(&rgba, &sil, 1);
        assert_eq!(probe.groups, 3, "two colours + surround");
        let pose = Homography::from_similarity(&Similarity { scale: 1.5, angle: 0.3, tx: 200.0, ty: 120.0 });
        // Frame: the logo rendered in different (but still flat) colours on grey, plus a
        // noisy-stripe clutter area.
        let inv = pose.inverse().unwrap();
        let frame = RgbImage::from_fn(640, 400, |x, y| {
            let c = inv.map(&pt(x as f64 + 0.5, y as f64 + 0.5));
            if (20.0..100.0).contains(&c.x) && (20.0..60.0).contains(&c.y) {
                return if c.x < 60.0 { Rgb([250, 200, 0]) } else { Rgb([10, 120, 40]) };
            }
            if x > 420 {
                let v = ((x * 7 + y * 13) % 97 * 2) as u8;
                return Rgb([v, 255 - v, (v / 2) + 60]);
            }
            Rgb([128, 128, 128])
        });
        let s_true = probe.score(&pose, &frame, 1.0);
        assert!(s_true > 0.9, "true pose {s_true}");
        let shifted = Homography::from_similarity(&Similarity { scale: 1.5, angle: 0.3, tx: 260.0, ty: 150.0 });
        assert!(probe.score(&shifted, &frame, 1.0) < 0.5, "shifted {}", probe.score(&shifted, &frame, 1.0));
        // The same pose found at half resolution scores the same through scale 2.
        let half = Homography::from_similarity(&Similarity { scale: 0.75, angle: 0.3, tx: 100.0, ty: 60.0 });
        assert!((probe.score(&half, &frame, 2.0) - s_true).abs() < 0.05);
        let clutter = Homography::from_similarity(&Similarity { scale: 1.5, angle: 0.0, tx: 440.0, ty: 100.0 });
        assert!(probe.score(&clutter, &frame, 1.0) < 0.5, "clutter {}", probe.score(&clutter, &frame, 1.0));
        // Off-frame pose: no evidence.
        let off = Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: -900.0, ty: 0.0 });
        assert!(probe.score(&off, &frame, 1.0).is_nan());
    }
}
