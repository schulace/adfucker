//! Points to measure a mask's motion at, from its polygons (frame pixels).
//!
//! - [`region_points`]: a regular grid over the inside of the polygons, spaced so there are
//!   about `max` points.
//! - [`edge_points`]: points evenly spaced by arc length along the polygons' outlines, moved
//!   `inset` pixels along the inward normal (0 = on the boundary).

use brandmask_core::geom::{pt, signed_area, Pt};

/// Even-odd point-in-polygon test (any of `polys`, union by parity per polygon).
pub fn inside(polys: &[Vec<Pt>], p: &Pt) -> bool {
    polys.iter().any(|poly| {
        let n = poly.len();
        let mut c = false;
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) {
                c = !c;
            }
        }
        c
    })
}

/// Distance from `p` to the nearest edge of any of `polys`.
pub fn dist_to_polys(polys: &[Vec<Pt>], p: &Pt) -> f64 {
    let mut best = f64::INFINITY;
    for poly in polys {
        let n = poly.len();
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let d = b - a;
            let l2 = d.norm_squared();
            let t = if l2 > 0.0 { ((p - a).dot(&d) / l2).clamp(0.0, 1.0) } else { 0.0 };
            best = best.min((p - (a + d * t)).norm());
        }
    }
    best
}

/// Bounding box (x0, y0, x1, y1) of all vertices.
pub fn bounds(polys: &[Vec<Pt>]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in polys.iter().flatten() {
        b = [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)];
    }
    (b[0] <= b[2] && b[1] <= b[3]).then_some(b)
}

fn in_frame(p: &Pt, w: u32, h: u32, margin: f64) -> bool {
    p.x >= margin && p.y >= margin && p.x <= w as f64 - 1.0 - margin && p.y <= h as f64 - 1.0 - margin
}

/// About `max` grid points inside the polygons (and inside the `w` x `h` frame, 2 px from its
/// border). Small regions get a finer grid, down to one point per pixel.
pub fn region_points(polys: &[Vec<Pt>], w: u32, h: u32, max: usize) -> Vec<Pt> {
    let Some(b) = bounds(polys) else { return Vec::new() };
    // Only the part inside the frame is sampled (a mask far outside it would grid forever).
    let b = [b[0].max(0.0), b[1].max(0.0), b[2].min(w as f64 - 1.0), b[3].min(h as f64 - 1.0)];
    if b[0] > b[2] || b[1] > b[3] {
        return Vec::new();
    }
    let area: f64 = polys.iter().map(|p| signed_area(p).abs()).sum::<f64>().max(1.0);
    let mut step = (area / max.max(1) as f64).sqrt().max(1.0);
    loop {
        let mut out = Vec::new();
        let (nx, ny) = (((b[2] - b[0]) / step).floor() as usize + 1, ((b[3] - b[1]) / step).floor() as usize + 1);
        // Centre the grid in the box.
        let (ox, oy) = (b[0] + 0.5 * (b[2] - b[0] - (nx - 1) as f64 * step), b[1] + 0.5 * (b[3] - b[1] - (ny - 1) as f64 * step));
        for j in 0..ny {
            for i in 0..nx {
                let p = pt(ox + i as f64 * step, oy + j as f64 * step);
                if in_frame(&p, w, h, 2.0) && inside(polys, &p) {
                    out.push(p);
                }
            }
        }
        if out.len() * 2 >= max || step <= 1.0 {
            return out;
        }
        step = (step * 0.7).max(1.0);
    }
}

/// `max` points evenly spaced along the polygons' outlines (split between polygons by
/// perimeter), each moved `inset` pixels inward along the edge normal; points outside the
/// frame (2 px margin) are dropped.
pub fn edge_points(polys: &[Vec<Pt>], w: u32, h: u32, max: usize, inset: f64) -> Vec<Pt> {
    let perim = |poly: &Vec<Pt>| (0..poly.len()).map(|i| (poly[(i + 1) % poly.len()] - poly[i]).norm()).sum::<f64>();
    let total: f64 = polys.iter().map(perim).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(max);
    for poly in polys {
        let n = poly.len();
        if n < 2 {
            continue;
        }
        let len = perim(poly);
        let k = ((max as f64 * len / total).round() as usize).max(1);
        let spacing = len / k as f64;
        // Inward normal: with a positive shoelace area (clockwise on screen, y down) the
        // normal (-dy, dx) of each edge points inside; flip it otherwise.
        let orient = if signed_area(poly) >= 0.0 { 1.0 } else { -1.0 };
        let (mut e, mut along) = (0usize, 0.0f64);
        for s in 0..k {
            let target = (s as f64 + 0.5) * spacing;
            let mut seg = (poly[(e + 1) % n] - poly[e]).norm();
            while along + seg < target && e + 1 < n {
                along += seg;
                e += 1;
                seg = (poly[(e + 1) % n] - poly[e]).norm();
            }
            let (a, b) = (poly[e], poly[(e + 1) % n]);
            let d = b - a;
            let t = if seg > 0.0 { ((target - along) / seg).clamp(0.0, 1.0) } else { 0.0 };
            let nrm = if seg > 0.0 { nalgebra::Vector2::new(-d.y, d.x) / seg * orient } else { nalgebra::Vector2::zeros() };
            let p = a + d * t + nrm * inset;
            if in_frame(&p, w, h, 2.0) {
                out.push(p);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f64, y0: f64, s: f64, ccw: bool) -> Vec<Pt> {
        let mut v = vec![pt(x0, y0), pt(x0 + s, y0), pt(x0 + s, y0 + s), pt(x0, y0 + s)];
        if ccw {
            v.reverse();
        }
        v
    }

    #[test]
    fn region_grid_is_inside_and_about_max() {
        let polys = vec![square(10.0, 20.0, 60.0, false)];
        let p = region_points(&polys, 200, 200, 100);
        assert!((80..=130).contains(&p.len()), "{}", p.len());
        assert!(p.iter().all(|q| inside(&polys, q)));
        // A tiny region still gets points, at most one per pixel.
        let p = region_points(&[square(50.0, 50.0, 4.0, false)], 200, 200, 256);
        assert!(!p.is_empty() && p.len() <= 25, "{}", p.len());
    }

    #[test]
    fn edge_points_lie_on_the_outline_and_inset_moves_them_inside() {
        for ccw in [false, true] {
            let polys = vec![square(10.0, 20.0, 40.0, ccw)];
            let on = edge_points(&polys, 200, 200, 32, 0.0);
            assert_eq!(on.len(), 32);
            for q in &on {
                let d = [(q.x - 10.0).abs(), (q.x - 50.0).abs(), (q.y - 20.0).abs(), (q.y - 60.0).abs()].into_iter().fold(f64::INFINITY, f64::min);
                assert!(d < 1e-9, "{q:?}");
            }
            let ins = edge_points(&polys, 200, 200, 32, 3.0);
            // Inside, off the outline (near corners the inset is along one edge's normal only).
            assert!(ins.iter().all(|q| inside(&polys, q) && q.x >= 12.4 && q.x <= 47.6 && q.y >= 22.4 && q.y <= 57.6), "{ins:?}");
        }
    }
}
