//! 2-D point/polygon helpers.

use nalgebra::Point2;

pub type Pt = Point2<f64>;

pub fn pt(x: f64, y: f64) -> Pt {
    Point2::new(x, y)
}

fn cross(o: &Pt, a: &Pt, b: &Pt) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

/// Convex hull (Andrew's monotone chain). Counter-clockwise in a y-up frame
/// (clockwise on screen), collinear points dropped.
pub fn convex_hull(points: &[Pt]) -> Vec<Pt> {
    let mut p: Vec<Pt> = points.iter().copied().filter(|q| q.x.is_finite() && q.y.is_finite()).collect();
    p.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()));
    p.dedup_by(|a, b| (a.x - b.x).abs() < 1e-12 && (a.y - b.y).abs() < 1e-12);
    if p.len() < 3 {
        return p;
    }
    let mut lower: Vec<Pt> = Vec::new();
    for q in &p {
        while lower.len() >= 2 && cross(&lower[lower.len() - 2], &lower[lower.len() - 1], q) <= 0.0 {
            lower.pop();
        }
        lower.push(*q);
    }
    let mut upper: Vec<Pt> = Vec::new();
    for q in p.iter().rev() {
        while upper.len() >= 2 && cross(&upper[upper.len() - 2], &upper[upper.len() - 1], q) <= 0.0 {
            upper.pop();
        }
        upper.push(*q);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Absolute area (shoelace).
pub fn polygon_area(poly: &[Pt]) -> f64 {
    signed_area(poly).abs()
}

pub fn signed_area(poly: &[Pt]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        s += a.x * b.y - b.x * a.y;
    }
    0.5 * s
}

/// Minimum width of a convex polygon (rotating-calipers style, O(n^2) – hulls are small).
/// This is the "shorter side" used by the margin rule.
pub fn min_width(hull: &[Pt]) -> f64 {
    let n = hull.len();
    if n < 2 {
        return 0.0;
    }
    if n == 2 {
        return 0.0;
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let d = b - a;
        let len = d.norm();
        if len < 1e-12 {
            continue;
        }
        let mut far: f64 = 0.0;
        for q in hull {
            let dist = ((q - a).x * d.y - (q - a).y * d.x).abs() / len;
            far = far.max(dist);
        }
        best = best.min(far);
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl BBox {
    pub fn of(points: &[Pt]) -> Option<BBox> {
        let mut it = points.iter().filter(|p| p.x.is_finite() && p.y.is_finite());
        let first = it.next()?;
        let mut b = BBox { x0: first.x, y0: first.y, x1: first.x, y1: first.y };
        for p in it {
            b.x0 = b.x0.min(p.x);
            b.y0 = b.y0.min(p.y);
            b.x1 = b.x1.max(p.x);
            b.y1 = b.y1.max(p.y);
        }
        Some(b)
    }
    pub fn width(&self) -> f64 {
        self.x1 - self.x0
    }
    pub fn height(&self) -> f64 {
        self.y1 - self.y0
    }
    pub fn area(&self) -> f64 {
        self.width().max(0.0) * self.height().max(0.0)
    }
    pub fn iou(&self, o: &BBox) -> f64 {
        let ix = (self.x1.min(o.x1) - self.x0.max(o.x0)).max(0.0);
        let iy = (self.y1.min(o.y1) - self.y0.max(o.y0)).max(0.0);
        let inter = ix * iy;
        let uni = self.area() + o.area() - inter;
        if uni <= 0.0 {
            0.0
        } else {
            inter / uni
        }
    }
    pub fn expand(&self, m: f64) -> BBox {
        BBox { x0: self.x0 - m, y0: self.y0 - m, x1: self.x1 + m, y1: self.y1 + m }
    }
}

/// Insert points along each edge of a closed polygon so that no segment exceeds `max_seg`.
pub fn densify_closed(poly: &[Pt], max_seg: f64) -> Vec<Pt> {
    let n = poly.len();
    if n < 2 || max_seg <= 0.0 {
        return poly.to_vec();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let steps = ((b - a).norm() / max_seg).ceil().max(1.0) as usize;
        for s in 0..steps {
            let t = s as f64 / steps as f64;
            out.push(a + (b - a) * t);
        }
    }
    out
}

pub fn centroid(points: &[Pt]) -> Pt {
    if points.is_empty() {
        return pt(0.0, 0.0);
    }
    let mut c = pt(0.0, 0.0);
    for p in points {
        c.x += p.x;
        c.y += p.y;
    }
    pt(c.x / points.len() as f64, c.y / points.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_and_width_of_rectangle() {
        let pts = vec![pt(0.0, 0.0), pt(10.0, 0.0), pt(10.0, 4.0), pt(0.0, 4.0), pt(5.0, 2.0), pt(3.0, 1.0)];
        let h = convex_hull(&pts);
        assert_eq!(h.len(), 4);
        assert!((polygon_area(&h) - 40.0).abs() < 1e-9);
        assert!((min_width(&h) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn densify_bounds_segment_length() {
        let sq = vec![pt(0.0, 0.0), pt(10.0, 0.0), pt(10.0, 10.0), pt(0.0, 10.0)];
        let d = densify_closed(&sq, 3.0);
        assert_eq!(d.len(), 16);
    }
}
