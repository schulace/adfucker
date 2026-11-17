//! Step 3.1: base region from the silhouette, in template space.

use image::GrayImage;

use brandmask_core::geom::{convex_hull, polygon_area, pt, Pt};
use brandmask_core::raster::{connected_components, edt_sq, Component};
use brandmask_core::template::HullOverride;

#[derive(Clone, Debug)]
pub struct HullConfig {
    /// Components closer than `gap_factor * logo_height` share a hull.
    pub gap_factor: f64,
}

impl Default for HullConfig {
    fn default() -> Self {
        HullConfig { gap_factor: 0.5 }
    }
}

#[derive(Clone, Debug)]
pub struct TemplateHull {
    /// Convex polygon in template pixel coordinates (pixel corners, so it fully covers pixels).
    pub polygon: Vec<Pt>,
    pub area: f64,
    /// Indices into the component list (scan order).
    pub components: Vec<usize>,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        UnionFind { parent: (0..n).collect() }
    }
    fn find(&mut self, i: usize) -> usize {
        let mut r = i;
        while self.parent[r] != r {
            r = self.parent[r];
        }
        let mut j = i;
        while self.parent[j] != r {
            let next = self.parent[j];
            self.parent[j] = r;
            j = next;
        }
        r
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Union components whose pixel-to-pixel distance is below `gap`, restricted to `members`.
fn group_by_gap(labels: &[u32], comps: &[Component], w: u32, h: u32, gap: f64, members: &[usize], uf: &mut UnionFind) {
    let in_set: Vec<bool> = {
        let mut v = vec![false; comps.len()];
        for &m in members {
            v[m] = true;
        }
        v
    };
    let g = gap.ceil() as i64 + 1;
    for &i in members {
        let c = &comps[i];
        let x0 = (c.x0 as i64 - g).max(0) as u32;
        let y0 = (c.y0 as i64 - g).max(0) as u32;
        let x1 = ((c.x1 as i64 + g) as u32).min(w - 1);
        let y1 = ((c.y1 as i64 + g) as u32).min(h - 1);
        let rw = x1 - x0 + 1;
        let rh = y1 - y0 + 1;
        let roi = GrayImage::from_fn(rw, rh, |x, y| {
            let l = labels[((y + y0) * w + x + x0) as usize];
            image::Luma([if l == c.label { 255 } else { 0 }])
        });
        let d = edt_sq(&roi, 128);
        let gap2 = (gap * gap) as f32;
        for y in 0..rh {
            for x in 0..rw {
                let l = labels[((y + y0) * w + x + x0) as usize];
                if l == 0 || l == c.label {
                    continue;
                }
                let j = (l - 1) as usize;
                if in_set[j] && d[(y * rw + x) as usize] < gap2 {
                    uf.union(i, j);
                }
            }
        }
    }
}

fn hull_of_components(labels: &[u32], comps: &[Component], w: u32, group: &[usize]) -> Vec<Pt> {
    let mut pts = Vec::new();
    for &ci in group {
        let c = &comps[ci];
        let lab = c.label;
        for y in c.y0..=c.y1 {
            for x in c.x0..=c.x1 {
                if labels[(y * w + x) as usize] != lab {
                    continue;
                }
                // Only boundary pixels matter for the hull; checking 4-neighbours is cheap.
                let on = |xx: i64, yy: i64| -> bool {
                    xx >= 0 && yy >= 0 && (xx as u32) < w && labels.get((yy as u32 * w + xx as u32) as usize) == Some(&lab)
                };
                let (xi, yi) = (x as i64, y as i64);
                if on(xi - 1, yi) && on(xi + 1, yi) && on(xi, yi - 1) && on(xi, yi + 1) {
                    continue;
                }
                let (xf, yf) = (x as f64, y as f64);
                pts.extend_from_slice(&[pt(xf, yf), pt(xf + 1.0, yf), pt(xf, yf + 1.0), pt(xf + 1.0, yf + 1.0)]);
            }
        }
    }
    convex_hull(&pts)
}

/// Compute the template-space hulls for a silhouette.
pub fn template_hulls(silhouette: &GrayImage, cfg: &HullConfig, ov: Option<&HullOverride>) -> Vec<TemplateHull> {
    let (w, h) = silhouette.dimensions();
    let (labels, comps) = connected_components(silhouette, 128);
    if comps.is_empty() {
        return Vec::new();
    }
    let y0 = comps.iter().map(|c| c.y0).min().unwrap();
    let y1 = comps.iter().map(|c| c.y1).max().unwrap();
    let logo_h = (y1 - y0 + 1) as f64;
    let mut uf = UnionFind::new(comps.len());
    let all: Vec<usize> = (0..comps.len()).collect();
    match ov {
        Some(HullOverride::Single) => {
            for i in 1..comps.len() {
                uf.union(0, i);
            }
        }
        Some(HullOverride::GapFactor { factor }) => {
            group_by_gap(&labels, &comps, w, h, factor * logo_h, &all, &mut uf);
        }
        Some(HullOverride::Rects { rects }) => {
            let mut rest = Vec::new();
            let mut first_in_rect: Vec<Option<usize>> = vec![None; rects.len()];
            for (i, c) in comps.iter().enumerate() {
                let cx = 0.5 * (c.x0 + c.x1 + 1) as f64;
                let cy = 0.5 * (c.y0 + c.y1 + 1) as f64;
                match rects.iter().position(|r| cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3]) {
                    Some(ri) => match first_in_rect[ri] {
                        Some(f) => uf.union(f, i),
                        None => first_in_rect[ri] = Some(i),
                    },
                    None => rest.push(i),
                }
            }
            group_by_gap(&labels, &comps, w, h, cfg.gap_factor * logo_h, &rest, &mut uf);
        }
        None => group_by_gap(&labels, &comps, w, h, cfg.gap_factor * logo_h, &all, &mut uf),
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut root_to_group: Vec<Option<usize>> = vec![None; comps.len()];
    for i in 0..comps.len() {
        let r = uf.find(i);
        match root_to_group[r] {
            Some(g) => groups[g].push(i),
            None => {
                root_to_group[r] = Some(groups.len());
                groups.push(vec![i]);
            }
        }
    }
    groups
        .into_iter()
        .map(|g| {
            let polygon = hull_of_components(&labels, &comps, w, &g);
            let area = polygon_area(&polygon);
            TemplateHull { polygon, area, components: g }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn rect(m: &mut GrayImage, x0: u32, y0: u32, x1: u32, y1: u32) {
        for y in y0..y1 {
            for x in x0..x1 {
                m.put_pixel(x, y, Luma([255]));
            }
        }
    }

    #[test]
    fn letters_close_together_share_one_hull() {
        // Three "letters" 20 px tall with 4 px gaps -> one wordmark hull.
        let mut m = GrayImage::new(100, 40);
        rect(&mut m, 10, 10, 20, 30);
        rect(&mut m, 24, 10, 34, 30);
        rect(&mut m, 38, 15, 48, 30);
        let hulls = template_hulls(&m, &HullConfig::default(), None);
        assert_eq!(hulls.len(), 1);
        // Hull covers the notch above the third letter (convex), so area > pixel count.
        assert!(hulls[0].area >= 38.0 * 20.0 - 40.0 && hulls[0].area < 38.0 * 20.0 + 1.0);
    }

    #[test]
    fn far_icon_and_wordmark_get_separate_hulls_unless_overridden() {
        let mut m = GrayImage::new(200, 40);
        rect(&mut m, 5, 10, 25, 30); // icon
        rect(&mut m, 120, 10, 190, 30); // wordmark, gap 95 px >> 0.5*20
        let hulls = template_hulls(&m, &HullConfig::default(), None);
        assert_eq!(hulls.len(), 2);
        let single = template_hulls(&m, &HullConfig::default(), Some(&HullOverride::Single));
        assert_eq!(single.len(), 1);
        let gap = template_hulls(&m, &HullConfig::default(), Some(&HullOverride::GapFactor { factor: 6.0 }));
        assert_eq!(gap.len(), 1);
    }

    #[test]
    fn ring_hull_covers_hole() {
        let mut m = GrayImage::new(60, 60);
        for y in 0..60u32 {
            for x in 0..60u32 {
                let d = ((x as f64 - 30.0).powi(2) + (y as f64 - 30.0).powi(2)).sqrt();
                if (15.0..20.0).contains(&d) {
                    m.put_pixel(x, y, Luma([255]));
                }
            }
        }
        let hulls = template_hulls(&m, &HullConfig::default(), None);
        assert_eq!(hulls.len(), 1);
        assert!(hulls[0].area > 3.0 * 20.0 * 20.0);
    }
}
