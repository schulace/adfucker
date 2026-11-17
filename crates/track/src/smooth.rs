//! Temporal smoothing of geometry. A 5x5 grid of template points is mapped through each
//! frame's geometry, each point is One-Euro filtered, and the geometry is refit from the
//! smoothed grid (homography stays a homography; curved models become a TPS).

use std::f64::consts::PI;

use brandmask_core::geom::{pt, Pt};
use brandmask_core::warp::{grid_points, Geometry, Homography, Tps, Warp};

#[derive(Clone, Debug)]
pub struct OneEuroConfig {
    pub min_cutoff: f64,
    pub beta: f64,
    pub d_cutoff: f64,
}

impl Default for OneEuroConfig {
    fn default() -> Self {
        OneEuroConfig { min_cutoff: 1.5, beta: 0.02, d_cutoff: 1.0 }
    }
}

fn alpha(cutoff: f64, dt: f64) -> f64 {
    let tau = 1.0 / (2.0 * PI * cutoff);
    1.0 / (1.0 + tau / dt)
}

#[derive(Clone, Debug)]
struct OneEuro2 {
    x: Option<Pt>,
    dx: Pt,
}

impl OneEuro2 {
    fn new() -> Self {
        OneEuro2 { x: None, dx: pt(0.0, 0.0) }
    }
    fn filter(&mut self, v: Pt, dt: f64, cfg: &OneEuroConfig) -> Pt {
        let Some(prev) = self.x else {
            self.x = Some(v);
            return v;
        };
        let raw_d = pt((v.x - prev.x) / dt, (v.y - prev.y) / dt);
        let ad = alpha(cfg.d_cutoff, dt);
        self.dx = pt(ad * raw_d.x + (1.0 - ad) * self.dx.x, ad * raw_d.y + (1.0 - ad) * self.dx.y);
        let speed = (self.dx.x * self.dx.x + self.dx.y * self.dx.y).sqrt();
        let a = alpha(cfg.min_cutoff + cfg.beta * speed, dt);
        let out = pt(a * v.x + (1.0 - a) * prev.x, a * v.y + (1.0 - a) * prev.y);
        self.x = Some(out);
        out
    }
}

pub struct GeometrySmoother {
    cfg: OneEuroConfig,
    grid: Vec<Pt>,
    filters: Vec<OneEuro2>,
}

pub struct Smoothed {
    pub geometry: Geometry,
    /// Max distance between raw and smoothed grid points (px). Large = lagging.
    pub lag_px: f64,
}

impl GeometrySmoother {
    pub fn new(template_w: f64, template_h: f64, cfg: OneEuroConfig) -> Self {
        let grid = grid_points(template_w, template_h, 5);
        let filters = vec![OneEuro2::new(); grid.len()];
        GeometrySmoother { cfg, grid, filters }
    }

    pub fn reset(&mut self) {
        for f in &mut self.filters {
            *f = OneEuro2::new();
        }
    }

    pub fn update(&mut self, g: &Geometry, dt: f64) -> Smoothed {
        let raw: Vec<Pt> = self.grid.iter().map(|p| g.map(p)).collect();
        let sm: Vec<Pt> = raw.iter().zip(self.filters.iter_mut()).map(|(r, f)| f.filter(*r, dt, &self.cfg)).collect();
        let lag_px = raw.iter().zip(&sm).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max);
        let geometry = match g {
            Geometry::Homography(_) => Homography::fit_dlt(&self.grid, &sm).map(Geometry::Homography),
            _ => Tps::fit(&self.grid, &sm, 1e-4).map(Geometry::Tps),
        }
        .unwrap_or_else(|| g.clone());
        Smoothed { geometry, lag_px }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::rng::Rng;
    use brandmask_core::warp::Similarity;

    #[test]
    fn reduces_jitter_on_static_logo() {
        let mut s = GeometrySmoother::new(100.0, 50.0, OneEuroConfig::default());
        let mut rng = Rng::new(1);
        let mut raw_err = 0.0;
        let mut sm_err = 0.0;
        for _ in 0..60 {
            let sim = Similarity { scale: 1.0, angle: 0.0, tx: 200.0 + rng.normal(), ty: 100.0 + rng.normal() };
            let out = s.update(&Geometry::Homography(Homography::from_similarity(&sim)), 1.0 / 30.0);
            let c = pt(50.0, 25.0);
            raw_err += ((sim.tx - 200.0).powi(2) + (sim.ty - 100.0).powi(2)).sqrt();
            let p = out.geometry.map(&c);
            sm_err += ((p.x - 250.0).powi(2) + (p.y - 125.0).powi(2)).sqrt();
        }
        assert!(sm_err < 0.6 * raw_err, "{sm_err} vs {raw_err}");
    }
}
