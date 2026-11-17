//! Video tracking (PLAN.md per-frame step 3): KLT tracked points -> per-frame geometry
//! refit -> temporal smoothing -> periodic re-verification, with N-of-M hysteresis.

pub mod klt;
pub mod smooth;
pub mod tracker;

pub use klt::{PointTracker, PyramidalLk};
pub use tracker::{TrackConfig, TrackManager, TrackOutput};

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::geom::pt;
    use brandmask_core::ids::VariantId;
    use brandmask_core::rng::Rng;
    use brandmask_core::warp::{Geometry, Homography, Similarity, Warp};
    use brandmask_detect::fit::template_info;
    use brandmask_detect::{Detection, DetectionSource};
    use image::{GrayImage, Luma};

    fn scene(dx: f64) -> GrayImage {
        let mut rng = Rng::new(9);
        let blobs: Vec<(f64, f64, f64, u8)> = (0..80).map(|_| (rng.range(0.0, 100.0), rng.range(0.0, 60.0), rng.range(2.0, 6.0), rng.below(256) as u8)).collect();
        GrayImage::from_fn(320, 200, |x, y| {
            let (u, v) = (x as f64 - 100.0 - dx, y as f64 - 70.0);
            let mut val = 128u8;
            for (cx, cy, r, c) in &blobs {
                if (u - cx).abs() < *r && (v - cy).abs() < *r {
                    val = *c;
                }
            }
            Luma([val])
        })
    }

    fn det(dx: f64) -> Detection {
        let h = Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: 100.0 + dx, ty: 70.0 });
        let mut rng = Rng::new(1);
        let inliers = (0..40)
            .map(|_| {
                let t = pt(rng.range(8.0, 92.0), rng.range(8.0, 52.0));
                (t, h.map(&t))
            })
            .collect();
        Detection { variant: 0, id: VariantId::new("acme", "primary"), geometry: Geometry::Homography(h), inliers, coverage: 0.9, score: 40.0, source: DetectionSource::Keypoint, evidence: [40.0, 0.9, f64::NAN, f64::NAN] }
    }

    #[test]
    fn track_follows_motion_and_disappears_after_misses() {
        let infos = vec![template_info(100.0, 60.0, vec![pt(0.0, 0.0), pt(100.0, 0.0), pt(100.0, 60.0), pt(0.0, 60.0)])];
        let mut tm = TrackManager::new(TrackConfig::default(), Box::new(PyramidalLk::default()));
        let f0 = scene(0.0);
        let out = tm.step(None, &f0, Some(&[det(0.0)]), &infos);
        assert_eq!(out.len(), 1, "strong detection confirms immediately");
        let mut prev = f0;
        for k in 1..=10 {
            let f = scene(2.0 * k as f64);
            let out = tm.step(Some(&prev), &f, None, &infos);
            assert_eq!(out.len(), 1);
            let c = out[0].raw.map(&pt(50.0, 30.0));
            assert!((c.x - (150.0 + 2.0 * k as f64)).abs() < 1.5, "frame {k}: {c:?}");
            prev = f;
        }
        // Logo removed: blank frames -> KLT fails -> track dies after N-of-M misses.
        let blank = GrayImage::from_pixel(320, 200, Luma([128]));
        let mut alive = 0;
        for _ in 0..6 {
            alive = tm.step(Some(&prev), &blank, Some(&[]), &infos).len();
            prev = blank.clone();
        }
        assert_eq!(alive, 0);
    }
}
