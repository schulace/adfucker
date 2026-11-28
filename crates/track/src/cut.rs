//! Scene cuts: a step (frame t-1 to t) after which nothing tracked before is still where it was.
//!
//! The frame is split into a coarse grid of blocks, each block matched against the next frame
//! within a small search radius ([`GpuBlockMatcher`], one launch for all blocks). The step's
//! *change* is the mean over blocks of the best match's MAD (gray levels): camera and object
//! motion within the radius are matched away, a new shot is not. A cut is a change that is both
//! high and a jump from the previous step's: shots that keep the change high from frame to frame
//! (snow, rain, flicker, a spinning wheel close up) are not cuts, the step into a new shot is.
//!
//! Calibrated on 6 held-out ads (9,285 steps): every cut ffmpeg finds at scene >= 0.4 (81) found,
//! none of the 9,045 steps under 0.1 flagged; on 9 unseen ads 144 of 145 cuts, no false ones in
//! 10,502 steps (`scripts/scenecut_probe.sh`, `scripts/scenecut_calib.ts`, decisions.md 4.4b).
//! Point flow (Lucas-Kanade residual or the coherence of a probe grid) separated cuts from snow
//! and fast hand-held motion far worse: LK finds *some* matching patch in a new shot.

use anyhow::Result;
use brandmask_gpu::{BoxMotion, GpuBlockMatcher, GpuGray};

#[derive(Clone, Debug)]
pub struct CutConfig {
    /// Block grid (columns, rows).
    pub cols: u32,
    pub rows: u32,
    /// Search radius (tracking-resolution pixels).
    pub radius: u32,
    /// A cut: mean best-match MAD at least `min_change` and at least `min_jump` over the
    /// previous step's.
    pub min_change: f32,
    pub min_jump: f32,
}

impl Default for CutConfig {
    fn default() -> Self {
        CutConfig { cols: 8, rows: 4, radius: 12, min_change: 30.0, min_jump: 20.0 }
    }
}

/// Decides cuts step by step (it keeps the previous step's change).
#[derive(Clone, Debug)]
pub struct CutDetector {
    pub cfg: CutConfig,
    prev: Option<f32>,
}

impl CutDetector {
    pub fn new(cfg: CutConfig) -> CutDetector {
        CutDetector { cfg, prev: None }
    }

    /// The grid's blocks ([x0, y0, x1, y1)) in a `w` x `h` frame.
    pub fn blocks(&self, w: u32, h: u32) -> Vec<[u32; 4]> {
        let (c, r) = (self.cfg.cols, self.cfg.rows);
        (0..r).flat_map(|j| (0..c).map(move |i| [i * w / c, j * h / r, (i + 1) * w / c, (j + 1) * h / r])).collect()
    }

    /// The change of a step from its blocks' matches.
    pub fn change(motion: &[BoxMotion]) -> f32 {
        if motion.is_empty() {
            return 0.0;
        }
        motion.iter().map(|m| m.mad).sum::<f32>() / motion.len() as f32
    }

    /// The change from `prev` to `cur` (one block-matching launch).
    pub async fn measure_async(&self, block: &GpuBlockMatcher, prev: &GpuGray, cur: &GpuGray) -> Result<f32> {
        let m = block.match_boxes_async(prev, cur, &self.blocks(prev.w, prev.h), self.cfg.radius).await?;
        Ok(Self::change(&m))
    }

    /// Records a step's change; true when the step is a cut. The first step after
    /// [`CutDetector::forget`] (no previous change to jump from) is never one.
    pub fn step(&mut self, change: f32) -> bool {
        let cut = self.prev.is_some_and(|p| change >= self.cfg.min_change && change - p >= self.cfg.min_jump);
        self.prev = Some(change);
        cut
    }

    /// Forgets the previous step (the frames are no longer consecutive: seek, new source).
    pub fn forget(&mut self) {
        self.prev = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_is_a_high_change_that_jumps() {
        let mut d = CutDetector::new(CutConfig::default());
        assert!(!d.step(60.0), "no previous step");
        assert!(!d.step(2.0));
        assert!(d.step(45.0), "still shot to a new one");
        assert!(!d.step(3.0));
        // Into snow: the first step is a jump, then high from step to step without one.
        assert!(d.step(40.0));
        for c in [55.0, 48.0, 64.0, 52.0] {
            assert!(!d.step(c), "sustained change {c}");
        }
        assert!(!d.step(25.0), "a jump, but too low");
        d.forget();
        assert!(!d.step(50.0));
    }

    /// Texture shifted by (sx, sy), with `seed` picking the pattern (another seed: another shot).
    fn scene(w: u32, h: u32, sx: f64, sy: f64, seed: f64) -> image::GrayImage {
        image::GrayImage::from_fn(w, h, |x, y| {
            let (x, y) = (x as f64 - sx, y as f64 - sy);
            let v = 128.0 + 45.0 * (x * 0.13 + seed).sin() * (y * 0.11 + 2.0 * seed).cos() + 40.0 * ((x - y) * 0.07 * (1.0 + 0.3 * seed)).sin() + 25.0 * ((x + 2.0 * y) * 0.29).sin();
            image::Luma([v.clamp(0.0, 255.0).round() as u8])
        })
    }

    #[test]
    fn motion_is_matched_away_and_a_new_shot_is_a_cut() {
        use brandmask_gpu::{GpuContext, GpuFrameOps};
        let ctx = std::sync::Arc::new(GpuContext::new().unwrap());
        let ops = GpuFrameOps::new(ctx.clone());
        let block = GpuBlockMatcher::new(ctx);
        let mut d = CutDetector::new(CutConfig::default());
        let (w, h) = (640, 360);
        let a = ops.upload_gray(&scene(w, h, 0.0, 0.0, 0.0));
        let pan = ops.upload_gray(&scene(w, h, 7.0, -4.0, 0.0));
        // Another shot: another pattern, and darker where this one is bright.
        let mut o = scene(w, h, 0.0, 0.0, 1.7);
        o.pixels_mut().for_each(|p| p[0] = 255 - p[0]);
        let other = ops.upload_gray(&o);
        let still = brandmask_gpu::block_on(d.measure_async(&block, &a, &a)).unwrap();
        let panned = brandmask_gpu::block_on(d.measure_async(&block, &a, &pan)).unwrap();
        let cut = brandmask_gpu::block_on(d.measure_async(&block, &pan, &other)).unwrap();
        assert!(still < 1.0 && panned < 3.0, "still {still}, panned {panned}");
        assert!(cut > 30.0, "new shot {cut}");
        assert!(!d.step(still) && !d.step(panned) && d.step(cut));
    }

    #[test]
    fn blocks_tile_the_frame() {
        let d = CutDetector::new(CutConfig::default());
        let b = d.blocks(640, 360);
        assert_eq!(b.len(), 32);
        assert_eq!(b[0], [0, 0, 80, 90]);
        assert_eq!(b[31], [560, 270, 640, 360]);
        let area: u32 = b.iter().map(|b| (b[2] - b[0]) * (b[3] - b[1])).sum();
        assert_eq!(area, 640 * 360);
    }
}
