//! The frame-time controller (extension/DESIGN.md §3.5): keeps a smoothed frame time at or under
//! a target by adjusting the classifier budget (most crops classified per frame) between
//! [`MIN_BUDGET`] and [`MAX_BUDGET`]; at the minimum budget and still over target it processes
//! every other frame (masks carried by flow in between).
//!
//! Off unless a target is set: native run2's defaults are unchanged (`--frame-target-ms`).

/// Fewest crops classified per frame under the controller.
pub const MIN_BUDGET: usize = 4;
/// Most crops classified per frame under the controller.
pub const MAX_BUDGET: usize = 16;
/// Weight of the newest frame in the smoothed frame time.
const EMA_NEW: f64 = 0.15;
/// Frames between budget changes (lets the EMA settle on the new budget).
const COOLDOWN: usize = 8;
/// With headroom (EMA under this fraction of the target) the budget rises.
const RAISE_BELOW: f64 = 0.8;
/// Every-other-frame mode ends once the EMA of processed frames is under this fraction of
/// twice the target (each processed frame then has two frame intervals).
const UNSKIP_BELOW: f64 = 0.45;

#[derive(Clone, Debug)]
pub struct FrameTimeController {
    target_ms: f64,
    budget: usize,
    ema_ms: Option<f64>,
    since_change: usize,
    /// Every other frame is processed (the rest are flow-only).
    alternate: bool,
    /// Frames seen in alternate mode (the odd ones are flow-only).
    tick: u64,
}

impl FrameTimeController {
    /// A controller for `target_ms` (clamped to 8-33 ms), starting at the maximum budget.
    pub fn new(target_ms: f64) -> FrameTimeController {
        FrameTimeController { target_ms: target_ms.clamp(8.0, 33.0), budget: MAX_BUDGET, ema_ms: None, since_change: 0, alternate: false, tick: 0 }
    }

    pub fn target_ms(&self) -> f64 {
        self.target_ms
    }

    pub fn set_target_ms(&mut self, ms: f64) {
        self.target_ms = ms.clamp(8.0, 33.0);
        self.since_change = 0;
    }

    /// Most crops classified in the next processed frame.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Smoothed time of a processed frame (ms).
    pub fn ema_ms(&self) -> Option<f64> {
        self.ema_ms
    }

    /// Whether every other frame is flow-only.
    pub fn alternating(&self) -> bool {
        self.alternate
    }

    /// Whether the next frame runs the whole pipeline (else flow only). Call once per frame.
    pub fn next_is_full(&mut self) -> bool {
        if !self.alternate {
            return true;
        }
        self.tick += 1;
        self.tick % 2 == 1
    }

    /// Records the time of a fully processed frame (flow-only frames are not recorded).
    pub fn frame_done(&mut self, ms: f64) {
        let e = self.ema_ms.map_or(ms, |e| (1.0 - EMA_NEW) * e + EMA_NEW * ms);
        self.ema_ms = Some(e);
        self.since_change += 1;
        if self.since_change < COOLDOWN {
            return;
        }
        let t = self.target_ms;
        if self.alternate {
            if e < UNSKIP_BELOW * 2.0 * t {
                self.alternate = false;
                self.since_change = 0;
            }
            return;
        }
        if e > t {
            if self.budget > MIN_BUDGET {
                // Proportional step down: a quarter of the budget, at least one crop.
                self.budget = (self.budget - (self.budget / 4).max(1)).max(MIN_BUDGET);
            } else {
                self.alternate = true;
                self.tick = 0;
            }
            self.since_change = 0;
        } else if e < RAISE_BELOW * t && self.budget < MAX_BUDGET {
            self.budget += 1;
            self.since_change = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame costs `base` + `per_crop` x budget (alternate mode: the processed frame).
    fn settle(c: &mut FrameTimeController, base: f64, per_crop: f64, frames: usize) {
        for _ in 0..frames {
            if c.next_is_full() {
                c.frame_done(base + per_crop * c.budget() as f64);
            }
        }
    }

    #[test]
    fn budget_drops_over_target_and_settles_under_it() {
        let mut c = FrameTimeController::new(16.0);
        assert_eq!(c.budget(), MAX_BUDGET);
        // 8 ms + 1 ms per crop: 16 crops = 24 ms; under 16 ms needs at most 8 crops.
        settle(&mut c, 8.0, 1.0, 400);
        assert!((MIN_BUDGET..=8).contains(&c.budget()), "budget {}", c.budget());
        assert!(!c.alternating());
        assert!(c.ema_ms().unwrap() <= 16.0 + 1.0);
    }

    #[test]
    fn no_oscillation_once_settled() {
        let mut c = FrameTimeController::new(16.0);
        settle(&mut c, 8.0, 1.0, 400);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..400 {
            c.frame_done(8.0 + c.budget() as f64);
            seen.insert(c.budget());
        }
        assert!(seen.len() <= 2, "budget wanders over {seen:?}");
    }

    #[test]
    fn headroom_raises_the_budget_to_the_maximum() {
        let mut c = FrameTimeController::new(33.0);
        settle(&mut c, 30.0, 1.0, 200);
        assert!(c.budget() < MAX_BUDGET);
        settle(&mut c, 2.0, 0.2, 400);
        assert_eq!(c.budget(), MAX_BUDGET);
    }

    #[test]
    fn at_the_minimum_budget_every_other_frame_is_processed_and_it_recovers() {
        let mut c = FrameTimeController::new(16.0);
        settle(&mut c, 20.0, 0.5, 400);
        assert_eq!(c.budget(), MIN_BUDGET);
        assert!(c.alternating());
        let fulls = (0..100).filter(|_| c.next_is_full()).count();
        assert_eq!(fulls, 50);
        settle(&mut c, 3.0, 0.2, 200);
        assert!(!c.alternating());
    }

    #[test]
    fn target_is_clamped() {
        assert_eq!(FrameTimeController::new(1.0).target_ms(), 8.0);
        assert_eq!(FrameTimeController::new(100.0).target_ms(), 33.0);
    }
}
