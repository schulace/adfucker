//! The operating point as a file (`extension/models/config.json`): every engine setting named
//! after native run2's flag (`seg_threshold` = `--seg-threshold`, ...), all required, so the
//! file states the whole operating point and mirrors a native command line one to one.

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;

use brandmask_segment::SegmentConfig;

use crate::{EngineOptions, TrackMode, TrackModel};

/// `config.json`. Keys starting with `_` are comments.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    #[serde(rename = "_comment", default)]
    pub comment: Option<serde_json::Value>,
    #[serde(rename = "_native", default)]
    pub native: Option<serde_json::Value>,
    pub seg_threshold: f32,
    pub seg_merge_px: u32,
    /// The segmenter's smallest segment (frame px; run2 uses the segmenter's default, 64).
    pub seg_min_area_px: f64,
    pub reclassify_every: usize,
    pub merge_gap: f32,
    pub max_classify: usize,
    pub top_segments: usize,
    pub group_gap: f64,
    pub hull_fill: f64,
    pub carry_frames: usize,
    pub carry_max_mad: f32,
    pub mask_hold: usize,
    pub carry_min_streak: usize,
    pub track: String,
    pub track_model: String,
    pub frame_budget_ms: f64,
    pub track_lost: usize,
    pub lock_recheck: usize,
    pub lock_unlock_strikes: usize,
    pub unknown_reclassify: usize,
    pub scene_cuts: bool,
    /// run2's fixed settings (not flags): 0.3, 5, 0.04.
    pub match_iou: f64,
    pub max_missing: usize,
    pub margin_frac: f64,
    /// The frame-time controller's target (ms); null = off. The extension's options page
    /// overrides it.
    pub frame_target_ms: Option<f64>,
}

impl RunConfig {
    pub fn parse(json: &str) -> Result<RunConfig> {
        serde_json::from_str(json).context("parsing config.json")
    }

    pub fn engine_options(&self) -> Result<EngineOptions> {
        Ok(EngineOptions {
            segment: SegmentConfig { threshold: self.seg_threshold, merge_px: self.seg_merge_px, min_area_px: self.seg_min_area_px },
            reclassify_every: self.reclassify_every,
            match_iou: self.match_iou,
            max_missing: self.max_missing,
            margin_frac: self.margin_frac,
            merge_gap_frac: self.merge_gap,
            group_gap_frac: self.group_gap,
            hull_fill_frac: self.hull_fill,
            carry_frames: self.carry_frames,
            carry_max_mad: self.carry_max_mad,
            mask_hold: self.mask_hold,
            carry_min_streak: self.carry_min_streak,
            max_classify_per_frame: self.max_classify,
            top_segments: self.top_segments,
            track_mode: TrackMode::parse(&self.track).ok_or_else(|| anyhow!("config.json: track {:?} is not block, region, region-kp or auto", self.track))?,
            track_model: TrackModel::parse(&self.track_model).ok_or_else(|| anyhow!("config.json: track_model {:?} is not homography or affine", self.track_model))?,
            frame_budget_ms: self.frame_budget_ms,
            track_lost: self.track_lost,
            lock_recheck: self.lock_recheck,
            lock_unlock_strikes: self.lock_unlock_strikes,
            unknown_reclassify: self.unknown_reclassify,
            scene_cuts: self.scene_cuts,
            frame_target_ms: self.frame_target_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_config_parses_and_mirrors_the_native_operating_point() {
        let text = include_str!("../../../extension/models/config.json");
        let o = RunConfig::parse(text).unwrap().engine_options().unwrap();
        assert_eq!(o.segment.threshold, 0.3);
        assert_eq!((o.max_classify_per_frame, o.top_segments, o.lock_recheck, o.lock_unlock_strikes, o.unknown_reclassify), (64, 8, 5, 2, 1));
        assert!(o.scene_cuts);
        assert_eq!(o.track_mode, TrackMode::RegionKp);
        assert!(RunConfig::parse(&text.replacen("\"seg_threshold\"", "\"seg_thresh\"", 1)).is_err(), "unknown keys are refused");
    }
}
