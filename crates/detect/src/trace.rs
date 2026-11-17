//! Optional record of one keyframe's intermediate results, for inspection (`brandmask
//! trace-frame`). Only data that is already on the host is kept: tracing never adds a
//! GPU -> host copy, so GPU-only steps (frame equalisation, orientation maps, unused pyramid
//! levels, net activations) are not in it.

use image::GrayImage;

use crate::detector::Detection;
use crate::proposal::Heatmap;

/// One keypoint region as the extractor saw it (read back for CPU extraction anyway).
#[derive(Clone, Debug)]
pub struct RegionTrace {
    /// Equalised crop, at `scale` frame px per image px, placed at (ox, oy) in the frame.
    pub img: GrayImage,
    pub scale: f64,
    pub ox: f64,
    pub oy: f64,
    /// ORB keypoints in crop px: (x, y, size).
    pub keypoints: Vec<(f32, f32, f32)>,
}

/// One Hough cluster of a variant's votes and what the geometric fit made of it.
#[derive(Clone, Debug)]
pub struct ClusterTrace {
    pub variant: String,
    /// Correspondences in the cluster.
    pub size: usize,
    /// (model kind, inliers, coverage) when the fit was accepted.
    pub fit: Option<(String, usize, f64)>,
}

/// One shape candidate and its verification.
#[derive(Clone, Debug)]
pub struct CandidateTrace {
    pub level: usize,
    pub variant: String,
    pub rot_deg: f64,
    /// Edge-match score (0..1) and dense verification score (0..1).
    pub score: f32,
    pub verify: f64,
    pub passed: bool,
    /// Anchor in frame px and the template's longest side in frame px.
    pub frame_xy: (f64, f64),
    pub side: f64,
}

#[derive(Clone, Debug, Default)]
pub struct KeyframeTrace {
    /// Proposal heatmap and the frame rectangles (x0, y0, w, h) the matchers ran on.
    pub proposal: Option<Heatmap>,
    pub rects: Vec<(u32, u32, u32, u32)>,
    pub regions: Vec<RegionTrace>,
    /// Correspondences (votes) per variant group, most first.
    pub votes: Vec<(String, usize)>,
    pub clusters: Vec<ClusterTrace>,
    pub keypoint_dets: Vec<Detection>,
    /// Shape matcher hits above threshold, over all levels.
    pub shape_hits: usize,
    pub candidates: Vec<CandidateTrace>,
    /// Pyramid levels read back for verification: (level, image, frame px per level px, ox, oy).
    pub shape_levels: Vec<(usize, GrayImage, f64, f64, f64)>,
    pub shape_dets: Vec<Detection>,
    /// After score normalisation and NMS: what the tracker receives.
    pub merged: Vec<Detection>,
}
