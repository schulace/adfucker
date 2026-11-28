//! Tracking a masked region from frame to frame (carry a positively identified logo's mask
//! until it leaves the frame).
//!
//! - [`points`]: where to measure motion: a grid over the mask's region, or samples along its
//!   boundary (optionally inset).
//! - [`fit`]: robust motion models (translation, similarity, affine, homography) from the
//!   points' flows.
//! - [`tracker`]: one step of a mask's motion by GPU Lucas-Kanade flow
//!   ([`brandmask_gpu::GpuFlow`]) of region or edge points, or by block matching of its box
//!   ([`brandmask_gpu::GpuBlockMatcher`], run2's carry-forward).
//! - [`cut`]: scene cuts (a new shot: nothing tracked is where it was), by block matching a
//!   coarse grid.
//! - [`synth`]: sequences with known motion made from a still frame and a mask (accuracy eval).

pub mod cut;
pub mod fit;
pub mod points;
pub mod synth;
pub mod tracker;

pub use cut::{CutConfig, CutDetector};
pub use fit::{fit_motion, Fit, FitConfig, Model};
pub use tracker::{Carried, Method, StepResult, Tracker, TrackerConfig};
