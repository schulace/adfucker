//! Detection: local features, the shared descriptor index, Hough clustering, geometric
//! model fitting (homography / cylinder / TPS) and the low-texture shape matcher.
//!
//! Feature extraction is the pure-Rust `orb::OrbLite` until it moves to the GPU.

pub mod preprocess;
pub mod orb;
pub mod hough;
pub mod ransac;
pub mod fit;
pub mod index;
pub mod calibration;
pub mod detector;
pub mod palette;
pub mod proposal;
pub mod edge_probe;
pub mod trace;

use brandmask_core::features::FeatureExtractor;

pub use detector::{Detection, DetectionSource, Detector, DetectorConfig};

/// Names accepted by [`extractor_by_name`].
pub fn available_extractors() -> Vec<&'static str> {
    vec!["orb-lite"]
}

pub fn extractor_by_name(name: &str) -> anyhow::Result<Box<dyn FeatureExtractor>> {
    match name {
        "orb-lite" => Ok(Box::new(orb::OrbLite::default())),
        other => anyhow::bail!("unknown extractor '{other}' (available: {:?})", available_extractors()),
    }
}

/// Extractor used when building the library. Templates are large (~800 px) while logos in
/// frames can be 20-100 px, so template features need a much deeper scale pyramid than
/// frame features (descriptors stay compatible: same name, same patch/pattern).
pub fn library_extractor_by_name(name: &str) -> anyhow::Result<Box<dyn FeatureExtractor>> {
    match name {
        "orb-lite" => Ok(Box::new(orb::OrbLite::new(orb::OrbConfig { n_features: 4000, n_levels: 14, ..Default::default() }))),
        other => extractor_by_name(other),
    }
}

/// The only extractor until feature extraction moves to the GPU.
pub fn default_extractor_name() -> &'static str {
    "orb-lite"
}
