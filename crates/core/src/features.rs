//! Local-feature types and the extractor trait. Implementation: ORB-lite in
//! `brandmask-detect` (to be replaced by a GPU extractor).

use anyhow::Result;
use image::GrayImage;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeyPoint {
    pub x: f32,
    pub y: f32,
    /// Diameter of the described patch in pixels.
    pub size: f32,
    /// Orientation in radians.
    pub angle: f32,
    pub response: f32,
    pub octave: i32,
}

/// Packed binary descriptors (ORB: 32 bytes, AKAZE MLDB: 61 bytes).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BinaryDescriptors {
    pub bytes_per: usize,
    pub data: Vec<u8>,
}

impl BinaryDescriptors {
    pub fn new(bytes_per: usize) -> Self {
        BinaryDescriptors { bytes_per, data: Vec::new() }
    }
    pub fn len(&self) -> usize {
        if self.bytes_per == 0 {
            0
        } else {
            self.data.len() / self.bytes_per
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, i: usize) -> &[u8] {
        &self.data[i * self.bytes_per..(i + 1) * self.bytes_per]
    }
    pub fn push(&mut self, d: &[u8]) {
        debug_assert_eq!(d.len(), self.bytes_per);
        self.data.extend_from_slice(d);
    }
    pub fn extend(&mut self, other: &BinaryDescriptors) {
        // A variant with no keypoints carries an empty, size-less block (bytes_per = 0).
        if other.data.is_empty() {
            return;
        }
        if self.bytes_per == 0 {
            self.bytes_per = other.bytes_per;
        }
        assert_eq!(self.bytes_per, other.bytes_per, "descriptor size mismatch");
        self.data.extend_from_slice(&other.data);
    }
}

pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    let mut d = 0u32;
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        let xa = u64::from_le_bytes(x.try_into().unwrap());
        let yb = u64::from_le_bytes(y.try_into().unwrap());
        d += (xa ^ yb).count_ones();
    }
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        d += (x ^ y).count_ones();
    }
    d
}

#[derive(Clone, Debug, Default)]
pub struct Features {
    pub keypoints: Vec<KeyPoint>,
    pub descriptors: BinaryDescriptors,
}

pub trait FeatureExtractor: Send + Sync {
    fn name(&self) -> &str;
    /// Detect + describe. `mask` (same size as `img`) restricts keypoints to pixels > 0.
    fn extract(&self, img: &GrayImage, mask: Option<&GrayImage>) -> Result<Features>;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hamming_counts_bits() {
        let a = [0xFFu8; 32];
        let mut b = [0xFFu8; 32];
        b[3] = 0x0F;
        b[31] = 0xFE;
        assert_eq!(hamming(&a, &b), 5);
    }

    #[test]
    fn extend_skips_empty_blocks_from_featureless_variants() {
        let mut all = BinaryDescriptors::new(0);
        let mut a = BinaryDescriptors::new(61);
        a.push(&[1u8; 61]);
        all.extend(&a);
        all.extend(&BinaryDescriptors::new(0));
        all.extend(&BinaryDescriptors::new(61));
        assert_eq!(all.bytes_per, 61);
        assert_eq!(all.len(), 1);
    }
}
