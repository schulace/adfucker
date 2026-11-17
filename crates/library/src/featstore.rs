//! Canonical feature store: keypoints from all ASIFT views of a variant, mapped back to
//! canonical template coordinates, plus their binary descriptors. Simple little-endian
//! binary file so we don't need a serialisation dependency.

use std::fs;
use std::path::Path;

use anyhow::{bail, Result};

use brandmask_core::features::{BinaryDescriptors, KeyPoint};

const MAGIC: &[u8; 4] = b"BMF1";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CanonicalFeatures {
    pub extractor: String,
    pub keypoints: Vec<KeyPoint>,
    /// ASIFT view index each keypoint came from.
    pub view: Vec<u16>,
    pub descriptors: BinaryDescriptors,
}

impl CanonicalFeatures {
    pub fn len(&self) -> usize {
        self.keypoints.len()
    }
    pub fn is_empty(&self) -> bool {
        self.keypoints.is_empty()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut b = Vec::with_capacity(16 + self.keypoints.len() * 28 + self.descriptors.data.len());
        b.extend_from_slice(MAGIC);
        let name = self.extractor.as_bytes();
        b.extend_from_slice(&(name.len() as u32).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&(self.keypoints.len() as u32).to_le_bytes());
        b.extend_from_slice(&(self.descriptors.bytes_per as u32).to_le_bytes());
        for (k, v) in self.keypoints.iter().zip(&self.view) {
            for f in [k.x, k.y, k.size, k.angle, k.response] {
                b.extend_from_slice(&f.to_le_bytes());
            }
            b.extend_from_slice(&k.octave.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            b.extend_from_slice(&[0, 0]);
        }
        b.extend_from_slice(&self.descriptors.data);
        fs::write(path, b)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<CanonicalFeatures> {
        let b = fs::read(path)?;
        let mut pos = 0usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            if pos + n > b.len() {
                bail!("truncated feature file {}", path.display());
            }
            let s = &b[pos..pos + n];
            pos += n;
            Ok(s)
        };
        if take(4)? != MAGIC {
            bail!("bad magic in {}", path.display());
        }
        let u32_at = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let f32_at = |s: &[u8]| f32::from_le_bytes(s.try_into().unwrap());
        let name_len = u32_at(take(4)?) as usize;
        let extractor = String::from_utf8_lossy(take(name_len)?).into_owned();
        let n = u32_at(take(4)?) as usize;
        let bytes_per = u32_at(take(4)?) as usize;
        let mut keypoints = Vec::with_capacity(n);
        let mut view = Vec::with_capacity(n);
        for _ in 0..n {
            let r = take(28)?;
            keypoints.push(KeyPoint {
                x: f32_at(&r[0..4]),
                y: f32_at(&r[4..8]),
                size: f32_at(&r[8..12]),
                angle: f32_at(&r[12..16]),
                response: f32_at(&r[16..20]),
                octave: i32::from_le_bytes(r[20..24].try_into().unwrap()),
            });
            view.push(u16::from_le_bytes(r[24..26].try_into().unwrap()));
        }
        let data = take(n * bytes_per)?.to_vec();
        Ok(CanonicalFeatures { extractor, keypoints, view, descriptors: BinaryDescriptors { bytes_per, data } })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::process;

    #[test]
    fn roundtrip() {
        let f = CanonicalFeatures {
            extractor: "orb-lite".into(),
            keypoints: vec![KeyPoint { x: 1.0, y: 2.0, size: 31.0, angle: 0.5, response: 9.0, octave: 2 }],
            view: vec![7],
            descriptors: BinaryDescriptors { bytes_per: 4, data: vec![1, 2, 3, 4] },
        };
        let p = env::temp_dir().join(format!("bm-feat-{}.bin", process::id()));
        f.save(&p).unwrap();
        assert_eq!(CanonicalFeatures::load(&p).unwrap(), f);
        let _ = fs::remove_file(p);
    }
}
