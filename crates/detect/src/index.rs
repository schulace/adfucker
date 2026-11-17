//! One shared descriptor index over every view of every variant (PLAN.md Step 4). Entries
//! listed in the library's hub mask (`hub_mask.bin`, written by `brandmask prune-index`) are
//! left out: descriptors that keep matching plain background patches carry no brand
//! information and only cost k-NN time and false votes.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use brandmask_core::features::{BinaryDescriptors, KeyPoint};
use brandmask_gpu::{GpuContext, GpuHammingIndex};
use brandmask_library::Library;

pub struct IndexEntry {
    pub variant: usize,
    /// Keypoint in canonical template coordinates.
    pub kp: KeyPoint,
}

/// Bitset over the library's index entries in load order; set = left out.
pub const HUB_MASK_FILE: &str = "hub_mask.bin";

/// Reads `<library>/hub_mask.bin` (u64 entry count, then the bitset), if present.
pub fn load_hub_mask(root: &Path) -> Result<Option<(u64, Vec<u8>)>> {
    let p = root.join(HUB_MASK_FILE);
    if !p.exists() {
        return Ok(None);
    }
    let b = fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    if b.len() < 8 {
        bail!("{} is truncated", p.display());
    }
    let n = u64::from_le_bytes(b[..8].try_into().expect("8 bytes"));
    if b.len() as u64 != 8 + n.div_ceil(8) {
        bail!("{}: {} bytes for {n} entries", p.display(), b.len());
    }
    Ok(Some((n, b[8..].to_vec())))
}

/// Writes the hub mask for `n` entries (`removed[i]` = leave entry i out).
pub fn save_hub_mask(root: &Path, removed: &[bool]) -> Result<()> {
    let mut b = (removed.len() as u64).to_le_bytes().to_vec();
    let mut bits = vec![0u8; removed.len().div_ceil(8)];
    for (i, &r) in removed.iter().enumerate() {
        if r {
            bits[i / 8] |= 1 << (i % 8);
        }
    }
    b.extend(bits);
    fs::write(root.join(HUB_MASK_FILE), b)?;
    Ok(())
}

pub struct SharedIndex {
    pub entries: Vec<IndexEntry>,
    /// GPU-resident brute-force Hamming index over all entries' descriptors.
    pub matcher: GpuHammingIndex,
    pub extractor: String,
}

impl SharedIndex {
    /// The index without its hub mask (for computing one).
    pub fn build_unmasked(lib: &Library, gpu: Arc<GpuContext>) -> Result<Option<SharedIndex>> {
        Self::build_with(lib, gpu, None)
    }

    pub fn build(lib: &Library, gpu: Arc<GpuContext>) -> Result<Option<SharedIndex>> {
        let mask = load_hub_mask(&lib.root)?;
        Self::build_with(lib, gpu, mask)
    }

    fn build_with(lib: &Library, gpu: Arc<GpuContext>, mask: Option<(u64, Vec<u8>)>) -> Result<Option<SharedIndex>> {
        let total: u64 = lib.entries.iter().filter_map(|e| e.features.as_ref()).map(|f| f.keypoints.len() as u64).sum();
        if let Some((n, _)) = &mask {
            if *n != total {
                bail!("{}: hub mask is for {n} index entries, the library has {total}; re-run prune-index", lib.root.join(HUB_MASK_FILE).display());
            }
        }
        let keep = |i: usize| mask.as_ref().is_none_or(|(_, bits)| bits[i / 8] & (1 << (i % 8)) == 0);
        let mut entries = Vec::new();
        let mut desc = BinaryDescriptors::default();
        let mut gi = 0usize;
        let mut extractor: Option<String> = None;
        for (vi, e) in lib.entries.iter().enumerate() {
            let Some(f) = &e.features else { continue };
            match &extractor {
                None => extractor = Some(f.extractor.clone()),
                Some(x) if x != &f.extractor => bail!("library mixes extractors ({x} vs {}); rebuild with --force", f.extractor),
                _ => {}
            }
            if desc.is_empty() && desc.bytes_per == 0 {
                desc = BinaryDescriptors::new(f.descriptors.bytes_per);
            }
            for (k, kp) in f.keypoints.iter().enumerate() {
                if keep(gi + k) {
                    desc.push(f.descriptors.get(k));
                    entries.push(IndexEntry { variant: vi, kp: *kp });
                }
            }
            gi += f.keypoints.len();
        }
        let Some(extractor) = extractor else { return Ok(None) };
        let matcher = GpuHammingIndex::new(gpu, &desc)?;
        Ok(Some(SharedIndex { entries, matcher, extractor }))
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::process;

    use super::*;

    #[test]
    fn hub_mask_round_trips() {
        let dir = env::temp_dir().join(format!("brandmask-hubmask-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let removed: Vec<bool> = (0..37).map(|i| i % 3 == 0 || i == 36).collect();
        save_hub_mask(&dir, &removed).unwrap();
        let (n, bits) = load_hub_mask(&dir).unwrap().unwrap();
        assert_eq!(n, 37);
        for (i, &r) in removed.iter().enumerate() {
            assert_eq!(bits[i / 8] & (1 << (i % 8)) != 0, r, "entry {i}");
        }
        fs::remove_dir_all(&dir).unwrap();
        assert!(load_hub_mask(&dir).unwrap().is_none());
    }
}
