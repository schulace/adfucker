//! `brandmask prune-index`: find "hub" descriptors — library index entries that keep turning
//! up as neighbours of plain background patches — and write a mask that leaves them out of
//! the shared index (brandmask_detect::index::HUB_MASK_FILE). Votes go exactly as in
//! detection: each background keypoint votes for every index entry within `vote_slack` of
//! its best distance (k nearest).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};

use brandmask_core::features::BinaryDescriptors;
use brandmask_detect::index::{save_hub_mask, SharedIndex, HUB_MASK_FILE};
use brandmask_detect::{extractor_by_name, DetectorConfig};
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_library::Library;

/// Background frames: every clip directory under `root` after the first `skip`, `per_clip`
/// frames each, evenly spread.
fn background_frames(root: &Path, skip: usize, per_clip: usize) -> Result<Vec<PathBuf>> {
    let mut clips: Vec<PathBuf> = fs::read_dir(root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("DONE").exists()).collect();
    clips.sort();
    let mut out = Vec::new();
    for c in clips.iter().skip(skip) {
        let mut f: Vec<PathBuf> = fs::read_dir(c)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "png")).collect();
        f.sort();
        let step = (f.len() / per_clip.max(1)).max(1);
        out.extend(f.into_iter().step_by(step).take(per_clip));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
/// Writes `<out>/hub_mask.bin` (copy it into the library directory to use it).
pub fn cmd_prune_index(lib: &Library, backgrounds: &Path, skip: usize, per_clip: usize, max_hits: u32, max_frac: f64, extractor: &str, out: &Path, log: &mut dyn FnMut(&str)) -> Result<()> {
    let gpu = Arc::new(GpuContext::new()?);
    let Some(index) = SharedIndex::build_unmasked(lib, gpu.clone())? else { bail!("library has no keypoint features") };
    let ops = GpuFrameOps::new(gpu);
    let ex = extractor_by_name(extractor)?;
    let cfg = DetectorConfig::default();
    let frames = background_frames(backgrounds, skip, per_clip)?;
    log(&format!("prune-index: {} entries, {} background frames from {} (clips after the first {skip})", index.entries.len(), frames.len(), backgrounds.display()));
    let mut hits = vec![0u32; index.entries.len()];
    let mut votes = 0u64;
    for (i, f) in frames.iter().enumerate() {
        // As the detector sees a frame: gray + CLAHE on the GPU.
        let rgb = ops.upload_rgb(&image::open(f)?.to_rgb8());
        let mut enc = ops.encoder();
        let g = ops.gray(&mut enc, &rgb);
        let eq = ops.clahe(&mut enc, &g, cfg.clahe_tiles, cfg.clahe_clip);
        ops.submit(enc);
        let img = ops.read_gray(&eq)?;
        let feats = ex.extract(&img, None)?;
        let mut q = BinaryDescriptors::new(feats.descriptors.bytes_per);
        q.extend(&feats.descriptors);
        for nn in index.matcher.knn(&q, cfg.knn)? {
            let Some(&(_, d1)) = nn.first() else { continue };
            let limit = ((d1 as f32 * cfg.vote_slack) as u32).min(cfg.max_distance);
            for &(e, _) in nn.iter().take_while(|&&(_, d)| d <= limit) {
                hits[e] += 1;
                votes += 1;
            }
        }
        if (i + 1) % 25 == 0 {
            log(&format!("  {}/{} frames, {votes} background votes", i + 1, frames.len()));
        }
    }
    // Entries hit >= max_hits times are hubs, but never more than max_frac of a variant's
    // entries (its most-hit ones) are removed.
    let mut by_variant: Vec<Vec<usize>> = vec![Vec::new(); lib.entries.len()];
    for (i, e) in index.entries.iter().enumerate() {
        by_variant[e.variant].push(i);
    }
    let mut removed = vec![false; index.entries.len()];
    for ids in &mut by_variant {
        let cap = (ids.len() as f64 * max_frac).floor() as usize;
        ids.sort_by(|&a, &b| hits[b].cmp(&hits[a]));
        for &i in ids.iter().take(cap).take_while(|&&i| hits[i] >= max_hits) {
            removed[i] = true;
        }
    }
    let n_removed = removed.iter().filter(|&&r| r).count();
    let votes_removed: u64 = hits.iter().zip(&removed).filter(|(_, &r)| r).map(|(&h, _)| h as u64).sum();
    let mut hist = [0usize; 6];
    for &h in &hits {
        hist[match h {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=9 => 3,
            10..=49 => 4,
            _ => 5,
        }] += 1;
    }
    println!("hits per entry: 0: {}, 1: {}, 2-3: {}, 4-9: {}, 10-49: {}, >=50: {}", hist[0], hist[1], hist[2], hist[3], hist[4], hist[5]);
    println!("removing {n_removed} of {} entries ({:.1}%), which drew {:.1}% of the {votes} background votes", hits.len(), 100.0 * n_removed as f64 / hits.len() as f64, 100.0 * votes_removed as f64 / votes.max(1) as f64);
    let mut per: Vec<(String, usize, usize, u64)> = by_variant
        .iter()
        .enumerate()
        .filter(|(_, ids)| !ids.is_empty())
        .map(|(v, ids)| (lib.entries[v].template.id.to_string(), ids.iter().filter(|&&i| removed[i]).count(), ids.len(), ids.iter().map(|&i| hits[i] as u64).sum()))
        .collect();
    per.sort_by(|a, b| b.3.cmp(&a.3));
    println!("| variant | background votes | entries removed |");
    println!("|---|---:|---:|");
    for (name, r, n, h) in per.iter().take(15) {
        println!("| {name} | {h} | {r} / {n} |");
    }
    fs::create_dir_all(out)?;
    save_hub_mask(out, &removed)?;
    println!("hub mask -> {} (install as <library>/hub_mask.bin)", out.join(HUB_MASK_FILE).display());
    Ok(())
}
