//! Accuracy parity with the Python evaluation on real test crops (fixture written by
//! scripts/cls_parity_fixture.sh): brand top-1 at every requested level, both from the
//! Python evaluation's own 48 px inputs (model + head parity) and from our GPU crop path on
//! the synth frames (end-to-end parity).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use brandmask_core::geom::BBox;
use brandmask_gpu::GpuFrameOps;

use crate::burn_gpu::BurnGpu;
use crate::classifier::{Classifier, LevelConfig};
use crate::head::{Label, LevelHead};
use crate::levels::Grouping;
use crate::model::{CropBatch, Embeddings};
use crate::weights::SafetensorsFile;

#[derive(Clone, Debug, Deserialize)]
pub struct ParityItem {
    pub clip: String,
    pub frame: u32,
    pub inst: u32,
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    pub variant: String,
    pub vis: f64,
}

#[derive(Deserialize)]
struct FixtureFile {
    set: String,
    items: Vec<ParityItem>,
}

pub struct ParityFixture {
    pub set: String,
    pub items: Vec<ParityItem>,
    /// The Python evaluation's model inputs, [n, 3, 48, 48].
    pub x48: Vec<f32>,
}

impl ParityFixture {
    /// Loads `parity.json` + `parity.safetensors` from `dir`, keeping the first `limit` items
    /// (0 = all).
    pub fn load(dir: &Path, limit: usize) -> Result<ParityFixture> {
        let p = dir.join("parity.json");
        let f: FixtureFile = serde_json::from_str(&fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?).with_context(|| format!("parsing {}", p.display()))?;
        let x = SafetensorsFile::open(&dir.join("parity.safetensors"))?.f32("x48")?;
        ensure!(x.shape == [f.items.len(), 3, 48, 48], "x48 is {:?} for {} items", x.shape, f.items.len());
        let n = if limit == 0 { f.items.len() } else { limit.min(f.items.len()) };
        let mut items = f.items;
        items.truncate(n);
        let mut x48 = x.data;
        x48.truncate(n * 3 * 48 * 48);
        Ok(ParityFixture { set: f.set, items, x48 })
    }
}

/// Top-1 counts at one level.
#[derive(Clone, Debug, Default)]
pub struct LevelCounts {
    pub n: usize,
    pub correct: usize,
    pub n_ge80: usize,
    pub correct_ge80: usize,
}

impl LevelCounts {
    pub fn top1(&self) -> f64 {
        self.correct as f64 / self.n.max(1) as f64
    }

    pub fn top1_ge80(&self) -> f64 {
        self.correct_ge80 as f64 / self.n_ge80.max(1) as f64
    }
}

pub struct ParityReport {
    /// Per input path ("python-48px", "gpu-crops") and level name.
    pub counts: BTreeMap<(String, String), LevelCounts>,
    /// GPU-crop path vs Python inputs: mean and minimum embedding cosine, and the share of
    /// crops with the same brand-level argmax.
    pub cos_mean: f64,
    pub cos_min: f64,
    pub same_brand: f64,
}

/// Embeds `crops`, counts top-1 hits at every level; returns the embeddings and each crop's
/// brand-level argmax. `variants` are the items' variant indices.
fn score_batch(cls: &Classifier, levels: &[(String, LevelHead)], items: &[&ParityItem], variants: &[usize], crops: &CropBatch, path: &str, counts: &mut BTreeMap<(String, String), LevelCounts>) -> Result<(Embeddings, Vec<usize>)> {
    let e = cls.embed(crops);
    let mut brand_top = Vec::new();
    for (name, lh) in levels {
        let s = cls.head.scores(lh, &e)?;
        if brand_top.is_empty() {
            brand_top = (0..s.n).map(|i| {
                let r = s.brand_row(i);
                (0..r.len()).fold(0, |b, k| if r[k] > r[b] { k } else { b })
            }).collect();
        }
        let c = counts.entry((path.to_string(), name.clone())).or_default();
        for (i, (it, &v)) in items.iter().zip(variants).enumerate() {
            let d = cls.head.decide(lh, &s, i, cls.threshold());
            let ok = d.label == Label::Group(lh.grouping.variant_group[v]);
            c.n += 1;
            c.correct += ok as usize;
            if it.vis >= 80.0 {
                c.n_ge80 += 1;
                c.correct_ge80 += ok as usize;
            }
        }
    }
    Ok((e, brand_top))
}

fn cosines(a: &Embeddings, b: &Embeddings) -> Result<Vec<f64>> {
    let (va, vb) = (a.to_vec()?, b.to_vec()?);
    let d = a.dim();
    Ok(va.chunks_exact(d).zip(vb.chunks_exact(d)).map(|(x, y)| x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum()).collect())
}

/// Runs both input paths over the fixture at every level of `levels` (name, config).
/// `synth_dir` holds the test clips (`<clip>/frames/NNNNNN.png`).
pub fn evaluate(gpu: &BurnGpu, cls: &Classifier, fx: &ParityFixture, synth_dir: &Path, levels: &[(String, LevelConfig)], mut progress: impl FnMut(usize, usize)) -> Result<ParityReport> {
    let ops = GpuFrameOps::new(gpu.ctx.clone());
    let side = cls.input_side();
    ensure!(side == 48, "the fixture holds 48 px inputs; the model takes {side} px");
    let labels = &cls.head.labels;
    let heads: Vec<(String, LevelHead)> = levels.iter().map(|(name, cfg)| Ok((name.clone(), cls.head.level(Grouping::for_level(cfg.level, labels, &cfg.brands_csv, &cfg.groups_file)?)))).collect::<Result<_>>()?;
    let variants: Vec<usize> = fx.items.iter().map(|it| labels.variants.iter().position(|v| *v == it.variant).with_context(|| format!("unknown variant {}", it.variant))).collect::<Result<_>>()?;
    let mut counts = BTreeMap::new();
    let (mut cos_sum, mut cos_min, mut same, mut done) = (0.0, f64::INFINITY, 0usize, 0usize);
    // Items grouped by frame (they are stored in shard order, so frames are contiguous).
    let mut start = 0;
    while start < fx.items.len() {
        let key = (&fx.items[start].clip, fx.items[start].frame);
        let end = (start..fx.items.len()).find(|&i| (&fx.items[i].clip, fx.items[i].frame) != key).unwrap_or(fx.items.len());
        let items: Vec<&ParityItem> = fx.items[start..end].iter().collect();
        let per = 3 * 48 * 48;
        let py = CropBatch::from_host(gpu, fx.x48[start * per..end * per].to_vec(), 48)?;
        let vs = &variants[start..end];
        let (e_py, top_py) = score_batch(cls, &heads, &items, vs, &py, "python-48px", &mut counts)?;
        let frame_path: PathBuf = synth_dir.join(key.0).join("frames").join(format!("{:06}.png", key.1));
        let img = image::open(&frame_path).with_context(|| format!("reading {}", frame_path.display()))?.to_rgb8();
        let frame = ops.upload_rgb(&img);
        let boxes: Vec<BBox> = items.iter().map(|it| BBox { x0: it.bbox[0], y0: it.bbox[1], x1: it.bbox[2], y1: it.bbox[3] }).collect();
        let crops = cls.crops(&frame, &boxes)?;
        let (e_gpu, top_gpu) = score_batch(cls, &heads, &items, vs, &crops, "gpu-crops", &mut counts)?;
        for c in cosines(&e_py, &e_gpu)? {
            cos_sum += c;
            cos_min = cos_min.min(c);
        }
        same += top_py.iter().zip(&top_gpu).filter(|(a, b)| a == b).count();
        done += items.len();
        progress(done, fx.items.len());
        start = end;
    }
    Ok(ParityReport { counts, cos_mean: cos_sum / done.max(1) as f64, cos_min, same_brand: same as f64 / done.max(1) as f64 })
}
