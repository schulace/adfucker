//! Prototype head on the GPU: scaled cosine logits against the learned prototypes
//! (`head.safetensors`, 765 variants + 4 unknown-branding + 8 not-branding), softmax over
//! all prototypes, then per-level probabilities as sums over each label's prototypes. This
//! equals the export's definition (group logit = logsumexp of member logits, softmax over
//! groups + the two reject classes).
//!
//! All three steps are one kernel (`kernel::head_scores`, one cube per crop): with Burn they
//! were two matmuls and a softmax, and without autotune (the browser) Burn's matmul took
//! ~15 ms for 4 crops on an Apple M2 under WebGPU; the kernel takes well under 1 ms.

use std::fs;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use burn::tensor::Tensor;
use cubecl::prelude::*;
use cubecl::server::Handle;
use serde::Deserialize;

use crate::burn_gpu::{to_vec, to_vec_async, BurnGpu};
use crate::levels::{Grouping, Labels, Level};
use crate::model::Embeddings;
use crate::weights::SafetensorsFile;

#[derive(Deserialize)]
struct HeadFile {
    scale: f64,
    n_variants: usize,
    n_unknown: usize,
    n_not_branding: usize,
    variants: Vec<String>,
    designs: Vec<String>,
    brands: Vec<String>,
    reject_threshold: f64,
    /// Branding-mass masking threshold (see [`Head::branding_mass`]); absent in older exports.
    #[serde(default)]
    branding_mass: Option<f64>,
    /// Not-branding logit bias (see [`Head::not_branding_bias`]); absent in older exports.
    #[serde(default)]
    not_branding_bias: Option<f64>,
}

pub struct Head {
    pub labels: Labels,
    pub scale: f32,
    pub n_unknown: usize,
    pub n_not_branding: usize,
    /// Minimum probability of a brand (or coarser group) to accept it (keeps 97% of true
    /// brand crops on the test set at brand level).
    pub reject_threshold: f32,
    /// A crop whose decision is not an accepted group counts as unknown branding when its
    /// branding mass 1 - P(not branding) is at least this (None: off). Fitted with
    /// ml/eval_branding_mass.py on stage-1 segment crops.
    pub branding_mass: Option<f32>,
    /// The operating point of the closed-loop evaluation (ml/train_joint.py evaluate, --nb-bias):
    /// when set, the brand-level decision is the argmax of the brand logits with this subtracted
    /// from the not-branding logit (> 0: mask more readily), and a brand winning it is accepted;
    /// `reject_threshold` and `branding_mass` are then not used. None (older exports): the
    /// reject threshold rule.
    pub not_branding_bias: Option<f32>,
    gpu: BurnGpu,
    /// scale * prototypes^T, [dim, n_protos].
    protos_t: Tensor<2>,
    /// The same prototypes for the head kernel: row-major [n_protos, dim], times `scale`.
    protos: Handle,
}

/// The most probable label at a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    /// Index into the level's [`Grouping::names`].
    Group(usize),
    UnknownBranding,
    NotBranding,
}

/// One crop's classification at one level.
#[derive(Clone, Debug)]
pub struct Decision {
    /// The level the decision was made at.
    pub level: Level,
    pub label: Label,
    /// Group name, "unknown branding" or "not branding".
    pub name: String,
    /// Probability of `label`.
    pub prob: f32,
    /// `label` is a group and passed the reject threshold: branding of that group. The
    /// threshold applies to the label's probability at brand level or coarser (company,
    /// custom), and to the probability of the label's brand at variant / design level.
    pub accepted: bool,
    /// The brand, when the level determines it (variant, design, brand, or a group with a
    /// single member brand).
    pub brand: Option<String>,
    /// The variant (the part after '/'), at variant level.
    pub variant: Option<String>,
    /// Most probable brand-level label and its probability (for logs; reject classes
    /// included).
    pub top_brand: String,
    pub top_brand_prob: f32,
    /// Probability of the not-branding column at brand level.
    pub p_not_branding: f32,
}

impl Decision {
    /// Group or company names the decision was made at (empty at brand level and finer, and
    /// for rejected crops): what policy rules match besides the brand.
    pub fn groups(&self) -> Vec<&str> {
        match (self.level, self.label) {
            (Level::Company | Level::Custom, Label::Group(_)) => vec![self.name.as_str()],
            _ => Vec::new(),
        }
    }
}

/// A level ready to score on the GPU.
pub struct LevelHead {
    pub grouping: Grouping,
    /// The column of each prototype (u32, [sections, n_protos]): its brand-level column
    /// (brands, unknown, not branding), then, unless the level is brand, its column among the
    /// level's (groups, unknown, not branding), offset by `brand_cols`.
    cols: Handle,
    sections: usize,
    brand_cols: usize,
    level_cols: usize,
}

/// Per-crop probabilities read back from the GPU.
pub struct Scores {
    pub n: usize,
    /// [n, brands + 2]: brand probabilities, then unknown branding, not branding.
    pub brand: Vec<f32>,
    /// [n, groups + 2] at the level (the same as `brand` at brand level).
    pub level: Vec<f32>,
}

impl Scores {
    pub fn brand_row(&self, i: usize) -> &[f32] {
        let c = self.brand.len() / self.n.max(1);
        &self.brand[i * c..(i + 1) * c]
    }

    pub fn level_row(&self, i: usize) -> &[f32] {
        let c = self.level.len() / self.n.max(1);
        &self.level[i * c..(i + 1) * c]
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |best, (i, &x)| if x > v[best] { i } else { best })
}

/// Argmax of the brand-level probabilities `brow` ([brands, unknown branding, not branding])
/// after subtracting `bias` from the not-branding logit. The brand-level probabilities are a
/// softmax of the brand logits, so this is the argmax of the logits with the bias applied
/// (log p = logit - log Z, Z common to all columns): P(not branding) is scaled by exp(-bias).
pub fn biased_brand_argmax(brow: &[f32], n_brands: usize, bias: f32) -> usize {
    let mut v = brow.to_vec();
    v[n_brands + 1] *= (-bias).exp();
    argmax(&v)
}

impl Head {
    /// Loads `head.json` + `head.safetensors` from `dir`.
    pub fn load(gpu: &BurnGpu, dir: &Path) -> Result<Head> {
        let json_path = dir.join("head.json");
        let text = fs::read_to_string(&json_path).with_context(|| format!("reading {}", json_path.display()))?;
        let st = SafetensorsFile::open(&dir.join("head.safetensors"))?;
        Head::from_parts(gpu, &text, st).with_context(|| format!("loading the head from {}", dir.display()))
    }

    /// The head from the text of `head.json` and its `head.safetensors` (models loaded from
    /// memory, e.g. in the browser).
    pub fn from_parts(gpu: &BurnGpu, head_json: &str, st: SafetensorsFile) -> Result<Head> {
        let h: HeadFile = serde_json::from_str(head_json).context("parsing head.json")?;
        let protos = st.f32("prototypes")?;
        let n_protos = h.n_variants + h.n_unknown + h.n_not_branding;
        ensure!(protos.shape.len() == 2 && protos.shape[0] == n_protos, "prototypes {:?}, expected [{n_protos}, dim]", protos.shape);
        let dim = protos.shape[1];
        let to_idx = |name: &str, n: usize| -> Result<Vec<usize>> {
            let t = st.i32(name)?;
            ensure!(t.data.len() == h.n_variants && t.data.iter().all(|&i| i >= 0 && (i as usize) < n), "{name}: bad table");
            Ok(t.data.iter().map(|&i| i as usize).collect())
        };
        ensure!(h.variants.len() == h.n_variants, "head.json: {} variant names for {} variants", h.variants.len(), h.n_variants);
        let labels = Labels {
            variant_design: to_idx("variant_design", h.designs.len())?,
            variant_brand: to_idx("variant_brand", h.brands.len())?,
            variants: h.variants,
            designs: h.designs,
            brands: h.brands,
        };
        let scale = h.scale as f32;
        ensure!(n_protos <= kernel::MAX_PROTOS, "{n_protos} prototypes: the head kernel takes at most {}", kernel::MAX_PROTOS);
        let protos_rows: Vec<f32> = protos.data.iter().map(|&v| scale * v).collect();
        let protos_t: Vec<f32> = (0..dim).flat_map(|d| (0..n_protos).map(move |p| (d, p))).map(|(d, p)| scale * protos.data[p * dim + d]).collect();
        Ok(Head { labels, scale, n_unknown: h.n_unknown, n_not_branding: h.n_not_branding, reject_threshold: h.reject_threshold as f32, branding_mass: h.branding_mass.map(|m| m as f32), not_branding_bias: h.not_branding_bias.map(|b| b as f32), gpu: gpu.clone(), protos_t: gpu.tensor(protos_t, [dim, n_protos]), protos: gpu.ctx.upload(&protos_rows) })
    }

    pub fn n_variants(&self) -> usize {
        self.labels.variants.len()
    }

    pub fn n_protos(&self) -> usize {
        self.n_variants() + self.n_unknown + self.n_not_branding
    }

    pub fn dim(&self) -> usize {
        self.protos_t.dims()[0]
    }

    /// scale * cosine to every prototype, [n, n_protos], on the GPU.
    pub fn proto_logits(&self, e: &Embeddings) -> Tensor<2> {
        e.t.clone().matmul(self.protos_t.clone())
    }

    /// Host copy of [`Head::proto_logits`] (tests, debugging).
    pub fn proto_logits_host(&self, e: &Embeddings) -> Result<Vec<f32>> {
        to_vec(self.proto_logits(e))
    }

    /// The column of each prototype in `g` (its group, unknown, not branding), plus `first`.
    fn columns(&self, g: &Grouping, first: usize) -> Vec<u32> {
        let nv = self.n_variants();
        let mut c = Vec::with_capacity(self.n_protos());
        c.extend(g.variant_group.iter().map(|&grp| (first + grp) as u32));
        debug_assert_eq!(c.len(), nv);
        c.extend((0..self.n_unknown).map(|_| (first + g.len()) as u32));
        c.extend((0..self.n_not_branding).map(|_| (first + g.len() + 1) as u32));
        c
    }

    /// Prepares `grouping` for scoring (uploads its prototype columns).
    pub fn level(&self, grouping: Grouping) -> LevelHead {
        let brands = Grouping::brands(&self.labels);
        let brand_cols = brands.len() + 2;
        let level_cols = if grouping.level == Level::Brand { 0 } else { grouping.len() + 2 };
        let mut cols = self.columns(&brands, 0);
        if level_cols > 0 {
            cols.extend(self.columns(&grouping, brand_cols));
        }
        LevelHead { grouping, cols: self.gpu.ctx.upload(&cols), sections: if level_cols > 0 { 2 } else { 1 }, brand_cols, level_cols }
    }

    /// Brand- and level-probabilities of each embedding (GPU; one readback).
    pub fn scores(&self, lh: &LevelHead, e: &Embeddings) -> Result<Scores> {
        let all = to_vec(self.scores_tensor(lh, e)?)?;
        Ok(Self::split_scores(lh, e.len(), all))
    }

    /// [`Head::scores`] without blocking the thread.
    pub async fn scores_async(&self, lh: &LevelHead, e: &Embeddings) -> Result<Scores> {
        let all = to_vec_async(self.scores_tensor(lh, e)?).await?;
        Ok(Self::split_scores(lh, e.len(), all))
    }

    /// The probabilities of [`Head::scores`] on the GPU, [n, brand + level columns].
    fn scores_tensor(&self, lh: &LevelHead, e: &Embeddings) -> Result<Tensor<2>> {
        let (n, dim, np) = (e.len(), self.dim(), self.n_protos());
        let width = lh.brand_cols + lh.level_cols;
        let out = self.gpu.empty([n, width]);
        let (emb, emb_len) = self.gpu.buffer(&e.t)?;
        let (dst, dst_len) = self.gpu.buffer(&out)?;
        let ctx = &self.gpu.ctx;
        kernel::head_scores::launch(
            &ctx.client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(kernel::UNITS),
            ctx.arg(&emb, emb_len),
            ctx.arg(&self.protos, np * dim),
            ctx.arg(&lh.cols, lh.sections * np),
            ctx.arg(&dst, dst_len),
            np as u32,
            dim as u32,
            width as u32,
            lh.brand_cols as u32,
        );
        Ok(out)
    }

    fn split_scores(lh: &LevelHead, n: usize, all: Vec<f32>) -> Scores {
        let width = lh.brand_cols + lh.level_cols;
        let mut brand = Vec::with_capacity(n * lh.brand_cols);
        let mut level = Vec::with_capacity(n * lh.level_cols);
        for row in all.chunks_exact(width) {
            brand.extend_from_slice(&row[..lh.brand_cols]);
            level.extend_from_slice(&row[lh.brand_cols..]);
        }
        if lh.level_cols == 0 {
            level = brand.clone();
        }
        Scores { n, brand, level }
    }

    /// Decision for crop `i` of `s`, using `threshold` (usually [`Head::reject_threshold`]).
    /// With [`Head::not_branding_bias`] set, `threshold` is not used: the biased brand-level
    /// argmax decides (see [`biased_brand_argmax`]).
    pub fn decide(&self, lh: &LevelHead, s: &Scores, i: usize, threshold: f32) -> Decision {
        let g = &lh.grouping;
        let (brow, lrow) = (s.brand_row(i), s.level_row(i));
        let nb = self.labels.brands.len();
        let reject_name = |k: usize| if k == 0 { "unknown branding" } else { "not branding" };
        let tb = argmax(brow);
        let p_not_branding = brow.get(nb + 1).copied().unwrap_or(0.0);
        let top_brand = if tb < nb { self.labels.brands[tb].clone() } else { reject_name(tb - nb).to_string() };
        let reject = |k: usize, prob: f32| {
            let label = if k == 0 { Label::UnknownBranding } else { Label::NotBranding };
            Decision { level: g.level, label, name: reject_name(k).to_string(), prob, accepted: false, brand: None, variant: None, top_brand: top_brand.clone(), top_brand_prob: brow[tb], p_not_branding }
        };
        let k = match self.not_branding_bias {
            Some(bias) => {
                // Brand level decides branding or not; a brand winner is labelled at the level.
                let kb = biased_brand_argmax(brow, nb, bias);
                if kb >= nb {
                    return reject(kb - nb, brow[kb]);
                }
                argmax(&lrow[..g.len()])
            }
            None => argmax(lrow),
        };
        let prob = lrow[k];
        if k >= g.len() {
            return reject(k - g.len(), prob);
        }
        let brand = (g.group_brands[k].len() == 1).then(|| g.group_brands[k][0]);
        // Fine levels split a brand's probability over its variants / designs: accept on the brand's.
        let p_accept = match (g.level, brand) {
            (Level::Variant | Level::Design, Some(b)) => brow[b],
            _ => prob,
        };
        let variant = (g.level == Level::Variant).then(|| g.names[k].split_once('/').map_or(g.names[k].as_str(), |(_, v)| v).to_string());
        Decision {
            level: g.level,
            label: Label::Group(k),
            name: g.names[k].clone(),
            prob,
            accepted: self.not_branding_bias.is_some() || p_accept >= threshold,
            brand: brand.map(|b| self.labels.brands[b].clone()),
            variant,
            top_brand,
            top_brand_prob: brow[tb],
            p_not_branding,
        }
    }
}

mod kernel {
    use cubecl::prelude::*;

    /// Units per cube of [`head_scores`] (one cube per crop).
    pub const UNITS: u32 = 256;
    /// Largest prototype count (shared memory holds one probability per prototype).
    pub const MAX_PROTOS: usize = 2048;

    /// Head probabilities of crop `k` = CUBE_POS_X: logits[p] = emb[k] . protos[p] (the
    /// prototypes carry the scale), softmax over all prototypes (exp(l - max) / sum, as Burn's
    /// softmax), then out[k, c] = sum of the probabilities of the prototypes in column c, where
    /// a prototype's column is `cols[p]` for c < `brand_cols` and `cols[np + p]` above (the
    /// level's section, absent at brand level).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn head_scores(emb: &[f32], protos: &[f32], cols: &[u32], out: &mut [f32], np: u32, dim: u32, width: u32, brand_cols: u32) {
        let li = UNIT_POS;
        let k = CUBE_POS_X;
        let mut prob = Shared::<[f32]>::new_slice(MAX_PROTOS);
        let mut red = Shared::<[f32]>::new_slice(UNITS as usize);
        let e0 = k * dim;
        let mut mx = 0.0f32;
        mx -= 1e30f32;
        let mut p = li;
        while p < np {
            let p0 = p * dim;
            let mut acc = 0.0f32;
            let mut d = 0u32;
            while d < dim {
                acc += emb[(e0 + d) as usize] * protos[(p0 + d) as usize];
                d += 1;
            }
            prob[p as usize] = acc;
            mx = f32::max(mx, acc);
            p += UNITS;
        }
        red[li as usize] = mx;
        sync_cube();
        let mut h = 128u32;
        while h > 0 {
            if li < h {
                red[li as usize] = f32::max(red[li as usize], red[(li + h) as usize]);
            }
            sync_cube();
            h >>= 1;
        }
        let m = red[0];
        sync_cube();
        let mut sum = 0.0f32;
        let mut p = li;
        while p < np {
            let v = f32::exp(prob[p as usize] - m);
            prob[p as usize] = v;
            sum += v;
            p += UNITS;
        }
        red[li as usize] = sum;
        sync_cube();
        let mut h = 128u32;
        while h > 0 {
            if li < h {
                red[li as usize] += red[(li + h) as usize];
            }
            sync_cube();
            h >>= 1;
        }
        let inv = 1.0f32 / red[0];
        let mut c = li;
        while c < width {
            let mut base = 0u32;
            if c >= brand_cols {
                base = np;
            }
            let mut acc = 0.0f32;
            let mut q = 0u32;
            while q < np {
                if cols[(base + q) as usize] == c {
                    acc += prob[q as usize];
                }
                q += 1;
            }
            out[(k * width + c) as usize] = acc * inv;
            c += UNITS;
        }
    }
}
