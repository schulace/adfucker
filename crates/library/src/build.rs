//! `brandmask build-library`: source logos -> normalised templates, generated variants,
//! texture routing, ASIFT feature index (when an extractor is supplied), edge templates,
//! manifest and contact sheet. Resumable: each built variant gets a `.done` marker.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use image::{GrayImage, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use brandmask_core::features::{BinaryDescriptors, FeatureExtractor};
use brandmask_core::geom::pt;
use brandmask_core::ids::VariantKind;
use brandmask_core::raster::{dilate, rgba_over, to_gray};

use crate::asift::{simulate_views, AsiftParams};
use crate::edges::{build_edge_templates, EdgeConfig};
use crate::featstore::CanonicalFeatures;
use crate::layout::{built_dir, scan_sources, SourceVariant};
use crate::meta::VariantMeta;
use crate::raster_ref::{load_reference, silhouette_from_alpha, RasterOptions};
use crate::texture::{texture_stats, Route, TextureConfig, TextureStats};
use crate::variants::generate_all;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VariantInfo {
    pub brand: String,
    pub variant: String,
    pub kind: VariantKind,
    pub width: u32,
    pub height: u32,
    pub texture: TextureStats,
    pub views: usize,
    pub keypoints: usize,
    pub edge_templates: usize,
    pub extractor: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub variants: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct BuildOptions {
    pub raster: RasterOptions,
    pub asift: AsiftParams,
    pub texture: TextureConfig,
    pub edges: EdgeConfig,
    pub force: bool,
    pub generate_variants: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            raster: RasterOptions::default(),
            asift: AsiftParams::default(),
            texture: TextureConfig::default(),
            edges: EdgeConfig::default(),
            force: false,
            generate_variants: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BuildSummary {
    pub built: Vec<String>,
    pub skipped: Vec<String>,
    pub failed: Vec<(String, String)>,
}

/// Composite over mid-grey and convert to luma: the image features are extracted from.
pub fn feature_gray(rgba: &RgbaImage) -> GrayImage {
    to_gray(&rgba_over(rgba, [128, 128, 128]))
}

pub fn extract_canonical(gray: &GrayImage, silhouette: &GrayImage, asift: &AsiftParams, ex: &dyn FeatureExtractor) -> Result<(CanonicalFeatures, usize)> {
    let support = dilate(silhouette, 6.0);
    let views = simulate_views(gray, &support, asift);
    let mut out = CanonicalFeatures { extractor: ex.name().to_string(), ..Default::default() };
    for (vi, v) in views.iter().enumerate() {
        let f = ex.extract(&v.image, Some(&v.mask))?;
        if out.descriptors.bytes_per == 0 {
            out.descriptors = BinaryDescriptors::new(f.descriptors.bytes_per);
        }
        for (k, kp) in f.keypoints.iter().enumerate() {
            let p = v.view_to_canonical(&pt(kp.x as f64, kp.y as f64));
            let (s, c) = (kp.angle as f64).sin_cos();
            let d = v.to_canonical.map_vec(&pt(c * kp.size as f64 * 0.5, s * kp.size as f64 * 0.5));
            let mut ckp = *kp;
            ckp.x = p.x as f32;
            ckp.y = p.y as f32;
            ckp.angle = d.y.atan2(d.x) as f32;
            ckp.size = (2.0 * d.coords.norm()) as f32;
            out.keypoints.push(ckp);
            out.view.push(vi as u16);
            out.descriptors.push(f.descriptors.get(k));
        }
    }
    Ok((out, views.len()))
}

fn build_variant(out_root: &Path, meta: &VariantMeta, rgba: &RgbaImage, silhouette: &GrayImage, opts: &BuildOptions, ex: Option<&dyn FeatureExtractor>) -> Result<VariantInfo> {
    let dir = built_dir(out_root, &meta.brand, &meta.variant);
    fs::create_dir_all(&dir)?;
    rgba.save(dir.join("rgba.png"))?;
    silhouette.save(dir.join("mask.png"))?;
    meta.save(&dir.join("meta.toml"))?;
    let gray = feature_gray(rgba);
    let texture = texture_stats(&gray, silhouette, &opts.texture);
    let mut info = VariantInfo {
        brand: meta.brand.clone(),
        variant: meta.variant.clone(),
        kind: meta.kind,
        width: rgba.width(),
        height: rgba.height(),
        texture,
        views: 0,
        keypoints: 0,
        edge_templates: 0,
        extractor: None,
    };
    // Keypoint features are built for every variant when an extractor is available (cheap
    // insurance); edge templates only for low-texture ones, as PLAN.md Step 1c says.
    if let Some(ex) = ex {
        let (feats, views) = extract_canonical(&gray, silhouette, &opts.asift, ex)?;
        info.views = views;
        info.keypoints = feats.len();
        info.extractor = Some(ex.name().to_string());
        feats.save(&dir.join("features.bin"))?;
    }
    if texture.route == Route::Shape {
        let edges = build_edge_templates(&gray, &opts.edges);
        info.edge_templates = edges.len();
        fs::write(dir.join("edges.json"), serde_json::to_vec(&edges)?)?;
    }
    fs::write(dir.join("info.json"), serde_json::to_vec_pretty(&info)?)?;
    fs::write(dir.join(".done"), b"")?;
    Ok(info)
}

/// Templates (base + generated) produced from one source variant.
fn source_templates(sv: &SourceVariant, opts: &BuildOptions) -> Result<Vec<(VariantMeta, RgbaImage, GrayImage)>> {
    let meta = VariantMeta::load_or_default(&sv.meta_toml(), &sv.brand, &sv.variant)?;
    let rgba = load_reference(&sv.ref_svg(), sv.ref_raster().as_deref(), &opts.raster)?;
    let silhouette = if meta.manual_mask && sv.mask_png().exists() {
        let m = image::open(sv.mask_png())?.to_luma8();
        if m.dimensions() != rgba.dimensions() {
            bail!("manual mask.png is {:?}, normalised template is {:?}", m.dimensions(), rgba.dimensions());
        }
        m
    } else {
        let s = silhouette_from_alpha(&rgba, opts.raster.alpha_thresh);
        // PLAN.md layout keeps the (derived) mask next to the reference for review.
        s.save(sv.mask_png()).with_context(|| format!("writing {}", sv.mask_png().display()))?;
        s
    };
    let mut out = vec![(meta.clone(), rgba.clone(), silhouette.clone())];
    if opts.generate_variants && !meta.no_generated_variants && !meta.kind.is_generated() {
        for (suffix, kind, img) in generate_all(&rgba) {
            let mut m = meta.clone();
            m.variant = format!("{}-{}", meta.variant, suffix);
            m.kind = kind;
            m.generated_from = Some(meta.variant.clone());
            out.push((m, img, silhouette.clone()));
        }
    }
    Ok(out)
}

pub fn write_manifest(out_root: &Path) -> Result<Manifest> {
    let mut variants = Vec::new();
    if out_root.exists() {
        for b in fs::read_dir(out_root)? {
            let b = b?.path();
            if !b.is_dir() || b.file_name().map(|n| n == "thumbs").unwrap_or(false) {
                continue;
            }
            for v in fs::read_dir(&b)? {
                let v = v?.path();
                if v.join(".done").exists() {
                    let rel: PathBuf = v.strip_prefix(out_root)?.to_path_buf();
                    variants.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    variants.sort();
    let m = Manifest { variants };
    fs::write(out_root.join("library.json"), serde_json::to_vec_pretty(&m)?)?;
    Ok(m)
}

pub fn build_library(src_root: &Path, out_root: &Path, opts: &BuildOptions, ex: Option<&dyn FeatureExtractor>) -> Result<BuildSummary> {
    let sources = scan_sources(src_root)?;
    fs::create_dir_all(out_root)?;
    let results: Vec<(String, Result<Vec<(String, bool)>>)> = sources
        .par_iter()
        .map(|sv| {
            let name = format!("{}/{}", sv.brand, sv.variant);
            let done = built_dir(out_root, &sv.brand, &sv.variant).join(".done").exists();
            if done && !opts.force {
                return (name.clone(), Ok(vec![(name, false)]));
            }
            let r = source_templates(sv, opts).and_then(|ts| {
                let mut built = Vec::new();
                for (meta, rgba, sil) in ts {
                    build_variant(out_root, &meta, &rgba, &sil, opts, ex)?;
                    built.push((format!("{}/{}", meta.brand, meta.variant), true));
                }
                Ok(built)
            });
            (name, r)
        })
        .collect();
    let mut summary = BuildSummary::default();
    for (name, r) in results {
        match r {
            Ok(v) => {
                for (n, built) in v {
                    if built {
                        summary.built.push(n);
                    } else {
                        summary.skipped.push(n);
                    }
                }
            }
            Err(e) => summary.failed.push((name, format!("{e:#}"))),
        }
    }
    write_manifest(out_root)?;
    Ok(summary)
}
