//! Source layout: `data/brands/<brand>/<variant>/{ref.svg|ref.png, mask.png?, meta.toml}`.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;

/// Raster reference formats accepted next to (or instead of) `ref.svg`.
pub const RASTER_EXTS: [&str; 5] = ["png", "jpg", "jpeg", "gif", "webp"];

#[derive(Clone, Debug)]
pub struct SourceVariant {
    pub brand: String,
    pub variant: String,
    pub dir: PathBuf,
}

impl SourceVariant {
    pub fn ref_svg(&self) -> PathBuf {
        self.dir.join("ref.svg")
    }
    /// Raster reference (`ref.png|jpg|jpeg|gif|webp`), when there is no SVG.
    pub fn ref_raster(&self) -> Option<PathBuf> {
        RASTER_EXTS.iter().map(|e| self.dir.join(format!("ref.{e}"))).find(|p| p.exists())
    }
    pub fn mask_png(&self) -> PathBuf {
        self.dir.join("mask.png")
    }
    pub fn meta_toml(&self) -> PathBuf {
        self.dir.join("meta.toml")
    }
    pub fn has_reference(&self) -> bool {
        self.ref_svg().exists() || self.ref_raster().is_some()
    }
}

fn subdirs(p: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(p)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
    v.sort();
    Ok(v)
}

fn name_of(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// All `<brand>/<variant>` dirs that contain a reference image. Dirs starting with '_' or '.'
/// are ignored.
pub fn scan_sources(root: &Path) -> Result<Vec<SourceVariant>> {
    let mut out = Vec::new();
    if !root.exists() {
        return Ok(out);
    }
    for b in subdirs(root)? {
        let brand = name_of(&b);
        if brand.starts_with('_') || brand.starts_with('.') {
            continue;
        }
        for v in subdirs(&b)? {
            let variant = name_of(&v);
            if variant.starts_with('_') || variant.starts_with('.') {
                continue;
            }
            let sv = SourceVariant { brand: brand.clone(), variant, dir: v };
            if sv.has_reference() {
                out.push(sv);
            }
        }
    }
    Ok(out)
}

/// Output dir for a built variant.
pub fn built_dir(out_root: &Path, brand: &str, variant: &str) -> PathBuf {
    out_root.join(brand).join(variant)
}
