//! Brand logo library (PLAN.md Step 1b/1c).
//!
//! Source:  `data/brands/<brand>/<variant>/{ref.svg|ref.png, mask.png, meta.toml}`
//! Built:   `<out>/<brand>/<variant>/{rgba.png, mask.png, meta.toml, info.json,
//!           features.bin?, edges.json?, .done}`, `<out>/library.json`,
//!          `<out>/contact_sheet.html`.

pub mod meta;
pub mod layout;
pub mod raster_ref;
pub mod variants;
pub mod asift;
pub mod texture;
pub mod edges;
pub mod featstore;
pub mod build;
pub mod contact_sheet;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use brandmask_core::ids::VariantId;
use brandmask_core::template::LogoTemplate;

pub use build::{build_library, BuildOptions, BuildSummary, Manifest, VariantInfo};
pub use edges::EdgeTemplate;
pub use featstore::CanonicalFeatures;
pub use meta::VariantMeta;
pub use texture::Route;

pub struct LibraryEntry {
    pub template: LogoTemplate,
    pub meta: VariantMeta,
    pub info: VariantInfo,
    pub features: Option<CanonicalFeatures>,
    pub edges: Vec<EdgeTemplate>,
}

pub struct Library {
    pub root: PathBuf,
    pub entries: Vec<LibraryEntry>,
}

fn load_entry(dir: &Path) -> Result<LibraryEntry> {
    let info: VariantInfo = serde_json::from_slice(&fs::read(dir.join("info.json"))?)?;
    let meta = VariantMeta::load_or_default(&dir.join("meta.toml"), &info.brand, &info.variant)?;
    let rgba = image::open(dir.join("rgba.png"))?.to_rgba8();
    let silhouette = image::open(dir.join("mask.png"))?.to_luma8();
    let features = if dir.join("features.bin").exists() { Some(CanonicalFeatures::load(&dir.join("features.bin"))?) } else { None };
    let edges = if dir.join("edges.json").exists() { serde_json::from_slice(&fs::read(dir.join("edges.json"))?)? } else { Vec::new() };
    let template = LogoTemplate { id: VariantId::new(info.brand.clone(), info.variant.clone()), rgba, silhouette, hull_override: meta.hull.clone() };
    Ok(LibraryEntry { template, meta, info, features, edges })
}

impl Library {
    pub fn load(root: &Path) -> Result<Library> {
        let manifest: Manifest = serde_json::from_slice(&fs::read(root.join("library.json")).with_context(|| format!("no library.json in {} (run build-library first)", root.display()))?)?;
        let mut entries = Vec::with_capacity(manifest.variants.len());
        for v in &manifest.variants {
            entries.push(load_entry(&root.join(v)).with_context(|| format!("loading {v}"))?);
        }
        Ok(Library { root: root.to_path_buf(), entries })
    }

    pub fn find(&self, id: &VariantId) -> Option<usize> {
        self.entries.iter().position(|e| &e.template.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::process;

    use crate::raster_ref::TEST_SVG;

    #[test]
    fn build_load_and_contact_sheet_without_extractor() {
        let base = env::temp_dir().join(format!("bm-lib-{}", process::id()));
        let src = base.join("brands/testco/primary");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("ref.svg"), TEST_SVG).unwrap();
        fs::write(src.join("meta.toml"), "licence = \"test fixture\"\n[hull]\nmode = \"single\"\n").unwrap();
        let out = base.join("library");
        let opts = BuildOptions { raster: raster_ref::RasterOptions { max_side: 200, ..Default::default() }, ..Default::default() };
        let s = build_library(&base.join("brands"), &out, &opts, None).unwrap();
        assert!(s.failed.is_empty(), "{:?}", s.failed);
        assert_eq!(s.built.len(), 5); // primary + mono, inverted, white, black
        assert!(src.join("mask.png").exists());
        let again = build_library(&base.join("brands"), &out, &opts, None).unwrap();
        assert_eq!(again.built.len(), 0);
        let lib = Library::load(&out).unwrap();
        assert_eq!(lib.entries.len(), 5);
        assert!(lib.entries.iter().all(|e| e.template.hull_override.is_some()));
        contact_sheet::write_contact_sheet(&lib, &out).unwrap();
        assert!(out.join("contact_sheet.html").exists());
        let _ = fs::remove_dir_all(base);
    }
}
