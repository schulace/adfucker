//! `meta.toml` next to each reference logo.
//!
//! ```toml
//! brand = "acme"                 # defaults to the directory names
//! variant = "primary"
//! kind = "primary"               # primary | icon | wordmark | other
//! display_name = "ACME Corp"
//! source_url = "https://commons.wikimedia.org/wiki/File:Acme.svg"
//! licence = "PD-textlogo"
//! retrieved = "2026-11-16"
//! # Optional hull grouping override (PLAN.md Step 3.1):
//! [hull]
//! mode = "single"                # or: mode="gap_factor", factor=1.0
//!                                # or: mode="rects", rects=[[0,0,120,100],[150,0,600,100]]
//! ```

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use brandmask_core::ids::VariantKind;
use brandmask_core::template::HullOverride;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VariantMeta {
    #[serde(default)]
    pub brand: String,
    #[serde(default)]
    pub variant: String,
    #[serde(default)]
    pub kind: VariantKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub licence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retrieved: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hull: Option<HullOverride>,
    /// Set on generated variants: the source variant name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_from: Option<String>,
    /// Skip variant generation (e.g. when the brand ships official mono art).
    #[serde(default)]
    pub no_generated_variants: bool,
    /// Use the hand-edited `mask.png` in the source dir instead of deriving it from alpha.
    /// It must match the normalised template size (see the built `rgba.png`).
    #[serde(default)]
    pub manual_mask: bool,
}

impl VariantMeta {
    pub fn load_or_default(path: &Path, brand: &str, variant: &str) -> Result<VariantMeta> {
        let mut m: VariantMeta = if path.exists() {
            let t = fs::read_to_string(path)?;
            toml::from_str(&t).with_context(|| format!("parsing {}", path.display()))?
        } else {
            VariantMeta::default()
        };
        if m.brand.is_empty() {
            m.brand = brand.to_string();
        }
        if m.variant.is_empty() {
            m.variant = variant.to_string();
        }
        Ok(m)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hull_override() {
        let m: VariantMeta = toml::from_str(
            r#"
            kind = "wordmark"
            licence = "PD"
            [hull]
            mode = "rects"
            rects = [[0.0, 0.0, 10.0, 10.0]]
        "#,
        )
        .unwrap();
        assert_eq!(m.kind, VariantKind::Wordmark);
        assert_eq!(m.hull, Some(HullOverride::Rects { rects: vec![[0.0, 0.0, 10.0, 10.0]] }));
        let back: VariantMeta = toml::from_str(&toml::to_string_pretty(&m).unwrap()).unwrap();
        assert_eq!(back, m);
    }
}
