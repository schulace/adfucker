use std::fmt;

use serde::{Deserialize, Serialize};

/// Stable slug for a brand, e.g. `coca-cola`. Matches the directory name in `data/brands/`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BrandId(pub String);

impl BrandId {
    pub fn new(s: impl Into<String>) -> Self {
        BrandId(s.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BrandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// One logo artwork of a brand: `coca-cola/wordmark`, `coca-cola/wordmark-mono`, ...
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VariantId {
    pub brand: BrandId,
    pub variant: String,
}

impl VariantId {
    pub fn new(brand: impl Into<String>, variant: impl Into<String>) -> Self {
        VariantId { brand: BrandId(brand.into()), variant: variant.into() }
    }
}

impl fmt::Display for VariantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.brand, self.variant)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VariantKind {
    #[default]
    Primary,
    Icon,
    Wordmark,
    /// Generated: luminance only.
    Mono,
    /// Generated: RGB inverted, alpha kept.
    Inverted,
    /// Generated: every opaque pixel set to one colour (e.g. white-on-dark signage).
    SingleColour,
    Other,
}

impl VariantKind {
    pub fn is_generated(self) -> bool {
        matches!(self, VariantKind::Mono | VariantKind::Inverted | VariantKind::SingleColour)
    }
}
