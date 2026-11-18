//! Classification levels, chosen at run time: the head's own label levels (variant, design,
//! brand) and brand groupings (company from data/brands.csv, custom groups from a TOML
//! file). Every level is a partition of the variants; a group's probability is the sum of
//! its members' probabilities (for brand groups: of its member brands' probabilities).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// Default custom grouping (sibling brands the classifier confuses).
pub const DEFAULT_GROUPS_FILE: &str = "data/brand_groups.toml";
/// Advertiser table (company -> brands) for the company level.
pub const DEFAULT_BRANDS_CSV: &str = "data/brands.csv";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Variant,
    Design,
    Brand,
    Company,
    Custom,
}

impl Level {
    pub const ALL: [Level; 5] = [Level::Variant, Level::Design, Level::Brand, Level::Company, Level::Custom];

    pub fn name(self) -> &'static str {
        match self {
            Level::Variant => "variant",
            Level::Design => "design",
            Level::Brand => "brand",
            Level::Company => "company",
            Level::Custom => "custom",
        }
    }

    /// Levels at or below brand determine the brand.
    pub fn determines_brand(self) -> bool {
        matches!(self, Level::Variant | Level::Design | Level::Brand)
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Level {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Level> {
        Level::ALL.into_iter().find(|l| l.name() == s.to_lowercase()).with_context(|| format!("unknown classification level {s:?} (variant, design, brand, company or custom)"))
    }
}

/// The head's label tables: variant names (`brand/variant`), design and brand names, and
/// each variant's design and brand.
#[derive(Clone, Debug)]
pub struct Labels {
    pub variants: Vec<String>,
    pub designs: Vec<String>,
    pub brands: Vec<String>,
    pub variant_design: Vec<usize>,
    pub variant_brand: Vec<usize>,
}

impl Labels {
    pub fn brand_index(&self, slug: &str) -> Option<usize> {
        self.brands.iter().position(|b| b == slug)
    }
}

/// A partition of the variants into named groups: one classification level.
#[derive(Clone, Debug)]
pub struct Grouping {
    pub level: Level,
    pub names: Vec<String>,
    /// Group of each variant.
    pub variant_group: Vec<usize>,
    /// Member brands of each group (for variant / design groups: the one brand they belong to).
    pub group_brands: Vec<Vec<usize>>,
}

impl Grouping {
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    fn from_variant_map(level: Level, labels: &Labels, names: Vec<String>, variant_group: Vec<usize>) -> Grouping {
        let mut group_brands: Vec<Vec<usize>> = vec![Vec::new(); names.len()];
        for (v, &g) in variant_group.iter().enumerate() {
            let b = labels.variant_brand[v];
            if !group_brands[g].contains(&b) {
                group_brands[g].push(b);
            }
        }
        for m in &mut group_brands {
            m.sort_unstable();
        }
        Grouping { level, names, variant_group, group_brands }
    }

    pub fn variants(labels: &Labels) -> Grouping {
        Grouping::from_variant_map(Level::Variant, labels, labels.variants.clone(), (0..labels.variants.len()).collect())
    }

    pub fn designs(labels: &Labels) -> Grouping {
        Grouping::from_variant_map(Level::Design, labels, labels.designs.clone(), labels.variant_design.clone())
    }

    pub fn brands(labels: &Labels) -> Grouping {
        Grouping::from_variant_map(Level::Brand, labels, labels.brands.clone(), labels.variant_brand.clone())
    }

    /// Brands grouped by `group_of(brand slug)` (group names in order of first appearance).
    pub fn of_brands(level: Level, labels: &Labels, group_of: impl Fn(&str) -> String) -> Grouping {
        let mut names: Vec<String> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let brand_group: Vec<usize> = labels
            .brands
            .iter()
            .map(|b| {
                let g = group_of(b);
                *index.entry(g.clone()).or_insert_with(|| {
                    names.push(g);
                    names.len() - 1
                })
            })
            .collect();
        let variant_group = labels.variant_brand.iter().map(|&b| brand_group[b]).collect();
        Grouping::from_variant_map(level, labels, names, variant_group)
    }

    /// Brands grouped by advertiser (company names from `brands_csv`).
    pub fn companies(labels: &Labels, brands_csv: &Path) -> Result<Grouping> {
        let company = company_of_brands(&labels.brands, brands_csv)?;
        Ok(Grouping::of_brands(Level::Company, labels, |b| company[b].clone()))
    }

    /// Custom brand groups; brands in no group stay groups of their own.
    pub fn custom(labels: &Labels, groups: &BrandGroups) -> Result<Grouping> {
        let mut group_of: HashMap<&str, &str> = HashMap::new();
        for (name, members) in &groups.groups {
            for m in members {
                ensure!(labels.brand_index(m).is_some(), "brand group {name:?}: unknown brand {m:?}");
                if let Some(other) = group_of.insert(m, name) {
                    bail!("brand {m:?} is in two groups ({other:?} and {name:?})");
                }
            }
        }
        for name in groups.groups.keys() {
            if labels.brand_index(name).is_some() && group_of.get(name.as_str()).copied() != Some(name.as_str()) {
                bail!("brand group {name:?} has the name of a brand that is not in it");
            }
        }
        Ok(Grouping::of_brands(Level::Custom, labels, |b| group_of.get(b).map_or(b, |g| *g).to_string()))
    }

    /// The grouping for `level`; `brands_csv` is read for the company level, `groups_file`
    /// for the custom level.
    pub fn for_level(level: Level, labels: &Labels, brands_csv: &Path, groups_file: &Path) -> Result<Grouping> {
        match level {
            Level::Variant => Ok(Grouping::variants(labels)),
            Level::Design => Ok(Grouping::designs(labels)),
            Level::Brand => Ok(Grouping::brands(labels)),
            Level::Company => Grouping::companies(labels, brands_csv),
            Level::Custom => Grouping::custom(labels, &BrandGroups::load(groups_file)?),
        }
    }
}

/// Custom groups file:
///
/// ```toml
/// [groups]
/// telekom = ["telekom", "deutsche-telekom", "t-mobile"]
/// ```
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct BrandGroups {
    #[serde(default)]
    pub groups: BTreeMap<String, Vec<String>>,
}

impl BrandGroups {
    pub fn load(path: &Path) -> Result<BrandGroups> {
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}

/// Brand-name slug as in ml/brand_spend.py: accents stripped (NFKD), '+' -> "plus",
/// '&' -> "and", lower case, runs of other characters -> '-'.
pub fn slug(name: &str) -> String {
    let ascii: String = name.nfkd().filter(char::is_ascii).collect();
    let s = ascii.replace('+', " plus").replace('&', " and ").to_lowercase();
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// The slugs a brands.csv brand name can match: the name, without '&' or apostrophes, and
/// each '/'-separated alias.
fn slug_variants(name: &str) -> Vec<String> {
    let mut out = vec![slug(name), slug(&name.replace('&', "")), slug(&name.replace('\'', ""))];
    out.extend(name.split('/').map(slug));
    out
}

/// Company of each library brand from brands.csv (`company` and `brands` columns: brand
/// names separated by '|', each optionally followed by a "(note)"), matched by slug as in
/// ml/brand_spend.py: the first company listing a matching name wins. Every brand must map.
pub fn company_of_brands(brands: &[String], brands_csv: &Path) -> Result<HashMap<String, String>> {
    let mut rd = csv::Reader::from_path(brands_csv).with_context(|| format!("reading {}", brands_csv.display()))?;
    let headers = rd.headers()?.clone();
    let col = |name: &str| headers.iter().position(|h| h == name).with_context(|| format!("{}: no {name:?} column", brands_csv.display()));
    let (c_company, c_brands) = (col("company")?, col("brands")?);
    let mut by_slug: HashMap<String, String> = HashMap::new();
    for row in rd.records() {
        let row = row.with_context(|| format!("parsing {}", brands_csv.display()))?;
        let company = row.get(c_company).unwrap_or_default().to_string();
        for item in row.get(c_brands).unwrap_or_default().split('|') {
            let name = item.split('(').next().unwrap_or_default().trim();
            if name.is_empty() {
                continue;
            }
            for s in slug_variants(name) {
                by_slug.entry(s).or_insert_with(|| company.clone());
            }
        }
    }
    let missing: Vec<&str> = brands.iter().filter(|b| !by_slug.contains_key(*b)).map(String::as_str).collect();
    ensure!(missing.is_empty(), "{}: no company lists the brands {missing:?}", brands_csv.display());
    let wanted: HashSet<&str> = brands.iter().map(String::as_str).collect();
    Ok(by_slug.into_iter().filter(|(s, _)| wanted.contains(s.as_str())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// Toy label set: 3 brands, 5 variants.
    fn toy() -> Labels {
        Labels {
            variants: ["a/x", "a/y", "b/x", "c/x", "c/y"].map(String::from).to_vec(),
            designs: ["a/1", "b/1", "c/1", "c/2"].map(String::from).to_vec(),
            brands: ["a", "b", "c"].map(String::from).to_vec(),
            variant_design: vec![0, 0, 1, 2, 3],
            variant_brand: vec![0, 0, 1, 2, 2],
        }
    }

    #[test]
    fn levels_parse_and_partition_the_variants() {
        assert_eq!("Company".parse::<Level>().unwrap(), Level::Company);
        assert!("galaxy".parse::<Level>().is_err());
        let l = toy();
        let d = Grouping::designs(&l);
        assert_eq!((d.len(), d.variant_group.clone(), d.group_brands[3].clone()), (4, vec![0, 0, 1, 2, 3], vec![2]));
        let g = Grouping::custom(&l, &BrandGroups { groups: BTreeMap::from([("ac".to_string(), vec!["a".to_string(), "c".to_string()])]) }).unwrap();
        assert_eq!(g.names, vec!["ac", "b"]);
        assert_eq!(g.variant_group, vec![0, 0, 1, 0, 0]);
        assert_eq!(g.group_brands, vec![vec![0, 2], vec![1]]);
        // Unknown member, brand in two groups, group named after an outside brand.
        let bad = |pairs: &[(&str, &[&str])]| BrandGroups { groups: pairs.iter().map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect())).collect() };
        assert!(Grouping::custom(&l, &bad(&[("x", &["a", "zz"])])).is_err());
        assert!(Grouping::custom(&l, &bad(&[("x", &["a"]), ("y", &["a", "b"])])).is_err());
        assert!(Grouping::custom(&l, &bad(&[("b", &["a", "c"])])).is_err());
        assert!(Grouping::custom(&l, &bad(&[("a", &["a", "c"])])).is_ok());
    }

    #[test]
    fn slugs_match_the_python_rule() {
        assert_eq!(slug("McDonald's"), "mcdonald-s");
        assert_eq!(slug("L'Oréal Paris"), "l-oreal-paris");
        assert_eq!(slug("Disney+"), "disney-plus");
        assert_eq!(slug("AT&T"), "at-and-t");
        assert_eq!(slug("  P&G "), "p-and-g");
        assert_eq!(slug("Nescafé"), "nescafe");
        assert!(slug_variants("Lay's / Frito-Lay").contains(&"frito-lay".to_string()));
    }

    /// The company of every library brand matches ml/brand_spend.tsv (written by
    /// ml/brand_spend.py from the same brands.csv).
    #[test]
    fn companies_match_brand_spend_tsv() {
        let (csv_path, tsv_path) = (root().join(DEFAULT_BRANDS_CSV), root().join("ml/brand_spend.tsv"));
        if !csv_path.exists() || !tsv_path.exists() {
            eprintln!("skipping: {} or {} missing", csv_path.display(), tsv_path.display());
            return;
        }
        let tsv = fs::read_to_string(&tsv_path).unwrap();
        let want: Vec<(String, String)> = tsv.lines().skip(1).map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f[0].to_string(), f[1].to_string())
        }).collect();
        let brands: Vec<String> = want.iter().map(|(b, _)| b.clone()).collect();
        let got = company_of_brands(&brands, &csv_path).unwrap();
        for (b, c) in &want {
            assert_eq!(&got[b], c, "company of {b}");
        }
        assert_eq!(want.len(), 133);
    }
}
