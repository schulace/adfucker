//! Policy profiles decide, per detection, whether a logo is masked or allowed.
//!
//! ```toml
//! name = "mets-home-broadcast"
//! default = "mask"            # everything not matched below is masked
//! [fill]
//! mode = "blur_mean"
//! radius_frac = 0.25
//! noise = 6.0
//!
//! [[rule]]                    # rules are checked in order; FIRST match wins
//! action = "allow"
//! brand = "citigroup"         # exact slug, or a glob with '*' (e.g. "citi*")
//! variant = "*"               # optional, default "*"
//! start = "00:00:00"          # optional, video time (HH:MM:SS[.fff] or seconds)
//! end = "03:30:00"            # optional, exclusive
//! note = "Citi Field signage is part of the venue"
//! ```

pub mod log;

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use brandmask_mask::FillMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Mask,
    #[serde(alias = "deny")]
    Deny,
    Allow,
}

impl Action {
    /// `deny` is an alias for `mask`.
    pub fn masks(self) -> bool {
        !matches!(self, Action::Allow)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TimeSpec {
    Seconds(f64),
    Clock(String),
}

impl TimeSpec {
    pub fn seconds(&self) -> Result<f64> {
        match self {
            TimeSpec::Seconds(s) => Ok(*s),
            TimeSpec::Clock(s) => parse_clock(s),
        }
    }
}

/// "HH:MM:SS(.fff)", "MM:SS" or plain seconds.
pub fn parse_clock(s: &str) -> Result<f64> {
    let parts: Vec<&str> = s.trim().split(':').collect();
    let mut total = 0.0;
    if parts.is_empty() || parts.len() > 3 {
        bail!("bad time '{s}'");
    }
    for p in &parts {
        let v: f64 = p.parse().with_context(|| format!("bad time '{s}'"))?;
        total = total * 60.0 + v;
    }
    Ok(total)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rule {
    pub action: Action,
    #[serde(default = "star")]
    pub brand: String,
    #[serde(default = "star")]
    pub variant: String,
    #[serde(default)]
    pub start: Option<TimeSpec>,
    #[serde(default)]
    pub end: Option<TimeSpec>,
    #[serde(default)]
    pub note: Option<String>,
}

fn star() -> String {
    "*".to_string()
}

fn default_action() -> Action {
    Action::Mask
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_action")]
    pub default: Action,
    #[serde(default)]
    pub fill: FillMode,
    #[serde(default, rename = "rule")]
    pub rules: Vec<Rule>,
}

impl Default for Profile {
    fn default() -> Self {
        Profile { name: "mask-everything".into(), default: Action::Mask, fill: FillMode::default(), rules: Vec::new() }
    }
}

/// Glob with '*' wildcards (any run of characters). Case-insensitive.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let t: Vec<char> = text.to_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] != '*' && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub action: Action,
    /// Index of the matching rule, None = profile default.
    pub rule: Option<usize>,
}

impl Profile {
    pub fn load(path: &Path) -> Result<Profile> {
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let p: Profile = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Result<()> {
        for (i, r) in self.rules.iter().enumerate() {
            let s = r.start.as_ref().map(|t| t.seconds()).transpose()?;
            let e = r.end.as_ref().map(|t| t.seconds()).transpose()?;
            if let (Some(s), Some(e)) = (s, e) {
                if e <= s {
                    bail!("rule {i}: end must be after start");
                }
            }
        }
        Ok(())
    }

    pub fn decide(&self, brand: &str, variant: &str, t_seconds: f64) -> Decision {
        for (i, r) in self.rules.iter().enumerate() {
            if !glob_match(&r.brand, brand) || !glob_match(&r.variant, variant) {
                continue;
            }
            let start = r.start.as_ref().and_then(|t| t.seconds().ok()).unwrap_or(f64::NEG_INFINITY);
            let end = r.end.as_ref().and_then(|t| t.seconds().ok()).unwrap_or(f64::INFINITY);
            if t_seconds >= start && t_seconds < end {
                return Decision { action: r.action, rule: Some(i) };
            }
        }
        Decision { action: self.default, rule: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const METS: &str = r#"
        name = "mets"
        default = "mask"
        [fill]
        mode = "pixelate"
        block_frac = 0.2
        [[rule]]
        action = "allow"
        brand = "citigroup"
        [[rule]]
        action = "allow"
        brand = "pepsi*"
        variant = "wordmark"
        start = "00:10:00"
        end = 1200
    "#;

    #[test]
    fn citi_allowed_at_mets_game_everything_else_masked() {
        let p: Profile = toml::from_str(METS).unwrap();
        p.validate().unwrap();
        assert_eq!(p.decide("citigroup", "primary", 5.0).action, Action::Allow);
        assert!(p.decide("coca-cola", "primary", 5.0).action.masks());
        assert_eq!(p.fill, FillMode::Pixelate { block_frac: 0.2 });
    }

    #[test]
    fn time_ranges_and_globs() {
        let p: Profile = toml::from_str(METS).unwrap();
        assert!(p.decide("pepsico", "wordmark", 599.0).action.masks());
        assert_eq!(p.decide("pepsico", "wordmark", 600.0).action, Action::Allow);
        assert!(p.decide("pepsico", "wordmark", 1200.0).action.masks());
        assert!(p.decide("pepsico", "icon", 700.0).action.masks());
        assert_eq!(parse_clock("01:02:03.5").unwrap(), 3723.5);
        assert!(glob_match("*cola*", "Coca-Cola"));
        assert!(!glob_match("cola", "coca-cola"));
    }

    #[test]
    fn deny_alias_and_first_match_wins() {
        let p: Profile = toml::from_str(
            r#"
            default = "allow"
            [[rule]]
            action = "deny"
            brand = "nike"
            [[rule]]
            action = "allow"
            brand = "*"
        "#,
        )
        .unwrap();
        assert!(p.decide("nike", "icon", 0.0).action.masks());
        assert_eq!(p.decide("nike", "icon", 0.0).rule, Some(0));
        assert_eq!(p.decide("adidas", "icon", 0.0).action, Action::Allow);
    }

    #[test]
    fn bad_range_rejected() {
        let p: Profile = toml::from_str("[[rule]]\naction='allow'\nstart=10\nend=5\n").unwrap();
        assert!(p.validate().is_err());
    }
}
