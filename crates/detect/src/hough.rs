//! Hough clustering of matches on similarity transforms (Lowe-style). Each correspondence
//! predicts the template centre's frame position, scale and rotation; votes go to the 2
//! nearest bins per dimension so clusters straddling bin edges are not split.

use std::collections::HashMap;
use std::f64::consts::PI;

use nalgebra::Vector2;

use brandmask_core::geom::Pt;

#[derive(Clone, Copy, Debug)]
pub struct Correspondence {
    pub variant: usize,
    pub tpl: Pt,
    pub frame: Pt,
    pub tpl_size: f64,
    pub tpl_angle: f64,
    pub frame_size: f64,
    pub frame_angle: f64,
    pub distance: u32,
}

#[derive(Clone, Debug)]
pub struct HoughConfig {
    pub angle_bin_deg: f64,
    /// log2 scale bin width.
    pub scale_bin: f64,
    /// Location bin size as a fraction of the predicted logo size in the frame.
    pub loc_bin_frac: f64,
    pub min_votes: usize,
    pub max_clusters: usize,
}

impl Default for HoughConfig {
    fn default() -> Self {
        HoughConfig { angle_bin_deg: 30.0, scale_bin: 1.0, loc_bin_frac: 0.25, min_votes: 5, max_clusters: 8 }
    }
}

fn two_bins(v: f64) -> [i64; 2] {
    let f = v.floor();
    let other = if v - f < 0.5 { f - 1.0 } else { f + 1.0 };
    [f as i64, other as i64]
}

/// `centre` = template centre, `tpl_extent` = template max side (canonical px).
/// Returns clusters as index lists into `corrs`, largest first.
pub fn hough_clusters(corrs: &[Correspondence], centre: Pt, tpl_extent: f64, cfg: &HoughConfig) -> Vec<Vec<usize>> {
    let mut bins: HashMap<(i64, i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, c) in corrs.iter().enumerate() {
        if c.tpl_size <= 0.0 || c.frame_size <= 0.0 {
            continue;
        }
        let s = c.frame_size / c.tpl_size;
        let mut da = c.frame_angle - c.tpl_angle;
        while da < 0.0 {
            da += 2.0 * PI;
        }
        while da >= 2.0 * PI {
            da -= 2.0 * PI;
        }
        let (sn, cs) = da.sin_cos();
        let v = centre - c.tpl;
        let pred = c.frame + Vector2::new(s * (cs * v.x - sn * v.y), s * (sn * v.x + cs * v.y));
        let n_ang = (360.0 / cfg.angle_bin_deg).round() as i64;
        let ab = da.to_degrees() / cfg.angle_bin_deg;
        let sb = s.log2() / cfg.scale_bin;
        for a in two_bins(ab) {
            let a = a.rem_euclid(n_ang);
            for sbin in two_bins(sb) {
                // Location bin size must depend on the *quantised* scale, otherwise matches
                // with slightly different scale estimates land in unrelated location bins.
                let s_q = ((sbin as f64 + 0.5) * cfg.scale_bin).exp2();
                let loc = (cfg.loc_bin_frac * s_q * tpl_extent).max(4.0);
                for xb in two_bins(pred.x / loc) {
                    for yb in two_bins(pred.y / loc) {
                        bins.entry((a, sbin, xb, yb)).or_default().push(i);
                    }
                }
            }
        }
    }
    let mut clusters: Vec<Vec<usize>> = bins.into_values().filter(|v| v.len() >= cfg.min_votes).collect();
    for c in &mut clusters {
        c.sort_unstable();
        c.dedup();
    }
    clusters.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
    clusters.dedup();
    // Drop clusters that are subsets of a larger one already kept.
    let mut kept: Vec<Vec<usize>> = Vec::new();
    for c in clusters {
        if kept.iter().any(|k| c.iter().all(|i| k.binary_search(i).is_ok())) {
            continue;
        }
        kept.push(c);
        if kept.len() >= cfg.max_clusters {
            break;
        }
    }
    kept
}

/// Unions clusters that share a correspondence (transitively), largest first. A logo bent by
/// cloth or a cylinder has a different local position / scale / angle across its surface, so
/// its votes spread over neighbouring Hough bins; since every match votes into 2 bins per
/// dimension, those bins share members and merge back into one group. RANSAC then picks the
/// consistent subset out of the merged group.
pub fn merge_overlapping(clusters: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    let n = clusters.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut owner: HashMap<usize, usize> = HashMap::new();
    for (ci, c) in clusters.iter().enumerate() {
        for &m in c {
            if let Some(&o) = owner.get(&m) {
                let (a, b) = (root(&mut parent, o), root(&mut parent, ci));
                if a != b {
                    parent[a] = b;
                }
            } else {
                owner.insert(m, ci);
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ci, c) in clusters.into_iter().enumerate() {
        groups.entry(root(&mut parent, ci)).or_default().extend(c);
    }
    let mut out: Vec<Vec<usize>> = groups
        .into_values()
        .map(|mut g| {
            g.sort_unstable();
            g.dedup();
            g
        })
        .collect();
    out.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::geom::pt;
    use brandmask_core::rng::Rng;
    use brandmask_core::warp::{Similarity, Warp};

    #[test]
    fn consistent_matches_form_one_cluster_outliers_do_not() {
        let s = Similarity { scale: 0.5, angle: 0.4, tx: 300.0, ty: 200.0 };
        let mut rng = Rng::new(2);
        let mut corrs = Vec::new();
        for _ in 0..30 {
            let t = pt(rng.range(0.0, 400.0), rng.range(0.0, 200.0));
            let ta = rng.range(-3.0, 3.0);
            corrs.push(Correspondence { variant: 0, tpl: t, frame: s.map(&t), tpl_size: 31.0, tpl_angle: ta, frame_size: 15.5, frame_angle: ta + 0.4, distance: 10 });
        }
        for _ in 0..30 {
            corrs.push(Correspondence {
                variant: 0,
                tpl: pt(rng.range(0.0, 400.0), rng.range(0.0, 200.0)),
                frame: pt(rng.range(0.0, 1000.0), rng.range(0.0, 1000.0)),
                tpl_size: 31.0,
                tpl_angle: rng.range(-3.0, 3.0),
                frame_size: rng.range(5.0, 60.0),
                frame_angle: rng.range(-3.0, 3.0),
                distance: 40,
            });
        }
        let cl = hough_clusters(&corrs, pt(200.0, 100.0), 400.0, &HoughConfig::default());
        assert!(!cl.is_empty());
        assert!(cl[0].iter().filter(|&&i| i < 30).count() >= 28);
        assert!(cl[0].iter().filter(|&&i| i >= 30).count() <= 3);
    }

    #[test]
    fn overlapping_clusters_merge_transitively_disjoint_ones_do_not() {
        let merged = merge_overlapping(vec![vec![1, 2, 3], vec![3, 4], vec![4, 5, 6], vec![10, 11]]);
        assert_eq!(merged, vec![vec![1, 2, 3, 4, 5, 6], vec![10, 11]]);
    }
}
