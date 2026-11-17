//! JSON-lines detection log: one record per (frame, track) so runs can be audited and
//! evaluated without re-running detection.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use brandmask_core::warp::Geometry;

use crate::Action;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectionRecord {
    pub frame: usize,
    pub time_s: f64,
    pub track_id: u64,
    pub brand: String,
    pub variant: String,
    pub action: Action,
    /// Index of the matching policy rule (None = profile default).
    pub rule: Option<usize>,
    pub score: f64,
    pub inliers: usize,
    pub geometry: Geometry,
    /// Warped hull polygons in frame px.
    pub hulls: Vec<Vec<[f64; 2]>>,
    /// Bounding box of the final masked region [x0, y0, x1, y1] (empty when allowed).
    pub bbox: Option<[f64; 4]>,
    pub indented: bool,
    /// "detect" on keyframes, "track" otherwise.
    pub source: String,
}

pub struct DetectionLog {
    out: BufWriter<File>,
}

impl DetectionLog {
    pub fn create(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(DetectionLog { out: BufWriter::new(File::create(path)?) })
    }

    pub fn write(&mut self, r: &DetectionRecord) -> Result<()> {
        serde_json::to_writer(&mut self.out, r)?;
        self.out.write_all(b"\n")?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.out.flush()?;
        Ok(())
    }
}

pub fn read_log(path: &Path) -> Result<Vec<DetectionRecord>> {
    let f = BufReader::new(File::open(path)?);
    let mut out = Vec::new();
    for line in f.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(&line)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::warp::Homography;
    use std::env;
    use std::process;

    #[test]
    fn roundtrip() {
        let dir = env::temp_dir().join(format!("bm-log-{}", process::id()));
        let path = dir.join("d.jsonl");
        let rec = DetectionRecord {
            frame: 3,
            time_s: 0.1,
            track_id: 7,
            brand: "acme".into(),
            variant: "primary".into(),
            action: Action::Mask,
            rule: None,
            score: 0.9,
            inliers: 40,
            geometry: Geometry::Homography(Homography::identity()),
            hulls: vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
            bbox: Some([0.0, 0.0, 1.0, 1.0]),
            indented: false,
            source: "detect".into(),
        };
        let mut log = DetectionLog::create(&path).unwrap();
        log.write(&rec).unwrap();
        log.flush().unwrap();
        drop(log);
        assert_eq!(read_log(&path).unwrap(), vec![rec]);
        let _ = fs::remove_dir_all(dir);
    }
}
