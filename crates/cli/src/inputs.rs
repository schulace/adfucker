//! Input resolution shared by the commands that take a synth root, a frame dir or a video.

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

use brandmask_core::video::is_stdin;
use brandmask_eval::clip_dirs;

/// Video file extensions taken from a directory of videos.
const VIDEO_EXTS: [&str; 5] = ["mp4", "webm", "mkv", "mov", "avi"];

/// (input, output dir) per job: one per clip of a synth root (its `frames/`), one per video of a
/// directory of video files, else the input itself (a frame dir, a video file, or `-` for stdin).
pub fn resolve_inputs(input: &Path, out: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    if is_stdin(input) {
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    if input.is_dir() {
        let clips = clip_dirs(input)?;
        if !clips.is_empty() {
            return Ok(clips.into_iter().map(|c| (c.join("frames"), out.join(c.file_name().unwrap()))).collect());
        }
        // A directory of video files: one job per video, out/<file stem> (one process, models loaded once).
        let mut videos: Vec<PathBuf> = std::fs::read_dir(input)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| VIDEO_EXTS.contains(&e.to_ascii_lowercase().as_str())))
            .collect();
        if !videos.is_empty() {
            videos.sort();
            return Ok(videos.into_iter().map(|v| {
                let o = out.join(v.file_stem().unwrap());
                (v, o)
            }).collect());
        }
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    if input.exists() {
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    bail!("input {} not found", input.display())
}
