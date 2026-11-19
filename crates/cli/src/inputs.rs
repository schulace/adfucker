//! Input resolution shared by the commands that take a synth root, a frame dir or a video.

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

use brandmask_core::video::is_stdin;
use brandmask_eval::clip_dirs;

/// (input, output dir) per job: one per clip of a synth root (its `frames/`), else the input
/// itself (a frame dir, a video file, or `-` for stdin).
pub fn resolve_inputs(input: &Path, out: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    if is_stdin(input) {
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    if input.is_dir() {
        let clips = clip_dirs(input)?;
        if !clips.is_empty() {
            return Ok(clips.into_iter().map(|c| (c.join("frames"), out.join(c.file_name().unwrap()))).collect());
        }
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    if input.exists() {
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    bail!("input {} not found", input.display())
}
