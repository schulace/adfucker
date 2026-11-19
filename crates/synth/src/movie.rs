//! Movie backgrounds streamed at use time. A movie list (TSV: `name<TAB>source<TAB>duration_s`
//! `[<TAB>crop W:H:X:Y]` (picture area without letterbox bars, source pixels), `#` comments) names local files or HTTP URLs (e.g. Plex part URLs, written without a token).
//! `synth --movies LIST` only assigns each clip a movie and a start time (recorded in
//! clip.json) and writes the clip's overlay; [`fetch_frames`] decodes the background frames
//! with ffmpeg when the clip is composed (seg-pack, seg-crops, compose), so no movie frame is
//! ever stored. HTTP sources get `X-Plex-Token` from `BRANDMASK_PLEX_TOKEN` or
//! `~/.config/brandmask/plex_token`; error messages name the movie, never the URL.

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use image::RgbImage;
use serde::{Deserialize, Serialize};

use brandmask_core::rng::Rng;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Movie {
    pub name: String,
    /// File path or URL (without credentials).
    pub source: String,
    pub duration_s: f64,
    /// ffmpeg crop `W:H:X:Y` of the picture area (letterbox bars removed), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<String>,
}

/// A clip's background: `n` consecutive frames of `source` from `start_s`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MovieBackground {
    pub name: String,
    pub source: String,
    pub start_s: f64,
    /// Stem of the movie list the movie came from (e.g. movies_train): train / test split.
    pub list: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<String>,
}

fn valid_crop(c: &str) -> bool {
    let p: Vec<&str> = c.split(':').collect();
    p.len() == 4 && p.iter().all(|v| v.parse::<u32>().is_ok())
}

/// Share of a movie skipped at each end when picking start times (studio logos, credits).
const EDGE_SKIP: f64 = 0.08;

pub fn load_movies(path: &Path) -> Result<Vec<Movie>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading movie list {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        ensure!(f.len() >= 3, "{}:{}: expected name<TAB>source<TAB>duration_s", path.display(), i + 1);
        let duration_s: f64 = f[2].trim().parse().with_context(|| format!("{}:{}: duration {:?}", path.display(), i + 1, f[2]))?;
        ensure!(duration_s > 0.0, "{}:{}: duration must be positive", path.display(), i + 1);
        let crop = f.get(3).map(|c| c.trim()).filter(|c| !c.is_empty()).map(str::to_string);
        if let Some(c) = &crop {
            ensure!(valid_crop(c), "{}:{}: crop {c:?} is not W:H:X:Y", path.display(), i + 1);
        }
        out.push(Movie { name: f[0].to_string(), source: f[1].to_string(), duration_s, crop });
    }
    ensure!(!out.is_empty(), "movie list {} is empty", path.display());
    Ok(out)
}

/// Seeded choice of movie and start time for `clip` (clip `frames` long at `fps`).
pub fn assign(movies: &[Movie], list: &str, seed: u64, clip: usize, frames: usize, fps: f64) -> MovieBackground {
    let mut rng = Rng::derive(seed ^ 0x6d6f_7669_6573, clip as u64);
    let m = &movies[rng.below(movies.len())];
    let span = frames as f64 / fps.max(1.0) + 1.0;
    let lo = m.duration_s * EDGE_SKIP;
    let hi = (m.duration_s * (1.0 - EDGE_SKIP) - span).max(lo);
    let start_s = (rng.range(lo, hi.max(lo + 1e-3)) * 1000.0).round() / 1000.0;
    MovieBackground { name: m.name.clone(), source: m.source.clone(), start_s, list: list.to_string(), crop: m.crop.clone() }
}

fn token_file() -> Option<PathBuf> {
    env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/brandmask/plex_token"))
}

fn plex_token() -> Option<String> {
    if let Ok(t) = env::var("BRANDMASK_PLEX_TOKEN") {
        let t = t.trim().to_string();
        if !t.is_empty() {
            return Some(t);
        }
    }
    let t = fs::read_to_string(token_file()?).ok()?;
    let t = t.trim().to_string();
    (!t.is_empty()).then_some(t)
}

fn is_url(source: &str) -> bool {
    source.starts_with("http://") || source.starts_with("https://")
}

/// The input ffmpeg opens: URLs get the token appended.
fn resolved_input(source: &str) -> String {
    match (is_url(source), plex_token()) {
        (true, Some(t)) => format!("{source}{}X-Plex-Token={t}", if source.contains('?') { '&' } else { '?' }),
        _ => source.to_string(),
    }
}

/// Attempts per fetch: an HTTP server may drop a long-lived range request ("stream ends
/// prematurely"); ffmpeg reconnects within an attempt, and a failed attempt is retried.
const FETCH_ATTEMPTS: u32 = 4;

/// Wall-clock limit of one attempt (s): a stalled HTTP read can otherwise keep ffmpeg waiting
/// for minutes, and every clip of a seg-pack chunk waits for its slowest fetch. Enforced by a
/// watchdog thread that kills ffmpeg (portable: no coreutils `timeout` on Windows).
const FETCH_TIMEOUT_S: u64 = 45;

fn fetch_once(bg: &MovieBackground, n: usize, w: u32, h: u32) -> Result<Vec<RgbImage>> {
    let input = resolved_input(&bg.source);
    let bars = bg.crop.as_deref().filter(|c| valid_crop(c)).map(|c| format!("crop={c},")).unwrap_or_default();
    let vf = format!("{bars}scale={w}:{h}:force_original_aspect_ratio=increase:flags=bicubic,crop={w}:{h},format=rgb24");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin"]);
    if is_url(&bg.source) {
        // Fail instead of hanging on a stalled connection (microseconds); reconnect on drops.
        cmd.args(["-rw_timeout", "15000000", "-reconnect", "1", "-reconnect_on_network_error", "1", "-reconnect_delay_max", "4"]);
    }
    cmd.args(["-ss", &format!("{:.3}", bg.start_s), "-i", &input, "-an", "-sn", "-dn", "-frames:v", &n.to_string(), "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("spawning ffmpeg for a movie background")?;
    let mut stdout = child.stdout.take().ok_or_else(|| anyhow!("no ffmpeg stdout"))?;
    let mut stderr = child.stderr.take().ok_or_else(|| anyhow!("no ffmpeg stderr"))?;
    let err_reader = thread::spawn(move || {
        let mut s = Vec::new();
        let _ = stderr.read_to_end(&mut s);
        s
    });
    // Kills ffmpeg at the deadline; the blocked read below then sees end of stream.
    let watchdog = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(FETCH_TIMEOUT_S);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => return (Ok(status), false),
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    return (child.wait(), true);
                }
                Ok(None) => thread::sleep(Duration::from_millis(20)),
                Err(e) => return (Err(e), false),
            }
        }
    });
    let frame_bytes = (w * h * 3) as usize;
    let mut frames = Vec::with_capacity(n);
    for _ in 0..n {
        let mut buf = vec![0u8; frame_bytes];
        if stdout.read_exact(&mut buf).is_err() {
            break;
        }
        frames.push(RgbImage::from_raw(w, h, buf).ok_or_else(|| anyhow!("frame buffer size"))?);
    }
    drop(stdout);
    let (status, timed_out) = watchdog.join().map_err(|_| anyhow!("ffmpeg watchdog panicked"))?;
    let status = status.context("waiting for ffmpeg")?;
    let stderr = err_reader.join().unwrap_or_default();
    if frames.len() != n {
        let mut err = String::from_utf8_lossy(&stderr).into_owned();
        if timed_out {
            err = format!("timed out after {FETCH_TIMEOUT_S} s; {err}");
        }
        let err = match plex_token() {
            Some(t) => err.replace(t.as_str(), "<token>"),
            None => err,
        };
        bail!("movie {:?} at {:.1} s: got {} of {n} frames (ffmpeg {}): {}", bg.name, bg.start_s, frames.len(), status, err.trim());
    }
    Ok(frames)
}

/// `n` consecutive frames from `bg.start_s`, scaled to cover `w`x`h` and centre-cropped, as RGB.
/// Only the needed byte ranges of an HTTP source are read (ffmpeg seeks before decoding).
/// Retried with back-off ([`FETCH_ATTEMPTS`]); the last error is returned.
pub fn fetch_frames(bg: &MovieBackground, n: usize, w: u32, h: u32) -> Result<Vec<RgbImage>> {
    let mut last = None;
    for attempt in 0..FETCH_ATTEMPTS {
        if attempt > 0 {
            thread::sleep(Duration::from_secs(2u64 << attempt));
        }
        match fetch_once(bg, n, w, h) {
            Ok(f) => return Ok(f),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| anyhow!("no fetch attempt")).context(format!("{FETCH_ATTEMPTS} attempts")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn movies() -> Vec<Movie> {
        vec![
            Movie { name: "a".into(), source: "/m/a.mkv".into(), duration_s: 6000.0, crop: None },
            Movie { name: "b".into(), source: "http://host:32400/library/parts/1/2/file.mkv".into(), duration_s: 90.0, crop: Some("1920:800:0:140".into()) },
        ]
    }

    #[test]
    fn assignment_is_seeded_and_skips_the_ends() {
        let m = movies();
        for clip in 0..200 {
            let a = assign(&m, "movies_train", 7, clip, 4, 30.0);
            assert_eq!(a, assign(&m, "movies_train", 7, clip, 4, 30.0));
            let d = m.iter().find(|x| x.name == a.name).unwrap().duration_s;
            assert!(a.start_s >= d * EDGE_SKIP - 1e-6 && a.start_s <= d * (1.0 - EDGE_SKIP), "{a:?}");
        }
        let picked: Vec<String> = (0..50).map(|c| assign(&m, "l", 7, c, 4, 30.0).name).collect();
        assert!(picked.iter().any(|n| n == "a") && picked.iter().any(|n| n == "b"));
    }

    #[test]
    fn list_parses_and_rejects_bad_lines() {
        let dir = env::temp_dir().join(format!("bm-movies-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("l.tsv");
        fs::write(&p, "# name\tsource\tduration\nx\t/m/x.mkv\t120.5\n\ny\thttp://h/y\t60\t1920:800:0:140\n").unwrap();
        let l = load_movies(&p).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].duration_s, 120.5);
        assert_eq!(l[1].crop.as_deref(), Some("1920:800:0:140"));
        fs::write(&p, "x\t/m/x.mkv\t60\t1920x800\n").unwrap();
        assert!(load_movies(&p).is_err());
        fs::write(&p, "x\t/m/x.mkv\n").unwrap();
        assert!(load_movies(&p).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn token_goes_only_into_urls() {
        assert_eq!(resolved_input("/m/a.mkv"), "/m/a.mkv");
    }
}
