//! Demux coverage over video set V (`scripts/datasets/video_set_v.py`, public data): every MP4 and
//! MOV file under the set's folder is opened, and the outcomes are counted. Needs the data, so it
//! is ignored by default:
//!
//! ```text
//! OP_VIDEO_SET_V=/path/to/video_set_v cargo test -p gpu_video --test set_v_demux -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gpu_video::VideoError;
use gpu_video::demux::{Mp4Demuxer, PacketSource};

fn root() -> PathBuf {
    std::env::var_os("OP_VIDEO_SET_V")
        .map(PathBuf::from)
        .expect("set OP_VIDEO_SET_V to the folder of video set V")
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("mp4" | "mov" | "m4v")
        ) {
            out.push(path);
        }
    }
}

fn outcome(err: &VideoError) -> &'static str {
    match err {
        VideoError::Io { .. } => "io",
        VideoError::Container(_) => "container (unreadable)",
        VideoError::NoVideo(_) => "no video stream",
        VideoError::Unsupported(_) => "unsupported (codec refusal)",
        VideoError::SampleTable(_) => "sample table (unreadable)",
        _ => "other",
    }
}

#[test]
#[ignore = "needs video set V on disk (OP_VIDEO_SET_V)"]
fn every_mp4_and_mov_of_set_v_demuxes_or_is_refused_for_a_known_reason() {
    let mut all = Vec::new();
    files(&root(), &mut all);
    assert!(!all.is_empty(), "no MP4 or MOV under {}", root().display());
    all.sort();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut slowest = std::time::Duration::ZERO;
    for path in &all {
        let started = std::time::Instant::now();
        let key = match Mp4Demuxer::open(path) {
            Ok(mut d) => {
                let info = d.info().clone();
                // Read the first packet: a sample table that points outside the file shows here.
                match d.next_packet() {
                    Ok(_) => format!("ok {:?}", info.codec),
                    Err(e) => format!("first packet: {}", outcome(&e)),
                }
            }
            Err(e) => {
                let detail = e.to_string();
                let detail = detail.split(':').next().unwrap_or("").to_owned();
                format!("{} [{detail}]", outcome(&e))
            }
        };
        slowest = slowest.max(started.elapsed());
        *counts.entry(key).or_default() += 1;
    }
    println!(
        "SPIKE demux files={} slowest_open_ms={}",
        all.len(),
        slowest.as_millis()
    );
    for (outcome, n) in &counts {
        println!("SPIKE demux {n:5}  {outcome}");
    }
}

/// The demuxer's clock of each clip named in the file `OP_VIDEO_CLOCK_LIST` (one path a line), as
/// `CLOCK<TAB>path<TAB>start_s<TAB>first_pts_s` lines: the container's presentation start, and the
/// time the earliest shown frame gets from it. `scripts/research/video/clock_parity.py` compares
/// them with `ffprobe`'s. A clip the demuxer refuses prints no line.
///
/// ```text
/// OP_VIDEO_CLOCK_LIST=clips.txt cargo test -p gpu_video --test set_v_demux clock_dump -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs a list of clips (OP_VIDEO_CLOCK_LIST)"]
fn clock_dump() {
    let list = std::env::var_os("OP_VIDEO_CLOCK_LIST")
        .map(PathBuf::from)
        .expect("set OP_VIDEO_CLOCK_LIST to a file with one clip path per line");
    let text = std::fs::read_to_string(&list).expect("the list is readable");
    for path in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Ok(mut source) = gpu_video::demux::open(Path::new(path)) else {
            continue;
        };
        let start_s = source.info().start_s;
        // the earliest shown frame is among the first packets in decode order (reordering depth)
        let mut first_us = i64::MAX;
        for _ in 0..64 {
            match source.next_packet() {
                Ok(Some(packet)) => first_us = first_us.min(packet.pts_us),
                _ => break,
            }
        }
        println!("CLOCK\t{path}\t{start_s:.6}\t{:.6}", first_us as f64 / 1e6);
    }
}
