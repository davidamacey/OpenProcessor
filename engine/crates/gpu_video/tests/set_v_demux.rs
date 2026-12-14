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
    gpu_parity::inputs::required_path("OP_VIDEO_SET_V", "the folder of video set V")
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
    // A file the demuxer fails on for a reason `outcome` has no name for is a defect, not a refusal.
    let mut unknown: Vec<String> = Vec::new();
    let mut known = |path: &Path, e: &VideoError| {
        let name = outcome(e);
        if matches!(name, "other" | "io") {
            unknown.push(format!("{}: {e}", path.display()));
        }
        name
    };
    for path in &all {
        let started = std::time::Instant::now();
        let key = match Mp4Demuxer::open(path) {
            Ok(mut d) => {
                let info = d.info().clone();
                // Read the first packet: a sample table that points outside the file shows here.
                match d.next_packet() {
                    Ok(_) => format!("ok {:?}", info.codec),
                    Err(e) => format!("first packet: {}", known(path, &e)),
                }
            }
            Err(e) => {
                let detail = e.to_string();
                let detail = detail.split(':').next().unwrap_or("").to_owned();
                format!("{} [{detail}]", known(path, &e))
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
    assert!(
        unknown.is_empty(),
        "files that fail for no known reason: {unknown:#?}"
    );
    assert!(
        counts.keys().any(|k| k.starts_with("ok ")),
        "no file of the set demuxes: {counts:?}"
    );
}
