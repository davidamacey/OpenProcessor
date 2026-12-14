//! The demuxer's clock of each clip named in the file `OP_VIDEO_CLOCK_LIST` (one path a line), as
//! `CLOCK<TAB>path<TAB>start_s<TAB>first_pts_s` lines: the container's presentation start, and the
//! time the earliest shown frame gets from it. `scripts/research/video/clock_parity.py` compares them with
//! `ffprobe`'s and judges; this program only prints, so it is an example (a cargo example is built by
//! `cargo build --examples` and run by name, <https://doc.rust-lang.org/cargo/reference/cargo-targets.html#examples>)
//! and no test list names it. A clip named in the list that the demuxer refuses stops it with an error.
//!
//! ```text
//! OP_VIDEO_CLOCK_LIST=clips.txt cargo run -p gpu_video --example clock_dump
//! ```

use std::path::Path;

use gpu_video::demux;

/// How many packets, in decode order, the earliest shown frame is looked for among (reordering depth).
const PACKETS_LOOKED_AT: usize = 64;

fn main() {
    let list = gpu_parity::inputs::required_path(
        "OP_VIDEO_CLOCK_LIST",
        "a file with one clip path per line",
    );
    let text = std::fs::read_to_string(&list).expect("the list is readable");
    let mut clips = 0;
    for path in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        // A refused clip would print no line and the comparison with ffprobe would silently lose it.
        let mut source = demux::open(Path::new(path))
            .unwrap_or_else(|e| panic!("{path} is named in the list but does not open: {e}"));
        let start_s = source.info().start_s;
        let mut first_us = i64::MAX;
        for _ in 0..PACKETS_LOOKED_AT {
            match source.next_packet() {
                Ok(Some(packet)) => first_us = first_us.min(packet.pts_us),
                _ => break,
            }
        }
        assert!(
            start_s.is_finite(),
            "{path}: the start time is not a number"
        );
        assert_ne!(first_us, i64::MAX, "{path}: the demuxer gave no packet");
        println!("CLOCK\t{path}\t{start_s:.6}\t{:.6}", first_us as f64 / 1e6);
        clips += 1;
    }
    assert!(clips > 0, "the list {} names no clip", list.display());
}
