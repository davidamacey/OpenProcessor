//! The pool against the real ExifTool on files outside the repository; the target needs the cargo feature
//! `host-data` (tier `rust-host-data`, nextest profile `host-data`) and `exiftool` 12.15 or newer. Every input is
//! read through `gpu_parity::inputs`, so a missing one fails the test.
//!
//! ```text
//! OP_MEDIA_LIST=<paths> OP_MEDIA_OUT=<jsonl> OP_MEDIA_RAW_SAMPLE=<cr2> OP_MEDIA_PLAIN_SAMPLE=<raw named jpeg> \
//!   OP_MEDIA_TEXT_SAMPLE=<text file> cargo nextest run -p op_media --features op_media/host-data --profile host-data
//! ```
//!
//! The list test reads `OP_MEDIA_LIST` (one file path per line) and writes `OP_MEDIA_OUT`, one JSON
//! line per file: `{"path": ..., "capture": ...}` in the shape of `contracts/json/capture_cases.json`
//! (`expected`), or `{"path": ..., "error": ...}`. Python's `parse_capture(read_capture_file(...))`
//! over the same list must give the same `capture` on every line.

mod common;
mod real_pool;

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use common::capture_json;
use gpu_parity::inputs;
use op_media::capture::{READ_TAGS, parse_capture};
use real_pool::real_pool;
use serde_json::json;

#[tokio::test]
async fn capture_lines_for_a_list_of_files() {
    let list = inputs::required_path("OP_MEDIA_LIST", "a file with one photo path per line");
    let out = inputs::required_path("OP_MEDIA_OUT", "where the capture lines are written");
    let (pool, width) = real_pool().await;
    let paths: Vec<String> = std::fs::read_to_string(list)
        .unwrap()
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    let mut lines = String::new();
    // One pool's worth of reads in flight at a time keeps the spawned tasks bounded.
    for chunk in paths.chunks(width) {
        let tasks: Vec<_> = chunk
            .iter()
            .map(|path| {
                let (pool, path) = (Arc::clone(&pool), path.clone());
                tokio::spawn(async move {
                    match pool.read(Path::new(&path), &READ_TAGS).await {
                        Ok(tags) => {
                            json!({"path": path, "capture": capture_json(&parse_capture(&tags))})
                        }
                        Err(error) => json!({"path": path, "error": error.to_string()}),
                    }
                })
            })
            .collect();
        for task in tasks {
            writeln!(lines, "{}", task.await.unwrap()).unwrap();
        }
    }
    std::fs::write(out, lines).unwrap();
    pool.close().await;
}

/// `OP_MEDIA_RAW_SAMPLE` names a camera RAW with an embedded JPEG (a `.CR2` of raw.pixls.us), and
/// `OP_MEDIA_PLAIN_SAMPLE` a file with a RAW name that is a JPEG (a Raspberry Pi `.raw`), and
/// `OP_MEDIA_TEXT_SAMPLE` a text file: the first gives a JPEG, the second is a picture of its own,
/// the third is refused.
#[tokio::test]
async fn the_real_exiftool_gives_the_jpeg_of_a_raw_and_refuses_a_plain_file() {
    use op_media::preview::{Embedded, PreviewRead, read_embedded_jpeg};
    use std::time::Duration;

    let (pool, _) = real_pool().await;
    let bound = Duration::from_secs(60);
    let raw = inputs::required("OP_MEDIA_RAW_SAMPLE", "a camera RAW with an embedded JPEG");
    match read_embedded_jpeg(&pool, Path::new(&raw), bound)
        .await
        .unwrap()
    {
        PreviewRead::Jpeg { bytes, .. } => assert_eq!(bytes[..3], [0xFF, 0xD8, 0xFF]),
        other => panic!("a RAW with an embedded JPEG gave {other:?}"),
    }
    let plain = inputs::required("OP_MEDIA_PLAIN_SAMPLE", "a JPEG with a RAW name");
    assert!(matches!(
        read_embedded_jpeg(&pool, Path::new(&plain), bound)
            .await
            .unwrap(),
        PreviewRead::Itself { file_type } if file_type == "JPEG"
    ));
    let text = inputs::required("OP_MEDIA_TEXT_SAMPLE", "a text file");
    assert!(matches!(
        read_embedded_jpeg(&pool, Path::new(&text), bound)
            .await
            .unwrap(),
        PreviewRead::Refused(Embedded::NotRaw { .. })
    ));
    pool.close().await;
}
