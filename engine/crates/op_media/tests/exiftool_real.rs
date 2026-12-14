//! The pool against the real ExifTool on the committed images. These tests need `exiftool` (12.15 or newer) and
//! `setpriv`. The tests that read files outside the repository are in `exiftool_inputs.rs` (feature `host-data`).

mod real_pool;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use op_media::capture::READ_TAGS;
use real_pool::real_pool;
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

#[tokio::test]
async fn the_real_exiftool_returns_the_recorded_rows_of_the_committed_images() {
    let recorded: Value = serde_json::from_str(
        &std::fs::read_to_string(
            repo_root().join("engine/crates/op_media/tests/fixtures/exiftool/recorded.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let (pool, width) = real_pool().await;
    let mut jobs = Vec::new();
    for item in recorded["rows"].as_array().unwrap() {
        let name = item["name"].as_str().unwrap().to_owned();
        if !name.starts_with("scenario/") && !name.starts_with("sidecar/") {
            let mut expected = item["row"].as_object().unwrap().clone();
            expected.remove("SourceFile");
            jobs.push((name, expected));
        }
    }
    assert!(jobs.len() > 60);
    for chunk in jobs.chunks(width) {
        let tasks: Vec<_> = chunk
            .iter()
            .cloned()
            .map(|(name, expected)| {
                let (pool, path) = (Arc::clone(&pool), repo_root().join(&name));
                tokio::spawn(async move {
                    let mut got = pool
                        .read(&path, &READ_TAGS)
                        .await
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    got.remove("SourceFile");
                    (name, expected, got)
                })
            })
            .collect();
        for task in tasks {
            let (name, expected, got) = task.await.unwrap();
            assert_eq!(got, expected, "{name}");
        }
    }
    pool.close().await;
}
