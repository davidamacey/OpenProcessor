//! A stored original is read as a file through `fingerprint::file_of`: the object is copied into
//! the landing folder for the call and the copy is gone when the call ends, answered or dropped.

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use op_api::photo_path::fingerprint::file_of;
use op_storage::keys::StorageKey;
use serde_json::{Value, json};

use super::{Bucketed, PROJECT, bytes_of, error_kind, original_key, sha_hex};
use crate::photo_fingerprint::{host_image, results};
use crate::support::bounded;

impl Bucketed {
    /// Every file left under the landing folder.
    fn landing_files(&self) -> Vec<PathBuf> {
        fn walk(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, out);
                } else {
                    out.push(path);
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.store.settings.roots.landing, &mut out);
        out
    }
}

#[tokio::test]
async fn capture_and_fingerprint_of_a_stored_original_answer_as_the_same_bytes_under_source() {
    bounded("bucket_capture_fingerprint", async {
        let b = Bucketed::new().await;
        let jpeg = host_image("jpeg_exif_orientation_6.jpg");
        let stored = b.place(PROJECT, &jpeg).await;
        let source = b.store.source("a/o6.jpg", &jpeg);

        for call in ["fingerprint", "capture"] {
            let got = results(&b.post(call, json!({"keys": [stored, source]})).await);
            for entry in &got {
                assert!(entry.get("error").is_none(), "{call}: {entry}");
            }
            // The key names the file, and `mtime_ns` is the time of the file that was read: for a
            // stored original on a bucket that is the copy made for this call, not the bytes.
            let without_key = |entry: &Value| {
                let mut entry = entry.clone();
                let fields = entry.as_object_mut().unwrap();
                fields.remove("key");
                fields.remove("mtime_ns");
                entry
            };
            assert_eq!(without_key(&got[0]), without_key(&got[1]), "{call}");
            assert_eq!(
                b.landing_files(),
                Vec::<PathBuf>::new(),
                "{call} left a file"
            );
        }
        b.stop().await;
    })
    .await;
}

/// A JPEG is its own picture, so `raw_preview` answers with no preview object; what the call
/// proves here is that the stored original was read and no file is left. A real camera RAW is the
/// owed row of the bucket gate (`tests/live/test_live_bucket_store.py`).
#[tokio::test]
async fn raw_preview_of_a_stored_original_reads_it_and_leaves_no_landing_file() {
    bounded("bucket_raw_preview", async {
        let b = Bucketed::new().await;
        let jpeg = host_image("jpeg_baseline_420_small.jpg");
        let stored = b.place(PROJECT, &jpeg).await;

        let got = results(
            &b.post(
                "raw_preview",
                json!({"project_key": PROJECT, "keys": [stored]}),
            )
            .await,
        );

        assert_eq!(got[0]["size"], jpeg.len(), "{}", got[0]);
        assert_eq!(got[0]["preview_key"], Value::Null, "{}", got[0]);
        assert_eq!(b.landing_files(), Vec::<PathBuf>::new());
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_missing_stored_original_is_not_found_and_one_that_does_not_match_its_key_is_changed() {
    bounded("bucket_missing_changed", async {
        let b = Bucketed::new().await;
        let missing = original_key(PROJECT, &sha_hex(b"absent"));
        let wrong = original_key(PROJECT, &sha_hex(&bytes_of(10, 5_000)));
        b.put(&wrong, b"not the bytes the key names").await;

        let got = results(
            &b.post("fingerprint", json!({"keys": [missing, wrong]}))
                .await,
        );

        assert_eq!(error_kind(&got[0]), "not_found", "{}", got[0]);
        assert_eq!(error_kind(&got[1]), "failed", "{}", got[1]);
        let detail = got[1]["error"]["detail"].as_str().unwrap();
        assert!(detail.starts_with("changed"), "{detail}");
        assert_eq!(b.landing_files(), Vec::<PathBuf>::new());
        b.stop().await;
    })
    .await;
}

/// A kept video still on a bucket is copied into the landing folder for the call, like a stored
/// original, and the copy is gone when the call ends. Its key does not name its bytes, so the
/// answer is the hash of what is stored (the caller compares it with the one written with the
/// still). A key that is not a still (a poster rendition) stays `bad_key` and nothing is fetched
/// for it; a still that is not there is `not_found`.
#[tokio::test]
async fn a_video_still_on_a_bucket_is_fetched_for_the_call_and_other_derived_keys_are_refused() {
    bounded("bucket_still_fetched", async {
        let b = Bucketed::new().await;
        let video = "0123456789abcdef0123456789abcdef";
        let still = format!("projects/{PROJECT}/derived/video/{video}/stills/000012500.jpg");
        let absent = format!("projects/{PROJECT}/derived/video/{video}/stills/000099000.jpg");
        let poster = format!("projects/{PROJECT}/derived/thumbs/{video}/grid_360.jpg");
        let jpeg = host_image("jpeg_baseline_420_small.jpg");
        b.put(&still, &jpeg).await;
        b.put(&poster, &jpeg).await;

        let got = results(
            &b.post("fingerprint", json!({"keys": [still, absent, poster]}))
                .await,
        );

        assert!(got[0].get("error").is_none(), "{}", got[0]);
        assert_eq!(got[0]["sha256"], sha_hex(&jpeg), "{}", got[0]);
        assert_eq!(got[0]["size"], jpeg.len(), "{}", got[0]);
        assert_eq!(error_kind(&got[1]), "not_found", "{}", got[1]);
        assert_eq!(error_kind(&got[2]), "bad_key", "{}", got[2]);
        assert_eq!(b.landing_files(), Vec::<PathBuf>::new());
        b.stop().await;
    })
    .await;
}

/// A request whose future is dropped while it holds the file (the client is gone) must not leave
/// the file: the task here holds it and never finishes, then is aborted.
#[tokio::test]
async fn a_request_dropped_while_it_holds_the_file_leaves_no_landing_file() {
    bounded("bucket_dropped", async {
        let b = Bucketed::new().await;
        let stored = b
            .place(PROJECT, &host_image("jpeg_baseline_420_small.jpg"))
            .await;
        let (state, key) = (b.state.clone(), StorageKey::parse(&stored).unwrap());
        let (held, holding) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _file = file_of(&state, key).await.unwrap();
            held.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        holding.await.unwrap();
        assert_eq!(b.landing_files().len(), 1, "the original is not a file");

        task.abort();
        let _ = task.await;

        let bound = Instant::now() + Duration::from_secs(10);
        while !b.landing_files().is_empty() {
            assert!(Instant::now() < bound, "the file stays");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        b.stop().await;
    })
    .await;
}
