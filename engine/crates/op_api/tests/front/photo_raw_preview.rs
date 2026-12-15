//! `POST /internal/photo-path/v1/raw_preview`: the refusals of a file that is no camera RAW (the
//! real ExifTool reads a committed JPEG and a text file), and, with the cargo feature `host-data` (tier
//! `rust-host-data`) and `OP_RAW_PREVIEW_SAMPLE` naming a real camera RAW, the picture it keeps in the store
//! under the content of the RAW.

use std::fs;
use std::path::{Path, PathBuf};

use axum::body::Body;
use op_api::photo_path;
use op_api::state::AppState;
use op_storage::error::StorageError;
use op_storage::hash::Sha256Stream;
use op_storage::keys::{ProjectId, StorageKey};
use serde_json::{Value, json};

use crate::photo_fingerprint::{Store, results};
use crate::support::{Answer, Front, bounded, request, send, start_front_with};

const CALL: &str = "/internal/photo-path/v1/raw_preview";
const SMALL_JPEG: &str = "engine/crates/frame_engine/tests/golden/host/jpeg_baseline_420_small.jpg";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

async fn post(front: &Front, keys: &[String]) -> Answer {
    send(
        request(front, "POST", CALL)
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"project_key": 12, "keys": keys}).to_string(),
            ))
            .unwrap(),
    )
    .await
}

async fn front_of(store: &Store) -> (AppState, Front) {
    let state = AppState::new(&store.settings).await.unwrap();
    let front = start_front_with(store.settings.clone(), Some(photo_path::router(&state))).await;
    (state, front)
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

#[tokio::test]
async fn a_jpeg_is_its_own_picture_a_text_file_is_no_raw_and_a_bad_key_and_a_missing_file_say_so() {
    bounded("raw_preview_refusals", async {
        let store = Store::new(&[]);
        let jpeg = fs::read(repo_root().join(SMALL_JPEG)).unwrap();
        let keys = [
            store.source("a/photo.jpg", &jpeg),
            store.source("a/notes.txt", b"just some text, no picture"),
            "projects/12/derived/crops/ab/cd_0.jpg".to_owned(),
            "landing/12/missing.cr2".to_owned(),
        ];
        let (state, front) = front_of(&store).await;
        let got = results(&post(&front, &keys).await);
        assert_eq!(got.len(), keys.len());
        for (entry, key) in got.iter().zip(&keys) {
            assert_eq!(entry["key"], key.as_str(), "{entry}");
        }
        // A JPEG is a picture of its own, whatever it is named: no preview, the file is decoded.
        assert_eq!(got[0]["preview_key"], Value::Null, "{}", got[0]);
        assert_eq!(got[0]["created"], false, "{}", got[0]);
        assert_eq!(got[0]["size"], jpeg.len(), "{}", got[0]);
        assert_eq!(got[0]["full_width"], Value::Null, "{}", got[0]);
        assert_eq!(got[0]["full_height"], Value::Null, "{}", got[0]);
        assert_eq!(kind(&got[1]), "not_a_raw", "{}", got[1]);
        assert!(
            got[1]["error"]["detail"].as_str().unwrap().contains("TXT"),
            "the format ExifTool found is named: {}",
            got[1]
        );
        assert_eq!(kind(&got[2]), "bad_key");
        assert_eq!(kind(&got[3]), "not_found");
        // A refused file leaves nothing in the store.
        let mut stream = Sha256Stream::new();
        stream.update(&jpeg);
        let would_be = StorageKey::raw_preview(ProjectId(12), &stream.finish());
        assert!(matches!(
            state.derived.get(&would_be).await,
            Err(StorageError::NotFound { .. })
        ));
    })
    .await;
}

#[tokio::test]
async fn a_call_of_more_than_512_keys_is_refused() {
    bounded("raw_preview_bound", async {
        let store = Store::new(&[]);
        let (_state, front) = front_of(&store).await;
        let keys: Vec<String> = (0..513).map(|n| format!("landing/12/{n}.cr2")).collect();
        assert_eq!(
            post(&front, &keys).await.status,
            http::StatusCode::UNPROCESSABLE_ENTITY
        );
    })
    .await;
}

/// `OP_RAW_PREVIEW_SAMPLE` is a camera RAW with an embedded JPEG, for example a `.CR2` of raw.pixls.us.
#[cfg(feature = "host-data")]
#[tokio::test]
async fn a_real_raw_keeps_its_embedded_jpeg_under_its_content_once() {
    bounded("raw_preview_real", async {
        let sample = gpu_parity::inputs::required(
            "OP_RAW_PREVIEW_SAMPLE",
            "a camera RAW with an embedded JPEG",
        );
        let raw = fs::read(&sample).unwrap();
        let store = Store::new(&[]);
        let keys = [store.source("shots/IMG_0001.cr2", &raw)];
        let (state, front) = front_of(&store).await;
        let first = results(&post(&front, &keys).await);
        assert_eq!(first[0]["created"], true, "{}", first[0]);
        let preview_key = first[0]["preview_key"].as_str().unwrap();
        assert!(
            preview_key.starts_with("projects/12/derived/raw_previews/")
                && Path::new(&preview_key)
                    .extension()
                    .is_some_and(|ext| ext == "jpg"),
            "{preview_key}"
        );
        let stored = state
            .derived
            .get(&StorageKey::parse(preview_key).unwrap())
            .await
            .unwrap();
        assert_eq!(stored[..3], [0xFF, 0xD8, 0xFF]);
        assert_eq!(first[0]["size"], stored.len());
        // The size a full decode yields, from LibRaw's headers: a real number, at least the picture's size
        // (every sample of the set is a camera RAW LibRaw reads).
        let (width, height) = (&first[0]["full_width"], &first[0]["full_height"]);
        assert!(
            width.as_u64().is_some_and(|w| w > 0) && height.as_u64().is_some_and(|h| h > 0),
            "{}",
            first[0]
        );
        assert!(
            stored.len() < raw.len(),
            "the picture is smaller than the RAW"
        );

        let again = results(&post(&front, &keys).await);
        assert_eq!(again[0]["created"], false, "made once: {}", again[0]);
        assert_eq!(again[0]["preview_key"], first[0]["preview_key"]);
        assert_eq!(again[0]["size"], first[0]["size"]);
        assert_eq!(again[0]["full_width"], first[0]["full_width"]);
        assert_eq!(again[0]["full_height"], first[0]["full_height"]);
    })
    .await;
}
