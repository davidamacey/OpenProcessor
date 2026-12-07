//! The `adopt_upload` call over the internal listener (`INTERFACE.md` section 7): a finished
//! phone upload is moved into landing and hashed once; a refusal is a 409 with its code.
//!
//! The tests share one store folder, so each takes its own bytes and file names.

use std::path::PathBuf;

use axum::body::Body;
use http::StatusCode;
use op_storage::hash::Sha256Stream;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::support::{
    Answer, Front, bounded, request, send, settings, shared_folders, start_both, start_stub,
};

const PATH: &str = "/internal/photo-path/v1/adopt_upload";

fn upload_root() -> PathBuf {
    let root = shared_folders().0.join("phone-uploads");
    std::fs::create_dir_all(&root).unwrap();
    root
}

async fn front() -> Front {
    let (stub, _control) = start_stub().await;
    let root = upload_root();
    let root = root.display().to_string();
    let (public, internal) = start_both(settings(stub, &[("OP_PHONE_UPLOAD_ROOT", &root)])).await;
    public.stop().await;
    internal
}

/// Bytes no earlier run has stored, and their SHA-256.
fn fresh(len: usize) -> (Vec<u8>, String) {
    let mut data = Uuid::new_v4().as_bytes().to_vec();
    data.extend((0..len).map(|i| (i % 251) as u8));
    let mut stream = Sha256Stream::new();
    stream.update(&data);
    let sha = stream.finish().to_string();
    (data, sha)
}

async fn adopt(internal: &Front, body: &Value) -> Answer {
    send(
        request(internal, "POST", PATH)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

fn error_code(answer: &Answer) -> String {
    answer.json()["detail"]["error"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test]
async fn a_finished_upload_is_landed_and_answered_with_its_key_and_hashes() {
    bounded("adopt_ok", async {
        let internal = front().await;
        let (data, sha) = fresh(40_000);
        let file = upload_root().join(format!("12-{}", Uuid::new_v4()));
        std::fs::write(&file, &data).unwrap();

        let answer = adopt(
            &internal,
            &json!({"project_key": 9201, "path": file, "expect_sha256": sha}),
        )
        .await;

        assert_eq!(answer.status, StatusCode::OK, "{:?}", answer.body);
        let body = answer.json();
        assert_eq!(body["sha256"], sha);
        assert_eq!(body["size"], data.len());
        assert_eq!(body["imohash"].as_str().unwrap().len(), 32);
        assert!(body["video_extension"].is_null(), "{body}");
        let key = body["landing_key"].as_str().unwrap();
        assert!(key.starts_with(&format!("landing/9201/{sha}.")), "{key}");
        assert_eq!(std::fs::read(shared_folders().0.join(key)).unwrap(), data);
        assert!(!file.exists());
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_wrong_declared_sha256_is_a_409_digest_mismatch_and_lands_nothing() {
    bounded("adopt_mismatch", async {
        let internal = front().await;
        let (data, sha) = fresh(10_000);
        let file = upload_root().join(format!("12-{}", Uuid::new_v4()));
        std::fs::write(&file, &data).unwrap();

        let answer = adopt(
            &internal,
            &json!({"project_key": 9202, "path": file, "expect_sha256": "0".repeat(64)}),
        )
        .await;

        assert_eq!(answer.status, StatusCode::CONFLICT, "{:?}", answer.body);
        assert_eq!(error_code(&answer), "digest_mismatch");
        let landing = shared_folders().0.join("landing/9202");
        assert!(!landing.exists() || std::fs::read_dir(landing).unwrap().next().is_none());
        assert_ne!(sha, "");
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_path_outside_the_upload_folder_is_a_409_not_allowed_and_the_file_stays() {
    bounded("adopt_outside", async {
        let internal = front().await;
        let (data, sha) = fresh(1_000);
        let file = shared_folders().1.join(format!("stray-{}", Uuid::new_v4()));
        std::fs::write(&file, &data).unwrap();

        let answer = adopt(
            &internal,
            &json!({"project_key": 9203, "path": file, "expect_sha256": sha}),
        )
        .await;

        assert_eq!(answer.status, StatusCode::CONFLICT, "{:?}", answer.body);
        assert_eq!(error_code(&answer), "not_allowed");
        assert_eq!(std::fs::read(&file).unwrap(), data);
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_body_that_breaks_the_model_is_a_422_before_anything_is_read() {
    bounded("adopt_422", async {
        let internal = front().await;
        let good = "a".repeat(64);
        for (body, field) in [
            (
                json!({"project_key": 0, "path": "/p", "expect_sha256": good}),
                "project_key",
            ),
            (
                json!({"project_key": 1, "path": "", "expect_sha256": good}),
                "path",
            ),
            (
                json!({"project_key": 1, "path": "/p", "expect_sha256": "AB"}),
                "expect_sha256",
            ),
        ] {
            let answer = adopt(&internal, &body).await;
            assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY, "{field}");
            assert!(answer.json().to_string().contains(field), "{field}");
        }
        internal.stop().await;
    })
    .await;
}
