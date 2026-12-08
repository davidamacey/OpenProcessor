//! The `originals_present` call over the internal listener: a kept original is reported present
//! or gone, one entry per key in input order, and a key that is not an original of the project is
//! an error entry for that key alone.
//!
//! The tests share one store folder, so each takes its own project keys.

use std::path::PathBuf;

use axum::body::Body;
use http::StatusCode;
use serde_json::{Value, json};

use crate::support::{
    Front, bounded, request, send, settings, shared_folders, start_both, start_stub,
};

const HASH_A: &str = "ab00000000000000000000000000000000000000000000000000000000000001";
const HASH_B: &str = "cd00000000000000000000000000000000000000000000000000000000000002";

fn store() -> PathBuf {
    shared_folders().0.clone()
}

fn original(project: i64, hash: &str) -> String {
    format!("projects/{project}/originals/{}/{hash}", &hash[..2])
}

fn place(project: i64, hash: &str) -> String {
    let key = original(project, hash);
    let path = store().join(&key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b"kept").unwrap();
    key
}

async fn front() -> Front {
    let (stub, _control) = start_stub().await;
    let (public, internal) = start_both(settings(stub, &[])).await;
    public.stop().await;
    internal
}

async fn call(internal: &Front, body: Value) -> (StatusCode, Value) {
    let answer = send(
        request(
            internal,
            "POST",
            "/internal/photo-path/v1/originals_present",
        )
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap(),
    )
    .await;
    (answer.status, answer.json())
}

#[tokio::test]
async fn a_kept_original_is_present_and_a_missing_one_is_gone_in_input_order() {
    bounded("present_and_gone", async {
        let internal = front().await;
        let held = place(9401, HASH_A);
        let missing = original(9401, HASH_B);

        let (status, body) = call(
            &internal,
            json!({"project_key": 9401, "keys": [missing, held]}),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["results"],
            json!([
                {"key": missing, "present": false},
                {"key": held, "present": true},
            ])
        );
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn another_projects_key_and_a_non_original_are_error_entries_not_a_failed_call() {
    bounded("present_errors", async {
        let internal = front().await;
        let mine = place(9402, HASH_A);
        let theirs = place(9403, HASH_A);
        let derived = format!("projects/9402/derived/crops/{}/x.jpg", "0".repeat(32));

        let (status, body) = call(
            &internal,
            json!({"project_key": 9402, "keys": [mine, theirs, derived]}),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        let results = body["results"].as_array().unwrap();
        assert_eq!(results[0], json!({"key": mine, "present": true}));
        assert_eq!(results[1]["error"]["kind"], "not_allowed", "{}", results[1]);
        assert!(results[2].get("error").is_some(), "{}", results[2]);
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_of_more_than_the_bound_is_refused_whole() {
    bounded("present_too_many", async {
        let internal = front().await;
        let keys: Vec<String> = (0..513)
            .map(|i| original(9404, &format!("{i:064x}")))
            .collect();

        let (status, _) = call(&internal, json!({"project_key": 9404, "keys": keys})).await;

        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        internal.stop().await;
    })
    .await;
}
