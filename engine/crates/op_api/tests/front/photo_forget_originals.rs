//! The `forget_originals` call over the internal listener (`INTERFACE.md` section 3.6): kept
//! originals are removed by key or all of a project's at once, and a call that breaks a rule is
//! refused whole.
//!
//! The tests share one store folder, so each takes its own project keys.

use std::path::PathBuf;

use axum::body::Body;
use http::StatusCode;
use serde_json::{Value, json};

use crate::support::{
    Answer, Front, bounded, get_path, request, send, settings, shared_folders, start_both,
    start_stub,
};

const HASH_A: &str = "ab00000000000000000000000000000000000000000000000000000000000001";
const HASH_B: &str = "cd00000000000000000000000000000000000000000000000000000000000002";

fn store() -> PathBuf {
    shared_folders().0.clone()
}

fn original(project: i64, hash: &str) -> String {
    format!("projects/{project}/originals/{}/{hash}", &hash[..2])
}

/// Put a file under the original key of `project`; its key.
fn place(project: i64, hash: &str) -> String {
    let key = original(project, hash);
    let path = store().join(&key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b"kept").unwrap();
    key
}

fn exists(key: &str) -> bool {
    store().join(key).exists()
}

async fn front() -> Front {
    let (stub, _control) = start_stub().await;
    let (public, internal) = start_both(settings(stub, &[])).await;
    public.stop().await;
    internal
}

async fn call(internal: &Front, body: Value) -> Answer {
    send(
        request(internal, "POST", "/internal/photo-path/v1/forget_originals")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

#[tokio::test]
async fn keys_remove_those_objects_and_leave_the_others_and_twice_is_fine() {
    bounded("forget_keys", async {
        let internal = front().await;
        let (gone, kept) = (place(9301, HASH_A), place(9301, HASH_B));

        let first = call(&internal, json!({"project_key": 9301, "keys": [gone]})).await;
        let again = call(&internal, json!({"project_key": 9301, "keys": [gone]})).await;

        assert_eq!(
            (first.status, first.json()),
            (StatusCode::OK, json!({"deleted": 1}))
        );
        assert_eq!(
            (again.status, again.json()),
            (StatusCode::OK, json!({"deleted": 1}))
        );
        assert!(!exists(&gone) && exists(&kept));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn all_removes_the_projects_originals_and_leaves_another_projects() {
    bounded("forget_all", async {
        let internal = front().await;
        let (one, two) = (place(9302, HASH_A), place(9302, HASH_B));
        let other = place(9303, HASH_A);

        let first = call(&internal, json!({"project_key": 9302, "all": true})).await;
        let again = call(&internal, json!({"project_key": 9302, "all": true})).await;

        assert_eq!(first.json(), json!({"deleted": 2}));
        assert_eq!(
            (again.status, again.json()),
            (StatusCode::OK, json!({"deleted": 0}))
        );
        assert!(!exists(&one) && !exists(&two) && exists(&other));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_project_with_no_originals_answers_zero() {
    bounded("forget_all_empty", async {
        let internal = front().await;
        let answer = call(&internal, json!({"project_key": 9304, "all": true})).await;
        assert_eq!(
            (answer.status, answer.json()),
            (StatusCode::OK, json!({"deleted": 0}))
        );
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_that_breaks_a_rule_is_refused_whole_and_removes_nothing() {
    bounded("forget_refused", async {
        let internal = front().await;
        let mine = place(9305, HASH_A);
        let theirs = place(9306, HASH_A);
        let derived = format!("projects/9305/derived/crops/{}/x.jpg", "0".repeat(32));
        let too_many: Vec<String> = (0..513)
            .map(|i| original(9305, &format!("{i:064x}")))
            .collect();
        let bodies = [
            (
                "another project's key",
                json!({"project_key": 9305, "keys": [mine, theirs]}),
            ),
            (
                "a derived key",
                json!({"project_key": 9305, "keys": [mine, derived]}),
            ),
            ("513 keys", json!({"project_key": 9305, "keys": too_many})),
            (
                "keys with all",
                json!({"project_key": 9305, "keys": [mine], "all": true}),
            ),
            ("all false", json!({"project_key": 9305, "all": false})),
            ("neither", json!({"project_key": 9305})),
        ];
        for (what, body) in bodies {
            let answer = call(&internal, body).await;
            assert_eq!(
                answer.status,
                StatusCode::UNPROCESSABLE_ENTITY,
                "{what}: {:?}",
                answer.body
            );
        }
        assert!(
            exists(&mine) && exists(&theirs),
            "a refused call removed something"
        );
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_store_that_cannot_remove_a_key_is_a_503_counted_as_unavailable_not_as_item_errors() {
    bounded("forget_store_failure", async {
        let (stub, _control) = start_stub().await;
        let (public, internal) = start_both(settings(stub, &[])).await;
        // a folder under the key's name cannot be unlinked, whoever runs the test
        let key = original(9307, HASH_A);
        std::fs::create_dir_all(store().join(&key)).unwrap();

        let answer = call(&internal, json!({"project_key": 9307, "keys": [key]})).await;

        assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(answer.headers.contains_key("retry-after"));
        assert_eq!(answer.json()["detail"]["error"], "store_failed");
        let metrics =
            String::from_utf8(get_path(&internal, "/metrics/front").await.body.to_vec()).unwrap();
        let counted = "photo_path_calls_total{call=\"forget_originals\",outcome=\"unavailable\"} 1";
        assert!(metrics.contains(counted), "{metrics}");
        assert!(
            !metrics.contains("call=\"forget_originals\",outcome=\"item_errors\""),
            "{metrics}"
        );
        public.stop().await;
        internal.stop().await;
    })
    .await;
}
