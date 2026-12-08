//! The `keep` call over the internal listener (`INTERFACE.md` section 3.3): an upload goes into
//! the store under its content key, by a hard link, and one project's original is copied into
//! another's.
//!
//! The tests share one store folder, so each takes its own project keys and its own bytes.

use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;

use axum::body::Body;
use http::StatusCode;
use op_storage::hash::Sha256Stream;
use op_storage::keys::{ContentHash, ProjectId, StorageKey};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::support::{
    Front, bounded, request, send, settings, shared_folders, start_both, start_stub,
};

fn store() -> PathBuf {
    shared_folders().0.clone()
}

/// Bytes no earlier run of the tests has stored: the store folder outlives a run.
fn bytes_of(seed: u8, len: usize) -> Vec<u8> {
    let mut data: Vec<u8> = Uuid::new_v4().as_bytes().to_vec();
    data.extend((0..len).map(|i| seed.wrapping_add((i % 251) as u8)));
    data
}

fn sha(data: &[u8]) -> ContentHash {
    let mut stream = Sha256Stream::new();
    stream.update(data);
    stream.finish()
}

/// Write `data` as the landing file `landing/<project>/<sha256>.<upload>.<index>`; its key.
fn land(project: i64, data: &[u8], upload: u128, index: u32) -> String {
    let key = StorageKey::landing(
        ProjectId(project),
        &sha(data),
        Uuid::from_u128(upload),
        index,
    );
    let path = store().join(key.as_str());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, data).unwrap();
    key.as_str().to_owned()
}

fn original_key(project: i64, data: &[u8]) -> String {
    StorageKey::original(ProjectId(project), &sha(data))
        .as_str()
        .to_owned()
}

/// Put `data` under the original key of `project` without going through the call.
fn place_original(project: i64, data: &[u8]) -> String {
    let key = original_key(project, data);
    let path = store().join(&key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, data).unwrap();
    key
}

async fn front() -> Front {
    let (stub, _control) = start_stub().await;
    let (public, internal) = start_both(settings(stub, &[])).await;
    public.stop().await;
    internal
}

async fn keep(internal: &Front, project: i64, keys: &[&str]) -> Vec<Value> {
    let answer = send(
        request(internal, "POST", "/internal/photo-path/v1/keep")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"project_key": project, "keys": keys}).to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(answer.status, StatusCode::OK, "{:?}", answer.body);
    let results = answer.json()["results"].as_array().unwrap().clone();
    assert_eq!(results.len(), keys.len());
    results
}

fn error_kind(entry: &Value) -> &str {
    entry["error"]["kind"].as_str().unwrap_or("")
}

#[tokio::test]
async fn a_new_upload_is_linked_under_its_content_key_and_the_landing_name_is_gone() {
    bounded("keep_new_upload", async {
        let internal = front().await;
        let data = bytes_of(1, 40_000);
        let landed = land(9101, &data, 1, 0);
        let landing_path = store().join(&landed);
        let inode = std::fs::metadata(&landing_path).unwrap().ino();

        let results = keep(&internal, 9101, &[&landed]).await;

        let key = original_key(9101, &data);
        assert_eq!(
            results[0],
            json!({"from": landed, "key": key, "size": data.len(), "created": true})
        );
        let kept = store().join(&key);
        assert_eq!(std::fs::read(&kept).unwrap(), data);
        assert_eq!(std::fs::metadata(&kept).unwrap().ino(), inode, "a copy");
        assert!(!landing_path.exists(), "the landing name stays");
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn the_same_bytes_again_give_one_object_and_the_landing_file_goes() {
    bounded("keep_same_bytes", async {
        let internal = front().await;
        let data = bytes_of(2, 30_000);
        let (first, second) = (land(9102, &data, 1, 0), land(9102, &data, 2, 0));

        let one = keep(&internal, 9102, &[&first]).await;
        let two = keep(&internal, 9102, &[&second]).await;

        assert_eq!(one[0]["created"], true);
        assert_eq!(two[0]["created"], false, "{}", two[0]);
        assert_eq!(two[0]["key"], one[0]["key"]);
        assert!(
            !store().join(&second).exists(),
            "the second landing file stays"
        );
        let kept = store().join(original_key(9102, &data));
        assert_eq!(
            std::fs::metadata(&kept).unwrap().nlink(),
            1,
            "a second object"
        );
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_repeated_call_whose_landing_file_is_gone_answers_from_the_object() {
    bounded("keep_repeat", async {
        let internal = front().await;
        let data = bytes_of(3, 20_000);
        let landed = land(9103, &data, 1, 0);
        let first = keep(&internal, 9103, &[&landed]).await;

        let again = keep(&internal, 9103, &[&landed]).await;

        assert_eq!(
            again[0],
            json!({"from": landed, "key": first[0]["key"], "size": data.len(), "created": false})
        );
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_landing_file_that_is_gone_with_no_object_is_not_found() {
    bounded("keep_gone", async {
        let internal = front().await;
        let data = bytes_of(4, 10_000);
        let landed = land(9104, &data, 1, 0);
        std::fs::remove_file(store().join(&landed)).unwrap();

        let results = keep(&internal, 9104, &[&landed]).await;

        assert_eq!(error_kind(&results[0]), "not_found", "{}", results[0]);
        assert_eq!(results[0]["from"], landed.as_str());
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn another_projects_landing_key_is_not_allowed_and_a_different_size_under_the_key_is_a_conflict()
 {
    bounded("keep_refusals", async {
        let internal = front().await;
        let data = bytes_of(5, 12_000);
        let others = land(9106, &data, 1, 0);
        let results = keep(&internal, 9105, &[&others]).await;
        assert_eq!(error_kind(&results[0]), "not_allowed", "{}", results[0]);
        assert!(store().join(&others).exists(), "a refused file was touched");

        let landed = land(9105, &data, 2, 0);
        let key = original_key(9105, &data);
        let path = store().join(&key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not the same size").unwrap();
        let results = keep(&internal, 9105, &[&landed]).await;
        assert_eq!(error_kind(&results[0]), "conflict", "{}", results[0]);
        assert_eq!(std::fs::read(&path).unwrap(), b"not the same size");
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_key_that_is_not_a_landing_name_is_a_bad_key_entry_in_place() {
    bounded("keep_bad_keys", async {
        let internal = front().await;
        let data = bytes_of(6, 1_000);
        let hash = sha(&data).to_string();
        let upload = Uuid::from_u128(0xabc);
        let bad = [
            format!("landing/9107/{}.{upload}.0", &hash[..63]),
            format!("landing/9107/{}.{upload}.0", hash.to_uppercase()),
            format!("landing/9107/{}.{upload}.0", hash.replace(&hash[..1], "g")),
            format!("landing/9107/{hash}.not-a-uuid.0"),
            format!(
                "landing/9107/{hash}.{}.0",
                upload.to_string().to_uppercase()
            ),
            format!("landing/9107/{hash}.{}.0", upload.simple()),
            format!("landing/9107/{hash}.{upload}"),
            format!("landing/9107/{hash}.{upload}.x"),
            format!("landing/9107/{hash}.{upload}.+1"),
            format!("landing/9107/{hash}.{upload}.01"),
            format!("landing/9107/{hash}.{upload}.0.0"),
            format!("landing/09107/{hash}.{upload}.0"),
            format!("landing/{hash}.{upload}.0"),
            format!("landing/9107/sub/{hash}.{upload}.0"),
            "source/trip/IMG_1.jpg".to_owned(),
            "nowhere/x".to_owned(),
            format!("projects/9107/derived/crops/{hash}/a.jpg"),
        ];
        let keys: Vec<&str> = bad.iter().map(String::as_str).collect();

        let results = keep(&internal, 9107, &keys).await;

        for (key, entry) in keys.iter().zip(&results) {
            assert_eq!(error_kind(entry), "bad_key", "{key}: {entry}");
            assert_eq!(entry["from"], *key);
        }
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn another_projects_original_is_linked_under_the_target_key_and_a_repeat_is_not_created() {
    bounded("keep_copy", async {
        let internal = front().await;
        let data = bytes_of(8, 25_000);
        let from = place_original(9201, &data);

        let first = keep(&internal, 9202, &[&from]).await;

        let to = original_key(9202, &data);
        assert_eq!(
            first[0],
            json!({"from": from, "key": to, "size": data.len(), "created": true})
        );
        let (source, target) = (store().join(&from), store().join(&to));
        assert_eq!(std::fs::read(&target).unwrap(), data);
        assert_eq!(
            std::fs::metadata(&source).unwrap().ino(),
            std::fs::metadata(&target).unwrap().ino(),
            "a copy on a local store"
        );
        assert!(source.exists(), "the source project lost its original");

        let again = keep(&internal, 9202, &[&from]).await;
        assert_eq!(again[0]["created"], false, "{}", again[0]);
        assert_eq!(again[0]["key"], to.as_str());
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_projects_own_original_is_not_allowed_and_a_missing_source_is_not_found() {
    bounded("keep_copy_refusals", async {
        let internal = front().await;
        let data = bytes_of(9, 5_000);
        let own = place_original(9203, &data);
        let missing = original_key(9204, &bytes_of(10, 5_000));

        let results = keep(&internal, 9203, &[&own, &missing]).await;

        assert_eq!(error_kind(&results[0]), "not_allowed", "{}", results[0]);
        assert_eq!(error_kind(&results[1]), "not_found", "{}", results[1]);
        assert_eq!(results[1]["from"], missing.as_str());
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_copy_whose_target_holds_another_size_is_a_conflict() {
    bounded("keep_copy_conflict", async {
        let internal = front().await;
        let data = bytes_of(11, 7_000);
        let from = place_original(9205, &data);
        let target = store().join(original_key(9206, &data));
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(&target, b"short").unwrap();

        let results = keep(&internal, 9206, &[&from]).await;

        assert_eq!(error_kind(&results[0]), "conflict", "{}", results[0]);
        internal.stop().await;
    })
    .await;
}
