//! The internal photo-path calls over a store that is a bucket (`OP_STORAGE_URL=s3://...`),
//! the bucket an in-memory object store: `keep` and `forget_originals` run the handlers of a
//! local store unchanged, and every call that reads a file by key reads a stored original too.

#![expect(
    clippy::large_futures,
    reason = "a test drives a whole router and store in one future, awaited once on the test thread"
)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use futures_util::TryStreamExt;
use http::StatusCode;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use op_api::photo_path;
use op_api::state::AppState;
use op_storage::derived::Derived;
use op_storage::durable::{Backend, Durable};
use op_storage::hash::Sha256Stream;
use serde_json::{Value, json};

use crate::photo_fingerprint::{Store, results};
use crate::support::{Answer, Front, bounded, request, send, start_front_with};

mod files;

const PROJECT: i64 = 12;
const OTHER_PROJECT: i64 = 13;

/// A front over a local landing folder whose durable store is `bucket`.
struct Bucketed {
    front: Front,
    state: AppState,
    bucket: Arc<InMemory>,
    store: Store,
}

impl Bucketed {
    async fn new() -> Self {
        Self::with(|durable, _| durable).await
    }

    /// [`Bucketed::new`] for a store that moved into the bucket from the local folder.
    async fn moved() -> Self {
        Self::with(|durable, folder| durable.with_former(folder).unwrap()).await
    }

    async fn with(shape: impl FnOnce(Durable, PathBuf) -> Durable) -> Self {
        let store = Store::new(&[]);
        let mut state = AppState::new(&store.settings).await.unwrap();
        let bucket = Arc::new(InMemory::new());
        let durable = Durable::from_store_named(
            Arc::clone(&bucket) as Arc<dyn ObjectStore>,
            Backend::Streamed,
            true,
            Some("test-bucket".to_owned()),
        );
        let folder = store.settings.roots.landing.parent().unwrap().to_path_buf();
        let durable = shape(durable, folder);
        state.derived = Arc::new(Derived::new(durable.clone(), None));
        state.durable = durable;
        let front =
            start_front_with(store.settings.clone(), Some(photo_path::router(&state))).await;
        Self {
            front,
            state,
            bucket,
            store,
        }
    }

    async fn post(&self, call: &str, body: Value) -> Answer {
        send(
            request(
                &self.front,
                "POST",
                &format!("/internal/photo-path/v1/{call}"),
            )
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
        )
        .await
    }

    async fn keep(&self, project: i64, keys: &[&str]) -> Vec<Value> {
        let answer = self
            .post("keep", json!({"project_key": project, "keys": keys}))
            .await;
        results(&answer)
    }

    /// Put `data` in the bucket under the original key of `project`; its key.
    async fn place(&self, project: i64, data: &[u8]) -> String {
        let key = original_key(project, &sha_hex(data));
        self.put(&key, data).await;
        key
    }

    async fn put(&self, key: &str, data: &[u8]) {
        self.bucket
            .put(&ObjectPath::from(key), data.to_vec().into())
            .await
            .unwrap();
    }

    async fn stored(&self, key: &str) -> Option<Vec<u8>> {
        match self.bucket.get(&ObjectPath::from(key)).await {
            Ok(got) => Some(got.bytes().await.unwrap().to_vec()),
            Err(object_store::Error::NotFound { .. }) => None,
            Err(e) => panic!("{e}"),
        }
    }

    async fn object_count(&self) -> usize {
        self.bucket
            .list(None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len()
    }

    /// Put a file in the local folder at `rel`; its path.
    fn on_disk(&self, rel: &str) -> PathBuf {
        let folder = self.store.settings.roots.landing.parent().unwrap();
        let path = folder.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"a photo").unwrap();
        path
    }

    /// Where the landing key's file stands on disk.
    fn landing_file(&self, key: &str) -> PathBuf {
        self.store
            .settings
            .roots
            .landing
            .join(key.strip_prefix("landing/").unwrap())
    }

    async fn stop(self) {
        self.front.stop().await;
    }
}

fn sha_hex(data: &[u8]) -> String {
    let mut stream = Sha256Stream::new();
    stream.update(data);
    stream.finish().to_string()
}

fn original_key(project: i64, sha: &str) -> String {
    format!("projects/{project}/originals/{}/{sha}", &sha[..2])
}

/// Bytes no other test of this file shares, so a test never sees another's objects.
fn bytes_of(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

/// A landed file `landing/12/<sha256>.<upload>.<index>`; its key.
fn land(bucketed: &Bucketed, data: &[u8], upload: u128) -> String {
    let name = format!("{}.{}.0", sha_hex(data), uuid::Uuid::from_u128(upload));
    bucketed.store.landing(&name, data)
}

fn error_kind(entry: &Value) -> &str {
    entry["error"]["kind"].as_str().unwrap_or("")
}

#[tokio::test]
async fn link_originals_on_a_bucket_removes_nothing_and_refuses_to_link() {
    bounded("bucket_link_originals", async {
        let b = Bucketed::new().await;
        let key = b.place(PROJECT, &bytes_of(9, 1_000)).await;

        let removed = b
            .post(
                "link_originals",
                json!({"project_key": PROJECT, "slug": "cars", "remove": ["2024/a.jpg", "b.jpg"]}),
            )
            .await;
        assert_eq!(
            results(&removed),
            vec![
                json!({"path": "2024/a.jpg", "removed": false}),
                json!({"path": "b.jpg", "removed": false}),
            ]
        );
        assert_eq!(b.object_count().await, 1, "no object is touched");

        let linked = b
            .post(
                "link_originals",
                json!({"project_key": PROJECT, "slug": "cars",
                       "links": [{"key": key, "path": "a.jpg"}]}),
            )
            .await;
        assert_eq!(linked.status, StatusCode::CONFLICT);
        assert!(
            String::from_utf8_lossy(&linked.body).contains("store_not_local"),
            "the refusal names itself"
        );
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn keep_stores_a_new_photo_in_the_bucket_and_the_landing_file_goes() {
    bounded("bucket_keep_new", async {
        let b = Bucketed::new().await;
        let data = bytes_of(1, 40_000);
        let landed = land(&b, &data, 1);

        let got = b.keep(PROJECT, &[&landed]).await;

        let key = original_key(PROJECT, &sha_hex(&data));
        assert_eq!(
            got[0],
            json!({"from": landed, "key": key, "size": data.len(), "created": true})
        );
        assert_eq!(b.stored(&key).await.as_deref(), Some(data.as_slice()));
        assert!(!b.landing_file(&landed).exists(), "the landing file stays");
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn keep_of_the_same_photo_again_stores_one_object() {
    bounded("bucket_keep_same", async {
        let b = Bucketed::new().await;
        let data = bytes_of(2, 30_000);
        let (first, second) = (land(&b, &data, 1), land(&b, &data, 2));

        let one = b.keep(PROJECT, &[&first]).await;
        let two = b.keep(PROJECT, &[&second]).await;

        assert_eq!(one[0]["created"], true);
        assert_eq!(two[0]["created"], false, "{}", two[0]);
        assert_eq!(two[0]["key"], one[0]["key"]);
        assert_eq!(b.object_count().await, 1);
        assert!(!b.landing_file(&second).exists());
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn keep_repeated_with_the_landing_file_gone_answers_from_the_object() {
    bounded("bucket_keep_repeat", async {
        let b = Bucketed::new().await;
        let data = bytes_of(3, 20_000);
        let landed = land(&b, &data, 1);
        let first = b.keep(PROJECT, &[&landed]).await;

        let again = b.keep(PROJECT, &[&landed]).await;

        assert_eq!(
            again[0],
            json!({"from": landed, "key": first[0]["key"], "size": data.len(), "created": false})
        );
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn keep_with_the_landing_file_gone_and_no_object_is_not_found() {
    bounded("bucket_keep_gone", async {
        let b = Bucketed::new().await;
        let landed = land(&b, &bytes_of(4, 10_000), 1);
        fs::remove_file(b.landing_file(&landed)).unwrap();

        let got = b.keep(PROJECT, &[&landed]).await;

        assert_eq!(error_kind(&got[0]), "not_found", "{}", got[0]);
        assert_eq!(b.object_count().await, 0);
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn keep_of_another_projects_original_is_a_second_object_under_the_target_key() {
    bounded("bucket_keep_copy", async {
        let b = Bucketed::new().await;
        let data = bytes_of(5, 25_000);
        let from = b.place(OTHER_PROJECT, &data).await;

        let first = b.keep(PROJECT, &[&from]).await;
        let again = b.keep(PROJECT, &[&from]).await;

        let to = original_key(PROJECT, &sha_hex(&data));
        assert_eq!(
            first[0],
            json!({"from": from, "key": to, "size": data.len(), "created": true})
        );
        assert_eq!(again[0]["created"], false, "{}", again[0]);
        assert_eq!(b.stored(&to).await.as_deref(), Some(data.as_slice()));
        assert_eq!(b.stored(&from).await.as_deref(), Some(data.as_slice()));
        assert_eq!(b.object_count().await, 2);
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn forget_originals_by_keys_removes_those_objects_and_leaves_the_others() {
    bounded("bucket_forget_keys", async {
        let b = Bucketed::new().await;
        let (gone, kept) = (
            b.place(PROJECT, &bytes_of(6, 1_000)).await,
            b.place(PROJECT, &bytes_of(7, 1_000)).await,
        );

        let answer = b
            .post(
                "forget_originals",
                json!({"project_key": PROJECT, "keys": [gone]}),
            )
            .await;

        assert_eq!(
            (answer.status, answer.json()),
            (StatusCode::OK, json!({"deleted": 1}))
        );
        assert!(b.stored(&gone).await.is_none());
        assert!(b.stored(&kept).await.is_some());
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn forget_originals_all_removes_the_projects_originals_and_leaves_another_projects() {
    bounded("bucket_forget_all", async {
        let b = Bucketed::new().await;
        let (one, two) = (
            b.place(PROJECT, &bytes_of(8, 1_000)).await,
            b.place(PROJECT, &bytes_of(9, 1_000)).await,
        );
        let other = b.place(OTHER_PROJECT, &bytes_of(8, 1_000)).await;

        let answer = b
            .post(
                "forget_originals",
                json!({"project_key": PROJECT, "all": true}),
            )
            .await;

        assert_eq!(answer.json(), json!({"deleted": 2}));
        assert!(b.stored(&one).await.is_none() && b.stored(&two).await.is_none());
        assert!(b.stored(&other).await.is_some());
        b.stop().await;
    })
    .await;
}

#[tokio::test]
async fn an_erase_after_the_move_to_a_bucket_empties_the_old_folder_too() {
    bounded("bucket_moved_erase", async {
        const PROJECT: i64 = 9_712;
        let image = "aa000000000000000000000000000001";
        let other = "bb000000000000000000000000000002";
        let b = Bucketed::moved().await;
        let key = b.place(PROJECT, &bytes_of(77, 900)).await;
        let derived = format!("projects/{PROJECT}/derived");
        let mut gone = vec![
            b.on_disk(&key),
            b.on_disk("readable/moved-erase/2024/a.jpg"),
        ];
        for kind in ["crops", "thumbs", "video", "exports/outbound"] {
            gone.push(b.on_disk(&format!("{derived}/{kind}/{image}/x.jpg")));
        }
        let kept = b.on_disk(&format!("{derived}/video/{other}/x.jpg"));

        for (call, body) in [
            (
                "forget_originals",
                json!({"project_key": PROJECT, "keys": [key]}),
            ),
            (
                "forget_derived",
                json!({"project_key": PROJECT, "image_ids": [image]}),
            ),
            (
                "link_originals",
                json!({"project_key": PROJECT, "slug": "moved-erase", "remove": ["2024/a.jpg"]}),
            ),
        ] {
            assert_eq!(b.post(call, body).await.status, StatusCode::OK, "{call}");
        }

        assert_eq!(b.stored(&key).await, None);
        let left: Vec<_> = gone.iter().filter(|p| p.exists()).collect();
        assert!(left.is_empty(), "{left:?}");
        assert!(kept.exists(), "another photo's file stays");
        b.stop().await;
    })
    .await;
}
