//! The `land` call on the store's own bucket: an object under `incoming/` (a direct upload waiting
//! for its ingest) is fetched without the `OP_S3_ALLOWED` list, any other key of that bucket is
//! refused, and a person's source bucket keeps its old rules.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use axum::body::Body;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use op_api::photo_path;
use op_api::photo_path::land::{LandState, PATH};
use op_api::state::AppState;
use op_storage::durable::{Backend, Durable};
use op_storage::hash::Sha256Stream;
use op_storage::source_objects::SourceObjects;
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::land_store::Bucket;
use crate::support::{Answer, Front, bounded, request, send, settings, start_front_with};

const UNUSED_UPSTREAM: &str = "127.0.0.1:9";
const OWN: &str = "own-bucket";
const UPLOAD: &str = "0123456789abcdef0123456789abcdef";
const MIB: usize = 1024 * 1024;

struct Fixture {
    front: Front,
    own: Bucket,
    source: Bucket,
    dir: TempDir,
}

/// A front over a local folder whose durable store is replaced by the in-memory bucket `OWN`, with
/// the person's bucket `bkt` (allowed under `p/`) beside it.
async fn serve(extra: &[(&str, &str)]) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().canonicalize().unwrap();
    let store_url = format!("file://{}", store.display());
    let landing = store.join("landing").display().to_string();
    let mut pairs = vec![
        ("OP_STORAGE_URL", store_url.as_str()),
        ("OP_LANDING_ROOT", landing.as_str()),
    ];
    pairs.extend_from_slice(extra);
    let settings = settings(UNUSED_UPSTREAM.parse().unwrap(), &pairs);
    let (own, source) = (Bucket::new(), Bucket::new());
    let mut state = AppState::new(&settings).await.unwrap();
    state.durable =
        Durable::from_store_named(own.store(), Backend::Streamed, true, Some(OWN.to_owned()));
    let sources = SourceObjects::from_stores(
        settings.land.source.clone(),
        [("bkt".to_owned(), source.store())],
    );
    state.land = LandState::with_sources(&settings.land, sources);
    let router = photo_path::router(&state);
    Fixture {
        front: start_front_with(settings, Some(router)).await,
        own,
        source,
        dir,
    }
}

impl Fixture {
    async fn put(bucket: &Bucket, key: &str, bytes: &[u8]) {
        bucket
            .inner
            .put(&ObjectPath::from(key), bytes.to_vec().into())
            .await
            .unwrap();
    }

    fn landing(&self) -> PathBuf {
        self.dir.path().join("landing")
    }

    async fn land(&self, objects: &Value) -> Answer {
        let body = json!({"project_key": 12, "objects": objects});
        send(
            request(&self.front, "POST", PATH)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
    }

    /// The answers of a 200 call, one per object.
    async fn results(&self, objects: &Value) -> Vec<Value> {
        let answer = self.land(objects).await;
        assert_eq!(answer.status, http::StatusCode::OK, "{:?}", answer.body);
        answer.json()["results"].as_array().unwrap().clone()
    }
}

fn bytes_of(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(i * 31 % 251).unwrap())
        .collect()
}

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return found;
    };
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files_under(&path));
        } else {
            found.push(path);
        }
    }
    found
}

fn folders_under(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|entries| entries.map(|e| e.unwrap().path()).collect())
        .unwrap_or_default()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = Sha256Stream::new();
    hash.update(bytes);
    hash.finish().to_string()
}

fn incoming(name: &str) -> String {
    format!("incoming/someone/{UPLOAD}/{name}")
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

#[tokio::test]
async fn an_incoming_object_of_the_stores_bucket_lands_without_the_allow_list() {
    bounded("land_incoming_good", async {
        let fx = serve(&[]).await;
        let (jpg, bare) = (bytes_of(300_000), bytes_of(1_000));
        Fixture::put(&fx.own, &incoming("0.jpg"), &jpg).await;
        Fixture::put(&fx.own, &incoming("1"), &bare).await;
        let objects = json!([
            {"bucket": OWN, "key": incoming("0.jpg")},
            {"bucket": OWN, "key": incoming("1")},
        ]);
        let got = fx.results(&objects).await;
        for (entry, bytes, extension) in [(&got[0], &jpg, ".jpg"), (&got[1], &bare, "")] {
            assert!(entry.get("error").is_none(), "{entry}");
            let sha = sha256_hex(bytes);
            assert_eq!(entry["sha256"], sha);
            assert_eq!(entry["extension"], extension);
            assert_eq!(entry["size"], bytes.len());
            let landing_key = entry["landing_key"].as_str().unwrap();
            let name = landing_key.strip_prefix("landing/12/").unwrap();
            assert!(name.starts_with(&format!("{sha}.")), "{name}");
            assert_eq!(
                &std::fs::read(fx.landing().join("12").join(name)).unwrap(),
                bytes
            );
        }
        assert_eq!(files_under(&fx.landing()).len(), 2);
        assert_eq!(
            folders_under(&fx.landing()),
            [fx.landing().join("12")],
            "no folder of the fetch is left beside the project's"
        );
    })
    .await;
}

#[tokio::test]
async fn another_key_of_the_stores_bucket_is_not_allowed_and_nothing_is_downloaded() {
    bounded("land_incoming_other_keys", async {
        let fx = serve(&[]).await;
        let sha = "ab".repeat(32);
        let kept = format!("projects/12/originals/ab/{sha}");
        let malformed = format!("incoming/someone/{UPLOAD}/0.JPG");
        for key in [&kept, &malformed, &"incoming/someone/x/0.jpg".to_owned()] {
            Fixture::put(&fx.own, key, b"x").await;
        }
        let objects = json!([
            {"bucket": OWN, "key": kept},
            {"bucket": OWN, "key": malformed},
            {"bucket": OWN, "key": "incoming/someone/x/0.jpg"},
        ]);
        for entry in fx.results(&objects).await {
            assert_eq!(kind(&entry), "not_allowed", "{entry}");
        }
        assert_eq!(fx.own.probe.bodies.load(Ordering::SeqCst), 0);
        assert!(files_under(&fx.landing()).is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_missing_incoming_object_is_not_found() {
    bounded("land_incoming_missing", async {
        let fx = serve(&[]).await;
        let got = fx
            .results(&json!([{"bucket": OWN, "key": incoming("0.jpg")}]))
            .await;
        assert_eq!(kind(&got[0]), "not_found", "{}", got[0]);
    })
    .await;
}

#[tokio::test]
async fn an_incoming_object_over_the_size_limit_is_refused_before_any_byte_is_downloaded() {
    bounded("land_incoming_oversize", async {
        let fx = serve(&[("OP_S3_MAX_OBJECT_MB", "1")]).await;
        Fixture::put(&fx.own, &incoming("0.jpg"), &bytes_of(MIB + 1)).await;
        Fixture::put(&fx.own, &incoming("1.jpg"), &bytes_of(MIB)).await;
        let objects = json!([
            {"bucket": OWN, "key": incoming("0.jpg")},
            {"bucket": OWN, "key": incoming("1.jpg"), "size": MIB + 1},
            {"bucket": OWN, "key": incoming("2.jpg")},
        ]);
        let got = fx.results(&objects).await;
        assert_eq!(kind(&got[0]), "too_large", "{}", got[0]);
        assert_eq!(kind(&got[1]), "too_large", "{}", got[1]);
        assert_eq!(kind(&got[2]), "not_found", "{}", got[2]);
        assert_eq!(fx.own.probe.bodies.load(Ordering::SeqCst), 0);
        assert!(files_under(&fx.landing()).is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_source_bucket_keeps_its_allow_list_and_its_own_fetch() {
    bounded("land_incoming_source_unchanged", async {
        let fx = serve(&[("OP_S3_ALLOWED", "bkt/p/")]).await;
        let bytes = bytes_of(5_000);
        Fixture::put(&fx.source, "p/a.jpg", &bytes).await;
        Fixture::put(&fx.source, &incoming("0.jpg"), &bytes).await;
        let objects = json!([
            {"bucket": "bkt", "key": "p/a.jpg"},
            {"bucket": "bkt", "key": incoming("0.jpg")},
        ]);
        let got = fx.results(&objects).await;
        assert!(got[0].get("error").is_none(), "{}", got[0]);
        assert_eq!(got[0]["sha256"], sha256_hex(&bytes));
        assert_eq!(kind(&got[1]), "not_allowed", "{}", got[1]);
        assert_eq!(fx.own.probe.bodies.load(Ordering::SeqCst), 0);
    })
    .await;
}
