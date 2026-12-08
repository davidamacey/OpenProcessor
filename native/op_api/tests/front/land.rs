//! The `land` call (`INTERFACE.md` section 3.4) end to end: a front over a temporary store, the
//! person's bucket an in-memory store that tests can hold, refuse and watch.

use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::body::Body;
use http::StatusCode;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use op_api::photo_path;
use op_api::photo_path::items::MAX_ITEMS;
use op_api::photo_path::land::{LandState, PATH};
use op_api::state::AppState;
use op_media::imohash::hash_reader;
use op_storage::hash::Sha256Stream;
use op_storage::source_objects::SourceObjects;
use serde_json::{Value, json};
use tempfile::TempDir;

use crate::land_store::Bucket;
use crate::support::{
    Answer, Front, bounded, permit, request, send, settings, start_both, start_front_with,
};

const UNUSED_UPSTREAM: &str = "127.0.0.1:9";
const MIB: usize = 1024 * 1024;

struct Fixture {
    front: Front,
    state: AppState,
    bucket: Bucket,
    dir: TempDir,
}

/// A front whose landing folder is its own, allowing `bkt/p/`, reading `bkt` from `bucket`.
async fn serve(extra: &[(&str, &str)]) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().canonicalize().unwrap();
    let store_url = format!("file://{}", store.display());
    let landing = store.join("landing").display().to_string();
    let mut pairs = vec![
        ("OP_STORAGE_URL", store_url.as_str()),
        ("OP_LANDING_ROOT", landing.as_str()),
        ("OP_S3_ALLOWED", "bkt/p/"),
    ];
    pairs.extend_from_slice(extra);
    let settings = settings(UNUSED_UPSTREAM.parse().unwrap(), &pairs);
    let bucket = Bucket::new();
    let mut state = AppState::new(&settings).await.unwrap();
    let sources = SourceObjects::from_stores(
        settings.land.source.clone(),
        [("bkt".to_owned(), bucket.store())],
    );
    state.land = LandState::with_sources(&settings.land, sources);
    let router = photo_path::router(&state);
    Fixture {
        front: start_front_with(settings, Some(router)).await,
        state,
        bucket,
        dir,
    }
}

impl Fixture {
    async fn put(&self, key: &str, bytes: &[u8]) {
        self.bucket
            .inner
            .put(&ObjectPath::from(key), bytes.to_vec().into())
            .await
            .unwrap();
    }

    fn landing(&self) -> std::path::PathBuf {
        self.dir.path().join("landing")
    }

    fn calls(front: &Front, body: &Value) -> http::Request<Body> {
        request(front, "POST", PATH)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    async fn land(&self, project: i64, objects: &Value) -> Answer {
        let body = json!({"project_key": project, "objects": objects});
        send(Self::calls(&self.front, &body)).await
    }
}

fn bytes_of(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(i * 31 % 251).unwrap())
        .collect()
}

fn files_under(dir: &Path) -> Vec<std::path::PathBuf> {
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

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = Sha256Stream::new();
    hash.update(bytes);
    hash.finish().to_string()
}

#[tokio::test]
async fn a_good_object_lands_once_with_the_hashes_of_its_bytes() {
    bounded("a_good_object", async {
        let fx = serve(&[]).await;
        let bytes = bytes_of(300_000);
        fx.put("p/Photo.JPG", &bytes).await;
        let objects = json!([{"bucket": "bkt", "key": "p/Photo.JPG", "etag": "\"stale\"",
                              "version_id": "v1", "size": null}]);
        let answer = fx.land(12, &objects).await;
        assert_eq!(answer.status, StatusCode::OK);
        let entry = &answer.json()["results"][0];
        assert!(entry.get("error").is_none(), "{entry}");
        let landing_key = entry["landing_key"].as_str().unwrap();
        let sha = sha256_hex(&bytes);
        let name = landing_key.strip_prefix("landing/12/").unwrap();
        assert!(
            name.starts_with(&format!("{sha}.")) && name.ends_with(".0"),
            "{name}"
        );
        assert_eq!(entry["sha256"], sha);
        assert_eq!(
            entry["imohash"],
            hash_reader(&mut std::io::Cursor::new(&bytes))
                .unwrap()
                .to_hex()
        );
        assert_eq!(
            (entry["size"].as_u64(), entry["extension"].as_str()),
            (Some(300_000), Some(".jpg"))
        );
        assert_eq!(
            (entry["bucket"].as_str(), entry["key"].as_str()),
            (Some("bkt"), Some("p/Photo.JPG"))
        );
        let landed = files_under(&fx.landing());
        assert_eq!(landed.len(), 1, "{landed:?}");
        assert_eq!(std::fs::read(&landed[0]).unwrap(), bytes);
        assert!(landed[0].ends_with(format!("12/{name}")));
        fx.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_changed_entity_tag_is_no_error_and_the_version_is_asked_for() {
    bounded("a_changed_entity_tag", async {
        let fx = serve(&[]).await;
        fx.put("p/a.png", &bytes_of(1000)).await;
        let objects =
            json!([{"bucket": "bkt", "key": "p/a.png", "etag": "old-tag", "version_id": "v7"}]);
        let entry = fx.land(3, &objects).await.json()["results"][0].clone();
        assert!(entry.get("error").is_none(), "{entry}");
        let etag = entry["etag"].as_str().unwrap();
        assert!(
            !etag.is_empty() && etag != "old-tag" && !etag.contains('"'),
            "{etag}"
        );
        assert_eq!(entry["version_id"], "v7");
        let versions = fx.bucket.probe.versions.lock().unwrap().clone();
        assert!(
            !versions.is_empty() && versions.iter().all(|v| v == "v7"),
            "{versions:?}"
        );
        fx.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn every_failure_has_its_kind_in_its_place_and_leaves_no_file() {
    bounded("every_failure", async {
        let fx = serve(&[("OP_S3_MAX_OBJECT_MB", "1")]).await;
        fx.put("p/ok.jpg", &bytes_of(5000)).await;
        fx.put("p/big.jpg", &bytes_of(2 * MIB)).await;
        fx.put("p/big2.jpg", &bytes_of(2 * MIB)).await;
        fx.put("p/denied.jpg", &bytes_of(10)).await;
        fx.bucket
            .probe
            .denied
            .lock()
            .unwrap()
            .insert("p/denied.jpg".into());
        let objects = json!([
            {"bucket": "bkt", "key": "p/ok.jpg"},
            {"bucket": "bkt", "key": "p/big.jpg"},
            {"bucket": "bkt", "key": "p/big2.jpg", "size": 10},
            {"bucket": "bkt", "key": "p/none.jpg"},
            {"bucket": "other", "key": "p/x.jpg"},
            {"bucket": "bkt", "key": "q/x.jpg"},
            {"bucket": "bkt", "key": "p/denied.jpg"},
            {"bucket": "bkt", "key": "p//x.jpg"},
        ]);
        let answer = fx.land(5, &objects).await;
        assert_eq!(answer.status, StatusCode::OK);
        let results = answer.json()["results"].as_array().unwrap().clone();
        let kinds: Vec<Option<&str>> = results
            .iter()
            .map(|r| r["error"]["kind"].as_str())
            .collect();
        assert_eq!(
            kinds,
            [
                None,
                Some("too_large"),
                Some("too_large"),
                Some("not_found"),
                Some("not_allowed"),
                Some("not_allowed"),
                Some("not_allowed"),
                Some("bad_key")
            ],
            "{results:?}"
        );
        for (entry, object) in results.iter().zip(objects.as_array().unwrap()).skip(1) {
            assert_eq!(entry["bucket"], object["bucket"]);
            assert_eq!(entry["key"], object["key"]);
        }
        assert_eq!(
            files_under(&fx.landing()).len(),
            1,
            "only the good object is landed"
        );
        // ok.jpg and big2.jpg (its request size lied) reached the body; big.jpg was refused by its size alone
        assert_eq!(fx.bucket.probe.bodies.load(Ordering::SeqCst), 2);
        let metrics = fx.state.metrics.render().unwrap();
        assert!(
            metrics.contains("photo_path_calls_total{call=\"land\",outcome=\"item_errors\"} 1"),
            "{metrics}"
        );
        fx.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_second_large_fetch_waits_while_the_first_holds_the_megabytes() {
    bounded("in_flight_bound", async {
        let fx = serve(&[("OP_S3_INFLIGHT_MB", "1")]).await;
        for key in ["p/h1.jpg", "p/h2.jpg"] {
            fx.put(key, &bytes_of(MIB)).await;
            fx.bucket.probe.held.lock().unwrap().insert(key.into());
        }
        let body = json!({"project_key": 8, "objects": [
            {"bucket": "bkt", "key": "p/h1.jpg", "size": MIB},
            {"bucket": "bkt", "key": "p/h2.jpg", "size": MIB}]});
        let call = tokio::spawn(send(Fixture::calls(&fx.front, &body)));
        let probe = &fx.bucket.probe;
        permit(&probe.entered, "the first download to begin").await;
        // The only negative wait of these tests: nothing the front does tells that the second
        // object is waiting, so a bounded quiet period stands for it. The peak below proves it.
        let second =
            tokio::time::timeout(Duration::from_millis(300), probe.entered.acquire()).await;
        assert!(
            second.is_err(),
            "the second download began while the first held the megabyte"
        );
        probe.gate.add_permits(1);
        permit(&probe.entered, "the second download to begin").await;
        probe.gate.add_permits(1);
        let answer = tokio::time::timeout(Duration::from_secs(20), call)
            .await
            .unwrap()
            .unwrap();
        let results = answer.json()["results"].clone();
        assert!(
            results
                .as_array()
                .unwrap()
                .iter()
                .all(|r| r.get("error").is_none()),
            "{results}"
        );
        assert_eq!(probe.peak.load(Ordering::SeqCst), 1);
        fx.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_over_the_limits_is_a_422_counted_as_rejected() {
    bounded("a_call_over_the_limits", async {
        let fx = serve(&[]).await;
        let one = json!({"bucket": "bkt", "key": "p/x.jpg"});
        let many = Value::Array(vec![one; MAX_ITEMS + 1]);
        let answer = fx.land(1, &many).await;
        assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            answer.json()["detail"][0]["loc"],
            json!(["body", "objects"])
        );
        let answer = fx.land(0, &json!([])).await;
        assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            answer.json()["detail"][0]["loc"],
            json!(["body", "project_key"])
        );
        let metrics = fx.state.metrics.render().unwrap();
        assert!(
            metrics.contains("photo_path_calls_total{call=\"land\",outcome=\"rejected\"} 2"),
            "{metrics}"
        );
        let empty = fx.land(1, &json!([])).await;
        assert_eq!(empty.json(), json!({"results": []}));
        fx.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn with_no_allow_list_every_item_is_not_allowed_on_the_built_front() {
    bounded("s3_is_off", async {
        let (public, internal) = start_both(settings(UNUSED_UPSTREAM.parse().unwrap(), &[])).await;
        let body = json!({"project_key": 1, "objects": [
            {"bucket": "bkt", "key": "p/a.jpg"}, {"bucket": "b2", "key": "k.jpg"}]});
        let request = request(&internal, "POST", PATH)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let answer = send(request).await;
        assert_eq!(answer.status, StatusCode::OK);
        for entry in answer.json()["results"].as_array().unwrap() {
            assert_eq!(entry["error"]["kind"], "not_allowed", "{entry}");
            assert!(
                entry["error"]["detail"]
                    .as_str()
                    .unwrap()
                    .contains("OP_S3_ALLOWED")
            );
        }
        public.stop().await;
        internal.stop().await;
    })
    .await;
}
