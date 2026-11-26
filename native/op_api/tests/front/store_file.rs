//! The front sends the stored file an answer of the Python API names with `x-op-store-key`: the
//! bytes come from the store (a bucket stub, and a `file://` store), the headers are Python's, and
//! every other answer passes through as it is.
//!
//! The stub upstream answers `/send/<key>` the way a picture route of the Python API does: `200`,
//! an empty body, its usual headers and the key header.

mod counting;
mod range;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::Path as UrlPath;
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use http::{HeaderMap, StatusCode};
use http_body_util::BodyExt;
use object_store::ObjectStoreExt;
use object_store::path::Path;
use op_api::forward::handler;
use op_api::state::AppState;
use op_storage::cache::DiskCache;
use op_storage::derived::Derived;
use op_storage::durable::{Backend, Durable};
use serde_json::json;
use tokio::net::TcpListener;

use self::counting::Bucket;
use crate::support::{
    Answer, Front, bounded, client, get_path, request, send, settings, start_front_with,
};

/// What Python's picture routes send besides the key.
pub const ETAG: &str = "\"v1\"";

async fn send_key(UrlPath(key): UrlPath<String>, headers: HeaderMap) -> Response {
    if headers
        .get("if-none-match")
        .is_some_and(|value| value == ETAG)
    {
        return StatusCode::NOT_MODIFIED.into_response();
    }
    let mut response = Response::new(Body::empty());
    let out = response.headers_mut();
    out.insert("x-op-store-key", key.parse().unwrap());
    out.insert("content-type", "image/jpeg".parse().unwrap());
    out.insert("cache-control", "private, max-age=60".parse().unwrap());
    out.insert("etag", ETAG.parse().unwrap());
    out.insert(
        "content-disposition",
        "inline; filename=\"a.jpg\"".parse().unwrap(),
    );
    out.insert("content-length", "0".parse().unwrap());
    response
}

async fn plain() -> Response {
    "plain from python".into_response()
}

/// A stub Python API with one picture route and one plain route.
pub async fn upstream() -> std::net::SocketAddr {
    let router = Router::new()
        .route("/send/{*key}", any(send_key))
        .route("/plain", get(plain));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await });
    addr
}

/// A running front over one store: its state, the bucket's probe and the objects.
pub struct Rig {
    pub front: Front,
    pub state: AppState,
    pub bucket: Bucket,
    _cache: tempfile::TempDir,
}

/// A front whose derived files are in a bucket stub (flagged remote, with the disk cache on when
/// `cache`), behind the forwarder only.
pub async fn bucket_rig(cache: bool) -> Rig {
    let bucket = Bucket::new();
    let dir = tempfile::tempdir().unwrap();
    let disk = cache.then(|| {
        DiskCache::new(dir.path(), 1 << 30, std::time::Duration::from_secs(3600)).unwrap()
    });
    let durable =
        Durable::from_store_named(bucket.store(), Backend::Streamed, true, Some("b".into()));
    let settings = settings(upstream().await, &[]);
    let mut state = AppState::new(&settings).await.unwrap();
    state.derived = Arc::new(Derived::new(durable, disk));
    let router = Router::new().fallback(handler).with_state(state.clone());
    let front = start_front_with(settings, Some(router)).await;
    Rig {
        front,
        state,
        bucket,
        _cache: dir,
    }
}

/// A front over the `file://` store the test fronts share.
pub async fn local_rig() -> Rig {
    let settings = settings(upstream().await, &[]);
    let state = AppState::new(&settings).await.unwrap();
    let router = Router::new().fallback(handler).with_state(state.clone());
    let front = start_front_with(settings, Some(router)).await;
    Rig {
        front,
        state,
        bucket: Bucket::new(),
        _cache: tempfile::tempdir().unwrap(),
    }
}

impl Rig {
    /// Put an object into the bucket stub.
    pub async fn put(&self, key: &str, bytes: &[u8]) {
        self.bucket
            .inner
            .put(&Path::from(key), Bytes::copy_from_slice(bytes).into())
            .await
            .unwrap();
    }

    /// Put an object into the store the front reads (a `file://` store for a local rig).
    pub async fn put_local(&self, key: &str, bytes: &[u8]) {
        self.state
            .durable
            .store()
            .put(&Path::from(key), Bytes::copy_from_slice(bytes).into())
            .await
            .unwrap();
    }

    /// GET `/send/<key>`.
    pub async fn get(&self, key: &str) -> Answer {
        get_path(&self.front, &format!("/send/{key}")).await
    }

    /// A request for `/send/<key>` with one more header.
    pub async fn with(&self, method: &str, key: &str, name: &str, value: &str) -> Answer {
        send(
            request(&self.front, method, &format!("/send/{key}"))
                .header(name, value)
                .body(Body::empty())
                .unwrap(),
        )
        .await
    }

    pub fn gets(&self) -> usize {
        self.bucket.probe.gets.load(Ordering::SeqCst)
    }

    pub fn reads(&self) -> usize {
        self.gets() + self.bucket.probe.heads.load(Ordering::SeqCst)
    }
}

/// `n` bytes that tell where they are.
pub fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| u8::try_from(i % 251).unwrap()).collect()
}

pub const THUMB: &str = "projects/7/derived/thumbs/img1/a.jpg";
pub const SIDECAR: &str = "projects/7/derived/sidecars/img1/a.xmp";
pub const EXPORT: &str = "projects/7/derived/exports/run1/all.zip";
pub const VIDEO: &str = "projects/7/derived/video/img2/a.mp4";
pub const HASH: &str = "ab00000000000000000000000000000000000000000000000000000000000000";

pub fn original() -> String {
    format!("projects/7/originals/ab/{HASH}")
}

fn detail(answer: &Answer) -> String {
    answer.json()["detail"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn a_thumbnail_and_a_sidecar_are_sent_from_the_store_with_pythons_headers() {
    bounded("thumb_and_sidecar", async {
        let rig = bucket_rig(false).await;
        rig.put(THUMB, b"jpeg bytes").await;
        rig.put(SIDECAR, b"<x:xmpmeta/>").await;
        for (key, body, kind) in [
            (THUMB, &b"jpeg bytes"[..], "thumbs"),
            (SIDECAR, b"<x:xmpmeta/>", "sidecars"),
        ] {
            let answer = rig.get(key).await;
            assert_eq!(answer.status, StatusCode::OK, "{key}");
            assert_eq!(&answer.body[..], body, "{key}");
            assert!(answer.headers.get("x-op-store-key").is_none());
            assert_eq!(answer.headers["content-length"], body.len().to_string());
            assert_eq!(answer.headers["content-type"], "image/jpeg");
            assert_eq!(answer.headers["cache-control"], "private, max-age=60");
            assert_eq!(answer.headers["etag"], ETAG);
            assert_eq!(
                answer.headers["content-disposition"],
                "inline; filename=\"a.jpg\""
            );
            let text = rig.state.metrics.render().unwrap();
            let line = format!("store_files_sent_total{{kind=\"{kind}\",outcome=\"ok\"}} 1");
            assert!(text.contains(&line), "{line}: {text}");
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_second_send_of_a_small_file_is_served_from_the_cache_after_one_conditional_get() {
    bounded("small_file_cache", async {
        let rig = bucket_rig(true).await;
        rig.put(THUMB, b"jpeg bytes").await;
        let probe = &rig.bucket.probe;
        let first = rig.get(THUMB).await;
        assert_eq!(&first.body[..], b"jpeg bytes");
        assert_eq!(probe.conditional.load(Ordering::SeqCst), 0);
        let second = rig.get(THUMB).await;
        assert_eq!(&second.body[..], b"jpeg bytes");
        assert_eq!(second.headers["content-length"], "10");
        assert_eq!(rig.gets(), 2, "the second send asks the store once");
        assert_eq!(probe.conditional.load(Ordering::SeqCst), 1);
        assert_eq!(
            probe.returned.load(Ordering::SeqCst),
            10,
            "no body came back the second time"
        );
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_large_original_is_streamed_never_held_whole() {
    bounded("original_streamed", async {
        let rig = bucket_rig(false).await;
        let size = 20 << 20;
        let chunk = 1 << 20;
        rig.put(&original(), &pattern(size)).await;
        let probe = &rig.bucket.probe;
        probe.chunk.store(chunk, Ordering::SeqCst);
        probe.hold_after_first.store(true, Ordering::SeqCst);

        let response = client()
            .request(
                request(&rig.front, "GET", &format!("/send/{}", original()))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-length"], size.to_string());
        let mut body = response.into_body();
        let first = tokio::time::timeout(std::time::Duration::from_secs(20), body.frame())
            .await
            .expect("the first chunk did not arrive while the rest was held: the front buffers")
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        assert!(!first.is_empty() && first.len() <= chunk, "{}", first.len());
        assert_eq!(&first[..64], &pattern(64)[..]);
        probe.gate.add_permits(size / chunk);
        let rest = tokio::time::timeout(std::time::Duration::from_secs(20), body.collect())
            .await
            .unwrap()
            .unwrap()
            .to_bytes();
        assert_eq!(first.len() + rest.len(), size);
        let at = first.len();
        assert_eq!(&rest[..64], &pattern(at + 64)[at..]);
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_large_derived_kind_is_streamed_too() {
    bounded("derived_streamed", async {
        let rig = bucket_rig(true).await;
        rig.put(EXPORT, &pattern(3000)).await;
        rig.put(VIDEO, &pattern(4000)).await;
        rig.bucket.probe.chunk.store(1000, Ordering::SeqCst);
        for (key, size, kind) in [(EXPORT, 3000, "exports"), (VIDEO, 4000, "video")] {
            let answer = rig.get(key).await;
            assert_eq!(answer.status, StatusCode::OK, "{key}");
            assert_eq!(&answer.body[..], &pattern(size)[..], "{key}");
            let text = rig.state.metrics.render().unwrap();
            assert!(
                text.contains(&format!(
                    "store_files_sent_total{{kind=\"{kind}\",outcome=\"ok\"}} 1"
                )),
                "{text}"
            );
        }
        assert_eq!(
            rig.bucket.probe.conditional.load(Ordering::SeqCst),
            0,
            "the cache is not used"
        );
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn head_answers_the_length_with_no_body_and_reads_no_bytes() {
    bounded("head", async {
        let rig = bucket_rig(false).await;
        rig.put(THUMB, b"jpeg bytes").await;
        rig.put(EXPORT, &pattern(3000)).await;
        rig.put(&original(), &pattern(5000)).await;
        for (key, size) in [(THUMB, 10), (EXPORT, 3000), (&original(), 5000)] {
            let answer = rig.with("HEAD", key, "x-test", "1").await;
            assert_eq!(answer.status, StatusCode::OK, "{key}");
            assert!(answer.body.is_empty());
            assert_eq!(answer.headers["content-length"], size.to_string(), "{key}");
            assert_eq!(answer.headers["etag"], ETAG);
            assert!(answer.headers.get("x-op-store-key").is_none());
        }
        assert_eq!(rig.gets(), 0);
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_missing_object_is_404_and_a_store_failure_is_503_with_retry_after() {
    bounded("missing_and_failing", async {
        let rig = bucket_rig(false).await;
        for key in [THUMB, EXPORT, &original()] {
            let answer = rig.get(key).await;
            assert_eq!(answer.status, StatusCode::NOT_FOUND, "{key}");
            assert_eq!(detail(&answer), "Not Found");
        }
        rig.put(THUMB, b"jpeg bytes").await;
        rig.put(EXPORT, b"zip").await;
        rig.put(&original(), b"raw").await;
        rig.bucket.probe.fail.store(true, Ordering::SeqCst);
        for key in [THUMB, EXPORT, &original()] {
            let answer = rig.get(key).await;
            assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE, "{key}");
            assert_eq!(answer.headers["retry-after"], "1");
            assert!(answer.headers.get("x-op-store-key").is_none());
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_key_of_another_form_is_502_and_nothing_is_read() {
    bounded("refused_keys", async {
        let rig = bucket_rig(false).await;
        for key in [
            "landing/7/abc",
            "source/photos/a.jpg",
            "projects/7/derived/thumbs/../../originals/ab/x",
            "projects/7/derived/other/img1/a.jpg",
            "projects/7/derived/thumbs",
            "projects/7/originals/ab/short",
            "projects/7/tmp/img1/a.jpg",
            "nonsense",
        ] {
            let answer = rig.get(key).await;
            assert_eq!(answer.status, StatusCode::BAD_GATEWAY, "{key}");
            assert_eq!(
                answer.json(),
                json!({"detail": "the API named a file the front does not send"}),
                "{key}"
            );
            assert!(answer.headers.get("x-op-store-key").is_none());
        }
        assert_eq!(rig.reads(), 0);
        let text = rig.state.metrics.render().unwrap();
        for line in [
            "store_files_sent_total{kind=\"unknown\",outcome=\"refused\"} 7",
            "store_files_sent_total{kind=\"original\",outcome=\"refused\"} 1",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn an_answer_without_the_header_a_304_and_a_request_that_carries_it_pass_unchanged() {
    bounded("pass_through", async {
        let rig = bucket_rig(false).await;
        rig.put(THUMB, b"jpeg bytes").await;
        let plain = get_path(&rig.front, "/plain").await;
        assert_eq!(&plain.body[..], b"plain from python");

        let claimed = send(
            request(&rig.front, "GET", "/plain")
                .header("x-op-store-key", THUMB)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(&claimed.body[..], b"plain from python");

        let unchanged = rig.with("GET", THUMB, "if-none-match", ETAG).await;
        assert_eq!(unchanged.status, StatusCode::NOT_MODIFIED);
        assert!(unchanged.body.is_empty());
        assert!(unchanged.headers.get("x-op-store-key").is_none());
        assert_eq!(rig.reads(), 0);
        rig.front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_local_file_store_sends_the_same_answers() {
    bounded("local_store", async {
        let rig = local_rig().await;
        let (thumb, export, original) = (
            "projects/9101/derived/thumbs/img1/a.jpg",
            "projects/9101/derived/exports/run1/all.zip",
            format!("projects/9101/originals/ab/{HASH}"),
        );
        rig.put_local(thumb, b"jpeg bytes").await;
        rig.put_local(export, &pattern(3000)).await;
        rig.put_local(&original, &pattern(5000)).await;

        let answer = rig.get(thumb).await;
        assert_eq!(
            (answer.status, &answer.body[..]),
            (StatusCode::OK, &b"jpeg bytes"[..])
        );
        assert_eq!(answer.headers["content-length"], "10");
        assert_eq!(&rig.get(export).await.body[..], &pattern(3000)[..]);
        assert_eq!(&rig.get(&original).await.body[..], &pattern(5000)[..]);
        let head = rig.with("HEAD", &original, "x-test", "1").await;
        assert_eq!(head.headers["content-length"], "5000");
        assert!(head.body.is_empty());
        let missing = rig.get("projects/9101/derived/thumbs/img1/none.jpg").await;
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
        assert_eq!(detail(&missing), "Not Found");
        rig.front.stop().await;
    })
    .await;
}
