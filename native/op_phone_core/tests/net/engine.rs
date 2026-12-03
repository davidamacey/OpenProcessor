//! The sync engine over a local feed: a stream cut in the middle of a line, a reset, a withdrawn
//! photo, and the rule that an ack follows the page it names.

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{delete, post};
use op_phone_core::cache::{Cache, Variant};
use op_phone_core::changes::{Changes, StoreChange};
use op_phone_core::client::CancelToken;
use op_phone_core::engine::{SyncEngine, SyncError};
use op_phone_core::feed::apply_page;
use op_phone_core::store::{Store, photos};
use tempfile::TempDir;
use tokio_stream::StreamExt;

use super::common::{COMPLETE, client_for, kinds, photo_line, route, serve, shared_store};

#[derive(Default)]
struct Feed {
    /// How many photo lines the phone has acknowledged.
    acked: usize,
    /// Where each stream started.
    started: Vec<usize>,
    /// DELETE calls of the ack route.
    deletes: usize,
    /// Streams answered so far.
    streams: usize,
}

type Shared = Arc<Mutex<Feed>>;

fn engine(store: Arc<Mutex<Store>>, url: &str, dir: &TempDir) -> (SyncEngine, Arc<Cache>) {
    let (engine, cache, _) = engine_with_changes(store, url, dir);
    (engine, cache)
}

fn engine_with_changes(
    store: Arc<Mutex<Store>>,
    url: &str,
    dir: &TempDir,
) -> (SyncEngine, Arc<Cache>, Arc<Changes>) {
    let cache = Arc::new(Cache::open(dir.path(), 1_000_000).unwrap());
    let changes = Changes::new();
    (
        SyncEngine::new(
            store,
            client_for(url),
            vec![Arc::clone(&cache)],
            Arc::clone(&changes),
            kinds(),
        ),
        cache,
        changes,
    )
}

fn body_of(chunks: Vec<Result<Bytes, std::io::Error>>) -> Body {
    Body::from_stream(tokio_stream::iter(chunks))
}

#[tokio::test]
async fn a_stream_cut_inside_a_line_resumes_from_the_last_ack_and_stores_nothing_twice() {
    let store = shared_store();
    let feed: Shared = Arc::default();
    let lines: Vec<String> = (0..4).map(photo_line).collect();

    #[derive(Clone)]
    struct App {
        feed: Shared,
        lines: Vec<String>,
        store: Arc<Mutex<Store>>,
    }
    async fn stream(State(app): State<App>) -> Body {
        let (start, first) = {
            let mut feed = app.feed.lock().unwrap();
            feed.streams += 1;
            let start = feed.acked;
            feed.started.push(start);
            (start, feed.streams == 1)
        };
        if first {
            // Lines 0 and 1 whole, then half of line 2, then the connection breaks.
            let mut text = format!("{}\n{}\n", app.lines[0], app.lines[1]);
            text.push_str(&app.lines[2][..40]);
            // The bytes are on the wire before the connection breaks.
            let cut = tokio_stream::iter([0, 1]).then(move |n| {
                let text = text.clone();
                async move {
                    if n == 0 {
                        Ok(Bytes::from(text))
                    } else {
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        Err(std::io::Error::other("the network went away"))
                    }
                }
            });
            return Body::from_stream(cut);
        }
        let mut text = String::new();
        for line in &app.lines[start..] {
            text.push_str(line);
            text.push('\n');
        }
        text.push_str(super::common::COMPLETE);
        text.push('\n');
        body_of(vec![Ok(Bytes::from(text))])
    }
    async fn ack(State(app): State<App>, body: Bytes) -> StatusCode {
        let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
        for text in request["acks"].as_array().unwrap() {
            let text = text.as_str().unwrap();
            let parts: Vec<&str> = text.split(':').collect();
            if parts[0] == "photo.v2" && parts[1] != "200" {
                let n: usize = parts[2].parse().unwrap();
                // The phone acks a page only after it stored it.
                let store = app.store.lock().unwrap();
                assert!(
                    photos::get(store.conn(), &format!("p{n}"))
                        .unwrap()
                        .is_some(),
                    "ack {text} came before the photo was stored"
                );
                drop(store);
                let mut feed = app.feed.lock().unwrap();
                feed.acked = feed.acked.max(n + 1);
            }
        }
        StatusCode::NO_CONTENT
    }
    let app = App {
        feed: Arc::clone(&feed),
        lines: lines.clone(),
        store: Arc::clone(&store),
    };
    let server = serve(
        Router::new()
            .route(&route("phone/sync/stream"), post(stream))
            .route(&route("phone/sync/ack"), post(ack))
            .with_state(app),
    )
    .await;
    let dir = TempDir::new().unwrap();
    let (engine, _) = engine(Arc::clone(&store), &server.url, &dir);

    let report = engine.sync(&CancelToken::new()).await.unwrap();

    assert_eq!(
        feed.lock().unwrap().started,
        [0, 2],
        "the second stream starts at the last ack"
    );
    assert_eq!(report.resumed, 1);
    assert_eq!(report.horizon.as_deref(), Some("200"));
    let store = store.lock().unwrap();
    assert_eq!(photos::count(store.conn()).unwrap(), 4);
    for n in 0..4 {
        assert!(
            photos::get(store.conn(), &format!("p{n}"))
                .unwrap()
                .is_some()
        );
    }
}

fn store_with(photo: u64) -> Arc<Mutex<Store>> {
    let store = shared_store();
    apply_page(&mut store.lock().unwrap(), &[photo_line(photo)]).unwrap();
    store
}

#[tokio::test]
async fn a_reset_clears_the_store_and_the_cache_drops_the_servers_checkpoints_and_starts_again() {
    let store = store_with(99);
    let dir = TempDir::new().unwrap();
    let feed: Shared = Arc::default();
    async fn stream(State(feed): State<Shared>) -> Body {
        let first = {
            let mut feed = feed.lock().unwrap();
            feed.streams += 1;
            feed.streams == 1
        };
        let text = if first {
            r#"{"type":"sync.reset.v1","data":{"reason":"pruned"}}"#.to_owned()
        } else {
            format!("{}\n{COMPLETE}", photo_line(7))
        };
        body_of(vec![Ok(Bytes::from(format!("{text}\n")))])
    }
    async fn drop_checkpoints(State(feed): State<Shared>) -> StatusCode {
        feed.lock().unwrap().deletes += 1;
        StatusCode::NO_CONTENT
    }
    let server = serve(
        Router::new()
            .route(&route("phone/sync/stream"), post(stream))
            .route(
                &route("phone/sync/ack"),
                post(|| async { StatusCode::NO_CONTENT }).merge(delete(drop_checkpoints)),
            )
            .with_state(Arc::clone(&feed)),
    )
    .await;
    let (engine, cache) = engine(Arc::clone(&store), &server.url, &dir);
    cache
        .put(Variant::Thumbnail, "p99", b"old picture")
        .unwrap();

    let report = engine.sync(&CancelToken::new()).await.unwrap();

    assert!(report.reset);
    assert_eq!(feed.lock().unwrap().deletes, 1);
    assert!(cache.get(Variant::Thumbnail, "p99").unwrap().is_none());
    let store = store.lock().unwrap();
    assert!(photos::get(store.conn(), "p99").unwrap().is_none());
    assert!(photos::get(store.conn(), "p7").unwrap().is_some());
}

#[tokio::test]
async fn a_second_reset_in_one_run_is_refused_not_looped() {
    async fn stream() -> Body {
        body_of(vec![Ok(Bytes::from(
            "{\"type\":\"sync.reset.v1\",\"data\":{\"reason\":\"ahead\"}}\n",
        ))])
    }
    let server = serve(
        Router::new()
            .route(&route("phone/sync/stream"), post(stream))
            .route(
                &route("phone/sync/ack"),
                delete(|| async { StatusCode::NO_CONTENT }),
            ),
    )
    .await;
    let dir = TempDir::new().unwrap();
    let (engine, _) = engine(shared_store(), &server.url, &dir);
    let error = engine.sync(&CancelToken::new()).await.unwrap_err();
    assert!(matches!(error, SyncError::ResetLoop), "{error:?}");
}

#[tokio::test]
async fn a_withdrawn_photo_leaves_the_store_and_its_cached_files_at_once() {
    let store = store_with(5);
    let dir = TempDir::new().unwrap();
    async fn stream() -> Body {
        let text = format!(
            "{}\n{COMPLETE}\n",
            r#"{"type":"photo.delete.v2","data":{"image_id":"p5"},"ack":"photo.v2:150:5:0"}"#
        );
        body_of(vec![Ok(Bytes::from(text))])
    }
    let server = serve(
        Router::new()
            .route(&route("phone/sync/stream"), post(stream))
            .route(
                &route("phone/sync/ack"),
                post(|| async { StatusCode::NO_CONTENT }),
            ),
    )
    .await;
    let (engine, cache) = engine(Arc::clone(&store), &server.url, &dir);
    let thumb = cache.put(Variant::Thumbnail, "p5", b"t").unwrap().unwrap();
    let preview = cache.put(Variant::Preview, "p5", b"pp").unwrap().unwrap();

    let report = engine.sync(&CancelToken::new()).await.unwrap();

    assert_eq!(report.withdrawn, 1);
    assert!(!thumb.exists() && !preview.exists());
    assert_eq!(cache.used_bytes(), 0);
    let store = store.lock().unwrap();
    assert!(photos::get(store.conn(), "p5").unwrap().is_none());
}

async fn serve_stream(text: String) -> super::common::Server {
    let text = Arc::new(text);
    serve(
        Router::new()
            .route(
                &route("phone/sync/stream"),
                post(move || {
                    let text = Arc::clone(&text);
                    async move { body_of(vec![Ok(Bytes::from(text.as_str().to_owned()))]) }
                }),
            )
            .route(
                &route("phone/sync/ack"),
                post(|| async { StatusCode::NO_CONTENT })
                    .merge(delete(|| async { StatusCode::NO_CONTENT })),
            ),
    )
    .await
}

#[tokio::test]
async fn a_page_with_a_delete_line_bumps_the_version_once_names_the_id_and_the_files_are_gone_when_the_observer_runs()
 {
    let store = store_with(5);
    let dir = TempDir::new().unwrap();
    let delete_line =
        r#"{"type":"photo.delete.v2","data":{"image_id":"p5"},"ack":"photo.v2:150:5:0"}"#;
    let server = serve_stream(format!("{delete_line}\n{COMPLETE}\n")).await;
    let (engine, cache, changes) = engine_with_changes(Arc::clone(&store), &server.url, &dir);
    let thumb = cache.put(Variant::Thumbnail, "p5", b"t").unwrap().unwrap();
    let seen: Arc<Mutex<Vec<(StoreChange, bool)>>> = Arc::default();
    let (sink, probe) = (Arc::clone(&seen), thumb.clone());
    changes.set_observer(Some(Arc::new(move |change: &StoreChange| {
        sink.lock().unwrap().push((change.clone(), probe.exists()));
    })));

    engine.sync(&CancelToken::new()).await.unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "one page, one change");
    let (change, file_still_there) = &seen[0];
    assert_eq!(change.withdrawn, ["p5"]);
    assert!(change.photos && change.albums && !change.reset);
    assert!(
        !file_still_there,
        "the cached file was removed before the observer ran"
    );
    assert_eq!(changes.version(), 1);
}

#[tokio::test]
async fn an_observer_that_reads_the_store_inside_the_callback_does_not_deadlock() {
    let store = store_with(5);
    let dir = TempDir::new().unwrap();
    let server = serve_stream(format!("{}\n{COMPLETE}\n", photo_line(6))).await;
    let (engine, _, changes) = engine_with_changes(Arc::clone(&store), &server.url, &dir);
    let reader = Arc::clone(&store);
    let counted: Arc<Mutex<Option<u64>>> = Arc::default();
    let sink = Arc::clone(&counted);
    changes.set_observer(Some(Arc::new(move |_: &StoreChange| {
        // The engine's store lock must be free here, or this blocks for ever.
        let store = reader.lock().unwrap();
        *sink.lock().unwrap() = Some(photos::count(store.conn()).unwrap());
    })));
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        engine.sync(&CancelToken::new()),
    )
    .await
    .expect("the sync finished: the observer ran with no lock held")
    .unwrap();
    assert_eq!(*counted.lock().unwrap(), Some(2));
}

#[tokio::test]
async fn pages_that_change_nothing_are_not_published_and_a_reset_is() {
    let store = store_with(5);
    let dir = TempDir::new().unwrap();
    let server = serve_stream(format!("{COMPLETE}\n")).await;
    let (engine, _, changes) = engine_with_changes(Arc::clone(&store), &server.url, &dir);
    engine.sync(&CancelToken::new()).await.unwrap();
    assert_eq!(changes.version(), 0, "a stream that held only its end line");

    let reset_line = r#"{"type":"sync.reset.v1","data":{"reason":"pruned"}}"#;
    let streams = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&streams);
    let server = serve(
        Router::new()
            .route(
                &route("phone/sync/stream"),
                post(move || {
                    let first = counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0;
                    let text = if first {
                        format!("{reset_line}\n")
                    } else {
                        format!("{COMPLETE}\n")
                    };
                    async move { body_of(vec![Ok(Bytes::from(text))]) }
                }),
            )
            .route(
                &route("phone/sync/ack"),
                post(|| async { StatusCode::NO_CONTENT })
                    .merge(delete(|| async { StatusCode::NO_CONTENT })),
            ),
    )
    .await;
    let (engine, _, changes) = engine_with_changes(Arc::clone(&store), &server.url, &dir);
    let seen: Arc<Mutex<Vec<StoreChange>>> = Arc::default();
    let sink = Arc::clone(&seen);
    changes.set_observer(Some(Arc::new(move |c: &StoreChange| {
        sink.lock().unwrap().push(c.clone());
    })));
    engine.sync(&CancelToken::new()).await.unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].reset && seen[0].photos && seen[0].albums);
}

#[tokio::test]
async fn the_engines_own_reset_is_published() {
    let store = store_with(5);
    let dir = TempDir::new().unwrap();
    let server = serve_stream(String::new()).await;
    let (engine, _, changes) = engine_with_changes(Arc::clone(&store), &server.url, &dir);
    engine.reset(&CancelToken::new()).await.unwrap();
    assert_eq!(changes.version(), 1);
    assert!(
        photos::get(store.lock().unwrap().conn(), "p5")
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn a_withdrawn_photos_originals_and_half_downloads_leave_with_its_pictures() {
    let store = store_with(5);
    let dir = TempDir::new().unwrap();
    let delete_line =
        r#"{"type":"photo.delete.v2","data":{"image_id":"p5"},"ack":"photo.v2:150:5:0"}"#;
    let server = serve_stream(format!("{delete_line}\n{COMPLETE}\n")).await;
    let pictures = Arc::new(Cache::open(&dir.path().join("pictures"), 1_000_000).unwrap());
    let originals = Arc::new(
        Cache::open_for(
            &dir.path().join("originals"),
            1_000_000,
            &Variant::ORIGINALS,
        )
        .unwrap(),
    );
    let engine = SyncEngine::new(
        Arc::clone(&store),
        client_for(&server.url),
        vec![Arc::clone(&pictures), Arc::clone(&originals)],
        Changes::new(),
        kinds(),
    );
    let thumb = pictures
        .put(Variant::Thumbnail, "p5", b"t")
        .unwrap()
        .unwrap();
    let original = originals
        .put(Variant::Original, "p5", b"original")
        .unwrap()
        .unwrap();
    let motion = originals
        .put(Variant::Motion, "p5", b"clip")
        .unwrap()
        .unwrap();
    let half = originals.partial_path(Variant::Edited, "p5").unwrap();
    std::fs::write(&half, b"half").unwrap();
    let kept = originals
        .put(Variant::Original, "p6", b"other")
        .unwrap()
        .unwrap();

    engine.sync(&CancelToken::new()).await.unwrap();

    assert!(!thumb.exists() && !original.exists() && !motion.exists() && !half.exists());
    assert!(kept.exists(), "another photo's original stays");
    assert_eq!(originals.used_bytes(), 5);
}
