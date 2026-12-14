//! A photo's detail and the favourite act against a local server: what is decoded, what is written
//! to the store and when, what is retried, and the photos the core never asks about.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use op_phone_core::cache::{Cache, Variant};
use op_phone_core::changes::{Changes, StoreChange};
use op_phone_core::client::CancelToken;
use op_phone_core::client::ClientError;
use op_phone_core::client::library::{LibraryError, PhotoCalls};
use op_phone_core::feed::apply_page;
use op_phone_core::store::{Reader, Store, photos};
use op_phone_core::wire_detail::LibraryOpResponse;
use tempfile::TempDir;

use super::common::{client_for, photo_line, route, serve};

pub(super) struct Fixture {
    _dir: TempDir,
    pub(super) calls: PhotoCalls,
    pub(super) originals: Arc<Cache>,
    pub(super) store: Arc<Mutex<Store>>,
    changes: Arc<Changes>,
    pub(super) seen: Arc<Mutex<Vec<StoreChange>>>,
}

pub(super) fn fixture(url: &str) -> Fixture {
    fixture_of(url, 1)
}

/// A fixture whose store holds the photos `p1` to `p<photos>`.
pub(super) fn fixture_of(url: &str, photos: u64) -> Fixture {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("phone.sqlite");
    let mut store = Store::open(&path).unwrap();
    let lines: Vec<String> = (1..=photos).map(photo_line).collect();
    apply_page(&mut store, &lines).unwrap();
    let reader: Reader = Store::open_reader(&path).unwrap();
    let originals = Arc::new(
        Cache::open_for(&dir.path().join("originals"), 1 << 30, &Variant::ORIGINALS).unwrap(),
    );
    let store = Arc::new(Mutex::new(store));
    let changes = Changes::new();
    let seen: Arc<Mutex<Vec<StoreChange>>> = Arc::default();
    let sink = Arc::clone(&seen);
    changes.set_observer(Some(Arc::new(move |c: &StoreChange| {
        sink.lock().unwrap().push(c.clone());
    })));
    Fixture {
        calls: PhotoCalls::new(
            client_for(url),
            Arc::clone(&store),
            Arc::new(Mutex::new(reader)),
            Arc::clone(&changes),
            Arc::clone(&originals),
        ),
        originals,
        _dir: dir,
        store,
        changes,
        seen,
    }
}

pub(super) fn contract_example(model: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/openapi/library_models.json");
    let models: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    models["components"]["schemas"][model]["examples"][0].clone()
}

fn favourite_in_store(f: &Fixture) -> bool {
    let store = f.store.lock().unwrap();
    photos::get(store.conn(), "p1").unwrap().unwrap().favourite
}

#[derive(Default)]
struct Hits(AtomicUsize);

fn hits(h: &Arc<Hits>) -> usize {
    h.0.load(Ordering::SeqCst)
}

#[tokio::test]
async fn covered_faces_name_no_one_even_when_the_server_sent_people() {
    async fn detail() -> Json<serde_json::Value> {
        let mut example = contract_example("PhotoDetail");
        example["faces_hidden"] = true.into();
        example["redact_pending"] = true.into();
        example["redact"] =
            serde_json::json!([{"kind": "face", "style": "blur", "box": [0.1, 0.1, 0.3, 0.4]}]);
        Json(example)
    }
    let server = serve(Router::new().route(&route("photos/{id}"), get(detail))).await;
    let f = fixture(&server.url);

    let detail = f.calls.detail("p1", &CancelToken::new()).await.unwrap();

    assert!(!detail.people.is_empty(), "the example carries a person");
    assert!(detail.faces_hidden && detail.redact_pending);
    assert_eq!(detail.redact[0].r#box, vec![0.1, 0.1, 0.3, 0.4]);
    assert!(detail.visible_people().is_empty());
}

#[tokio::test]
async fn the_detail_is_decoded_from_the_contract_example() {
    async fn detail(State(hits): State<Arc<Hits>>) -> Json<serde_json::Value> {
        hits.0.fetch_add(1, Ordering::SeqCst);
        let mut example = contract_example("PhotoDetail");
        example["image_id"] = "p1".into();
        Json(example)
    }
    let counted: Arc<Hits> = Arc::default();
    let server = serve(
        Router::new()
            .route(&route("photos/{id}"), get(detail))
            .with_state(Arc::clone(&counted)),
    )
    .await;
    let f = fixture(&server.url);

    let detail = f.calls.detail("p1", &CancelToken::new()).await.unwrap();

    assert_eq!(detail.file_name, "IMG_0042.JPG");
    assert_eq!(detail.capture.camera_model.as_deref(), Some("X-T3"));
    assert_eq!(detail.capture.offset_minutes, Some(60));
    assert_eq!(
        detail.place.map(|p| p.label).as_deref(),
        Some("Near Belém Tower, Lisbon, Portugal")
    );
    assert_eq!(detail.albums[0].title, "Portugal 2019");
    assert_eq!(detail.people[0].age_years, Some(7));
    assert_eq!(detail.objects[0].class_name, "car");
    assert_eq!(detail.files[0].format, "RAF");
    assert!(detail.text.available);
    assert_eq!(detail.text.failure, None);
    assert_eq!(detail.text.retry_scope, None);
    assert!(!detail.annotations.favourite);
    assert_eq!(detail.phone_hints.len(), 1);
    assert_eq!(detail.phone_hints[0].label, "Labels from the phone");
    assert_eq!(hits(&counted), 1);
}

#[tokio::test]
async fn a_favourite_round_trip_changes_the_store_row_and_bumps_the_version() {
    #[derive(Clone, Default)]
    struct App {
        bodies: Arc<Mutex<Vec<serde_json::Value>>>,
        store: Arc<Mutex<Option<Arc<Mutex<Store>>>>>,
        seen_before_answer: Arc<Mutex<Vec<bool>>>,
    }
    async fn annotate(
        State(app): State<App>,
        Json(body): Json<serde_json::Value>,
    ) -> Json<LibraryOpResponse> {
        // The phone's copy still holds the old value while the server answers: written after.
        if let Some(store) = app.store.lock().unwrap().as_ref() {
            let store = store.lock().unwrap();
            let row = photos::get(store.conn(), "p1").unwrap().unwrap();
            app.seen_before_answer.lock().unwrap().push(row.favourite);
        }
        app.bodies.lock().unwrap().push(body);
        let mut answer = contract_example("LibraryOpResponse");
        answer["dry_run"] = false.into();
        answer["n_photos"] = 1.into();
        answer["changes"] = serde_json::json!({"favourite": 1});
        Json(serde_json::from_value(answer).unwrap())
    }
    let app = App::default();
    let server = serve(
        Router::new()
            .route(&route("photos/annotations"), post(annotate))
            .with_state(app.clone()),
    )
    .await;
    let f = fixture(&server.url);
    *app.store.lock().unwrap() = Some(Arc::clone(&f.store));

    let row = f
        .calls
        .set_favourite("p1", true, &CancelToken::new())
        .await
        .unwrap();

    assert!(row.favourite && favourite_in_store(&f));
    assert_eq!(*app.seen_before_answer.lock().unwrap(), [false]);
    assert_eq!(
        app.bodies.lock().unwrap()[0],
        serde_json::json!({
            "selection": {"image_ids": ["p1"]},
            "set": {"favourite": true},
            "dry_run": false,
        })
    );
    assert_eq!(f.changes.version(), 1);
    let seen = f.seen.lock().unwrap();
    assert!(seen[0].photos && !seen[0].albums && !seen[0].reset && seen[0].withdrawn.is_empty());
}

#[tokio::test]
async fn a_503_is_retried_and_a_422_is_not_and_a_failed_call_changes_nothing() {
    async fn busy(State(hits): State<Arc<Hits>>) -> impl IntoResponse {
        let n = hits.0.fetch_add(1, Ordering::SeqCst);
        if n < 2 {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
        let mut answer = contract_example("LibraryOpResponse");
        answer["dry_run"] = false.into();
        Json(answer).into_response()
    }
    let counted: Arc<Hits> = Arc::default();
    let server = serve(
        Router::new()
            .route(&route("photos/annotations"), post(busy))
            .with_state(Arc::clone(&counted)),
    )
    .await;
    let f = fixture(&server.url);
    f.calls
        .set_favourite("p1", true, &CancelToken::new())
        .await
        .unwrap();
    assert_eq!(hits(&counted), 3, "two 503s, then the answer");

    async fn refuse(State(hits): State<Arc<Hits>>) -> impl IntoResponse {
        hits.0.fetch_add(1, Ordering::SeqCst);
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(
                serde_json::json!({"detail": {"error": "selection_empty", "message": "No photo."}}),
            ),
        )
    }
    let counted: Arc<Hits> = Arc::default();
    let server = serve(
        Router::new()
            .route(&route("photos/annotations"), post(refuse))
            .with_state(Arc::clone(&counted)),
    )
    .await;
    let f = fixture(&server.url);
    let error = f
        .calls
        .set_favourite("p1", true, &CancelToken::new())
        .await
        .unwrap_err();
    assert!(
        matches!(
            &error,
            LibraryError::Client(ClientError::Refused { status: 422, .. })
        ),
        "{error:?}"
    );
    assert_eq!(hits(&counted), 1, "a 422 is the server's answer");
    assert!(!favourite_in_store(&f), "nothing was written");
    assert_eq!(f.changes.version(), 0);
}

#[tokio::test]
async fn a_cancel_ends_the_call_and_writes_nothing() {
    async fn never() -> StatusCode {
        tokio::time::sleep(Duration::from_secs(30)).await;
        StatusCode::OK
    }
    let server = serve(Router::new().route(&route("photos/annotations"), post(never))).await;
    let f = fixture(&server.url);
    let token = CancelToken::new();
    let stopper = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        stopper.cancel();
    });
    let outcome = tokio::time::timeout(
        Duration::from_secs(5),
        f.calls.set_favourite("p1", true, &token),
    )
    .await
    .expect("the cancel ended the call");
    assert!(
        matches!(outcome, Err(LibraryError::Client(ClientError::Cancelled))),
        "{outcome:?}"
    );
    assert!(!favourite_in_store(&f));
    assert_eq!(f.changes.version(), 0);
}

#[tokio::test]
async fn a_photo_not_in_the_store_is_gone_and_no_request_is_made() {
    async fn any(State(hits): State<Arc<Hits>>) -> StatusCode {
        hits.0.fetch_add(1, Ordering::SeqCst);
        StatusCode::OK
    }
    let counted: Arc<Hits> = Arc::default();
    let server = serve(
        Router::new()
            .route(&route("photos/{id}"), get(any))
            .route(&route("photos/annotations"), post(any))
            .with_state(Arc::clone(&counted)),
    )
    .await;
    let f = fixture(&server.url);
    let cancel = CancelToken::new();
    let detail = f.calls.detail("nope", &cancel).await.unwrap_err();
    let favourite = f
        .calls
        .set_favourite("nope", true, &cancel)
        .await
        .unwrap_err();
    for error in [detail, favourite] {
        assert!(
            matches!(&error, LibraryError::Gone { image_id } if image_id == "nope"),
            "{error:?}"
        );
    }
    assert_eq!(hits(&counted), 0, "the server was not asked");
}
