//! The cover read of the grids against a local server: what is asked and how often, what is kept,
//! and that every answer the phone cannot trust is a whole-picture cover.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use op_phone_core::client::CancelToken;
use op_phone_core::client::covers::{COVER_BATCH, Cover};
use op_phone_core::feed::apply_page;
use op_phone_core::wire_covers::MAX_COVER_IDS;
use op_phone_core::wire_detail::{RedactBox, RedactKind, RedactStyle};
use serde_json::{Value, json};

use super::common::{photo_line, route, serve};
use super::library::{contract_example, fixture_of};

/// The server of the cover route: it answers each asked id with `face_for(id)` boxes (none for the ids
/// of `settled`), counts the calls and keeps the ids of each.
#[derive(Clone, Default)]
struct App {
    calls: Arc<Mutex<Vec<Vec<String>>>>,
    pending: Arc<AtomicUsize>,
    refuse: Arc<AtomicUsize>,
}

async fn redaction(State(app): State<App>, Json(body): Json<Value>) -> Response {
    let ids: Vec<String> = body["image_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    assert!(
        ids.len() <= MAX_COVER_IDS,
        "the server refuses more than its cap"
    );
    app.calls.lock().unwrap().push(ids.clone());
    if app.refuse.load(Ordering::SeqCst) > 0 {
        return StatusCode::UNPROCESSABLE_ENTITY.into_response();
    }
    let pending = app.pending.load(Ordering::SeqCst) > 0;
    let items: Vec<Value> = ids
        .iter()
        .map(|id| {
            json!({
                "image_id": id,
                "redact": [{"kind": "face", "style": "blur", "box": [0.1, 0.1, 0.3, 0.3]}],
                "redact_pending": pending,
            })
        })
        .collect();
    Json(json!({ "items": items })).into_response()
}

fn app_router(app: &App) -> Router {
    Router::new()
        .route(&route("phone/photos/redaction"), post(redaction))
        .with_state(app.clone())
}

fn face() -> RedactBox {
    RedactBox {
        kind: RedactKind::Face,
        style: RedactStyle::Blur,
        r#box: vec![0.1, 0.1, 0.3, 0.3],
    }
}

fn ids(range: std::ops::RangeInclusive<u64>) -> Vec<String> {
    range.map(|n| format!("p{n}")).collect()
}

fn calls(app: &App) -> usize {
    app.calls.lock().unwrap().len()
}

#[tokio::test]
async fn the_visible_photos_are_asked_in_one_call_and_the_answer_is_kept() {
    let app = App::default();
    let server = serve(app_router(&app)).await;
    let f = fixture_of(&server.url, 3);

    let first = f.calls.covers(&ids(1..=3), &CancelToken::new()).await;
    let again = f.calls.covers(&ids(1..=3), &CancelToken::new()).await;

    assert_eq!(first, again);
    assert_eq!(first.len(), 3);
    assert_eq!(
        first[0],
        (
            "p1".to_owned(),
            Cover {
                boxes: vec![face()],
                pending: false
            }
        )
    );
    assert_eq!(calls(&app), 1, "the second ask is answered from memory");
    assert_eq!(app.calls.lock().unwrap()[0], ids(1..=3));
}

#[tokio::test]
async fn a_pending_answer_is_not_kept_so_the_next_ask_reads_it_again() {
    let app = App::default();
    app.pending.store(1, Ordering::SeqCst);
    let server = serve(app_router(&app)).await;
    let f = fixture_of(&server.url, 1);

    let first = f.calls.covers(&ids(1..=1), &CancelToken::new()).await;
    app.pending.store(0, Ordering::SeqCst);
    let settled = f.calls.covers(&ids(1..=1), &CancelToken::new()).await;

    assert!(first[0].1.pending);
    assert!(!settled[0].1.pending);
    assert_eq!(calls(&app), 2);
}

#[tokio::test]
async fn a_failed_call_covers_the_picture_whole_and_is_not_kept() {
    let app = App::default();
    app.refuse.store(1, Ordering::SeqCst);
    let server = serve(app_router(&app)).await;
    let f = fixture_of(&server.url, 1);

    let failed = f.calls.covers(&ids(1..=1), &CancelToken::new()).await;
    app.refuse.store(0, Ordering::SeqCst);
    let later = f.calls.covers(&ids(1..=1), &CancelToken::new()).await;

    assert_eq!(failed, [("p1".to_owned(), Cover::whole())]);
    assert_eq!(
        later[0].1,
        Cover {
            boxes: vec![face()],
            pending: false
        }
    );
}

#[tokio::test]
async fn a_photo_the_core_does_not_hold_is_covered_whole_with_no_request() {
    let app = App::default();
    let server = serve(app_router(&app)).await;
    let f = fixture_of(&server.url, 1);

    let answers = f
        .calls
        .covers(&["nowhere".to_owned()], &CancelToken::new())
        .await;

    assert_eq!(answers, [("nowhere".to_owned(), Cover::whole())]);
    assert_eq!(calls(&app), 0);
}

#[tokio::test]
async fn an_id_the_server_left_out_is_covered_whole() {
    async fn nothing() -> Json<Value> {
        Json(json!({"items": []}))
    }
    let server = serve(Router::new().route(&route("phone/photos/redaction"), post(nothing))).await;
    let f = fixture_of(&server.url, 1);

    let answers = f.calls.covers(&ids(1..=1), &CancelToken::new()).await;

    assert_eq!(answers[0].1, Cover::whole());
}

#[tokio::test]
async fn a_photo_row_the_feed_changed_is_asked_again() {
    let app = App::default();
    let server = serve(app_router(&app)).await;
    let f = fixture_of(&server.url, 1);
    f.calls.covers(&ids(1..=1), &CancelToken::new()).await;

    let line = photo_line(1).replace("2026-12-01T10:00:00Z", "2026-12-02T10:00:00Z");
    apply_page(&mut f.store.lock().unwrap(), &[line]).unwrap();
    f.calls.covers(&ids(1..=1), &CancelToken::new()).await;

    assert_eq!(calls(&app), 2);
}

#[tokio::test]
async fn a_long_list_is_asked_in_calls_within_the_servers_cap() {
    let app = App::default();
    let server = serve(app_router(&app)).await;
    let photos = u64::try_from(COVER_BATCH).unwrap() * 2 + 5;
    let f = fixture_of(&server.url, photos);

    let answers = f.calls.covers(&ids(1..=photos), &CancelToken::new()).await;

    assert_eq!(answers.len(), usize::try_from(photos).unwrap());
    let sizes: Vec<usize> = app.calls.lock().unwrap().iter().map(Vec::len).collect();
    assert_eq!(sizes, [COVER_BATCH, COVER_BATCH, 5]);
}

#[tokio::test]
async fn a_repeated_id_is_asked_and_answered_once() {
    let app = App::default();
    let server = serve(app_router(&app)).await;
    let f = fixture_of(&server.url, 1);

    let answers = f
        .calls
        .covers(&["p1".to_owned(), "p1".to_owned()], &CancelToken::new())
        .await;

    assert_eq!(answers.len(), 1);
    assert_eq!(app.calls.lock().unwrap()[0], ["p1"]);
}

#[tokio::test]
async fn a_detail_that_names_other_boxes_than_the_grid_holds_tells_the_observer_and_wins() {
    let app = App::default();
    let server = serve(app_router(&app).route(
        &route("photos/{id}"),
        get(|| async {
            let mut detail = contract_example("PhotoDetail");
            detail["image_id"] = "p1".into();
            detail["redact"] = json!([]);
            detail["redact_pending"] = false.into();
            Json(detail)
        }),
    ))
    .await;
    let f = fixture_of(&server.url, 1);
    f.calls.covers(&ids(1..=1), &CancelToken::new()).await;
    let before = f.seen.lock().unwrap().len();

    f.calls.detail("p1", &CancelToken::new()).await.unwrap();

    {
        let after = f.seen.lock().unwrap();
        assert_eq!(after.len(), before + 1, "the grids are told to read again");
        assert!(after[before].photos);
    }
    let now = f.calls.covers(&ids(1..=1), &CancelToken::new()).await;
    assert_eq!(
        now[0].1,
        Cover {
            boxes: vec![],
            pending: false
        }
    );
    assert_eq!(calls(&app), 1, "the detail's answer is the one kept");
}

#[tokio::test]
async fn a_detail_that_agrees_with_the_grid_tells_no_one() {
    let app = App::default();
    let server = serve(app_router(&app).route(
        &route("photos/{id}"),
        get(|| async {
            let mut detail = contract_example("PhotoDetail");
            detail["image_id"] = "p1".into();
            detail["redact"] =
                json!([{"kind": "face", "style": "blur", "box": [0.1, 0.1, 0.3, 0.3]}]);
            detail["redact_pending"] = false.into();
            Json(detail)
        }),
    ))
    .await;
    let f = fixture_of(&server.url, 1);
    f.calls.covers(&ids(1..=1), &CancelToken::new()).await;
    let before = f.seen.lock().unwrap().len();

    f.calls.detail("p1", &CancelToken::new()).await.unwrap();

    assert_eq!(f.seen.lock().unwrap().len(), before);
}
