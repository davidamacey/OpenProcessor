//! The hint queue and the title calls against a local server: batches of 200, once each, kept on
//! a 503, dropped only when the server calls the batch itself wrong.

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use op_phone_core::client::{CancelToken, ClientError};
use op_phone_core::hints::{HintError, Hints, enqueue};
use op_phone_core::store::hints as queue;
use op_phone_core::titles::{Titles, check_draft};
use op_phone_core::wire_hints::{
    HintItem, HintKind, HintPayload, LabelHint, LabelsHintPayload, TitleDraftItem,
};
use serde_json::{Value, json};

use super::common::{DEVICE, client_for, route, serve, shared_store};

fn reading(n: usize) -> HintItem {
    HintItem {
        image_id: format!("p{n:04}"),
        kind: HintKind::Labels,
        model: "Vision, iOS 26.1".into(),
        payload: HintPayload::Labels(LabelsHintPayload {
            labels: vec![LabelHint {
                label: "beach".into(),
                confidence: 0.9,
            }],
        }),
    }
}

fn queued(store: &Arc<Mutex<op_phone_core::store::Store>>, n: usize) {
    let items: Vec<HintItem> = (0..n).map(reading).collect();
    enqueue(&mut store.lock().unwrap(), &items, 1).unwrap();
}

fn pending(store: &Arc<Mutex<op_phone_core::store::Store>>) -> u64 {
    queue::pending(store.lock().unwrap().conn()).unwrap()
}

/// The device and cursor of each title-request page asked for.
type Asked = Arc<Mutex<Vec<(String, Option<String>)>>>;

#[derive(Clone, Default)]
struct Seen {
    batches: Arc<Mutex<Vec<Vec<String>>>>,
    devices: Arc<Mutex<Vec<String>>>,
}

async fn take(State(seen): State<Seen>, body: Bytes) -> impl IntoResponse {
    let request: Value = serde_json::from_slice(&body).unwrap();
    let ids: Vec<String> = request["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["image_id"].as_str().unwrap().to_owned())
        .collect();
    seen.devices
        .lock()
        .unwrap()
        .push(request["device_id"].as_str().unwrap().to_owned());
    let stored = ids.len();
    seen.batches.lock().unwrap().push(ids);
    axum::Json(json!({"stored": stored, "dropped": 0, "dropped_sentence": null}))
}

#[tokio::test]
async fn four_hundred_and_fifty_readings_leave_in_batches_of_200_and_each_is_sent_once() {
    let store = shared_store();
    queued(&store, 450);
    let seen = Seen::default();
    let server = serve(
        Router::new()
            .route(&route("phone/hints"), post(take))
            .with_state(seen.clone()),
    )
    .await;
    let hints = Hints::new(Arc::clone(&store), client_for(&server.url));

    let summary = hints.flush(&CancelToken::new()).await.unwrap();

    {
        let batches = seen.batches.lock().unwrap();
        assert_eq!(
            batches.iter().map(Vec::len).collect::<Vec<_>>(),
            [200, 200, 50]
        );
        let mut all: Vec<&String> = batches.iter().flatten().collect();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 450, "no reading was sent twice");
    }
    assert_eq!(seen.devices.lock().unwrap()[0], DEVICE);
    assert_eq!(
        (summary.sent, summary.stored, summary.dropped),
        (450, 450, 0)
    );
    assert_eq!(pending(&store), 0);

    // Nothing waits, so the next flush calls nothing.
    let again = hints.flush(&CancelToken::new()).await.unwrap();
    assert_eq!(again.sent, 0);
    assert_eq!(seen.batches.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn a_503_keeps_every_reading_and_the_next_flush_sends_them() {
    let store = shared_store();
    queued(&store, 5);
    let seen = Seen::default();
    let down = Arc::new(Mutex::new(true));
    async fn maybe(
        State((seen, down)): State<(Seen, Arc<Mutex<bool>>)>,
        body: Bytes,
    ) -> axum::response::Response {
        if *down.lock().unwrap() {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
        take(State(seen), body).await.into_response()
    }
    let server = serve(
        Router::new()
            .route(&route("phone/hints"), post(maybe))
            .with_state((seen.clone(), Arc::clone(&down))),
    )
    .await;
    let hints = Hints::new(Arc::clone(&store), client_for(&server.url));

    let failed = hints.flush(&CancelToken::new()).await;

    assert!(matches!(
        failed,
        Err(HintError::Client(ClientError::Server { status: 503 }))
    ));
    assert_eq!(pending(&store), 5, "a 503 loses nothing");
    *down.lock().unwrap() = false;
    let summary = hints.flush(&CancelToken::new()).await.unwrap();
    assert_eq!(summary.sent, 5);
    assert_eq!(pending(&store), 0);
}

#[tokio::test]
async fn a_batch_the_server_calls_wrong_is_dropped_and_counted_but_a_sign_in_problem_is_kept() {
    for (status, kept) in [
        (422, false),
        (400, false),
        (413, false),
        (401, true),
        (404, true),
    ] {
        let store = shared_store();
        queued(&store, 3);
        let server = serve(Router::new().route(
            &route("phone/hints"),
            post(move || async move {
                (
                    StatusCode::from_u16(status).unwrap(),
                    axum::Json(json!({"detail": {"error": "nope", "message": "Not accepted."}})),
                )
            }),
        ))
        .await;
        let hints = Hints::new(Arc::clone(&store), client_for(&server.url));

        let result = hints.flush(&CancelToken::new()).await;

        if kept {
            assert!(result.is_err(), "{status} is an error to the shell");
            assert_eq!(pending(&store), 3, "{status} keeps the readings");
        } else {
            let summary = result.unwrap();
            assert_eq!((summary.refused, summary.sent), (3, 0), "{status}");
            assert_eq!(summary.refusal.as_deref(), Some("Not accepted."));
            assert_eq!(
                pending(&store),
                0,
                "{status} drops what can never be accepted"
            );
        }
    }
}

#[tokio::test]
async fn the_servers_dropped_count_and_sentence_reach_the_summary() {
    let store = shared_store();
    queued(&store, 4);
    let server = serve(Router::new().route(
        &route("phone/hints"),
        post(|| async {
            axum::Json(json!({"stored": 3, "dropped": 1, "dropped_sentence": "Some photos are not ones this phone may send readings for."}))
        }),
    ))
    .await;
    let hints = Hints::new(Arc::clone(&store), client_for(&server.url));

    let summary = hints.flush(&CancelToken::new()).await.unwrap();

    assert_eq!((summary.stored, summary.dropped), (3, 1));
    assert_eq!(
        summary.dropped_sentence.as_deref(),
        Some("Some photos are not ones this phone may send readings for.")
    );
    assert_eq!(pending(&store), 0, "a dropped reading is not sent again");
}

fn request(n: usize) -> Value {
    json!({
        "memory_id": format!("m{n}"), "facts_revision": n,
        "facts": {"kind": "trip", "period": "June 2026", "days": 5, "places": ["Lisbon"],
                  "people": [], "season": "summer", "events": []},
    })
}

#[tokio::test]
async fn the_title_requests_are_read_page_by_page_for_this_device() {
    let queries = Asked::default();
    async fn page(
        State(queries): State<Asked>,
        Query(q): Query<std::collections::HashMap<String, String>>,
    ) -> axum::Json<Value> {
        let cursor = q.get("cursor").cloned();
        queries
            .lock()
            .unwrap()
            .push((q["device_id"].clone(), cursor.clone()));
        match cursor.as_deref() {
            None => axum::Json(json!({"items": [request(1), request(2)], "next_cursor": "c2"})),
            Some(_) => axum::Json(json!({"items": [request(3)], "next_cursor": null})),
        }
    }
    let server = serve(
        Router::new()
            .route(&route("phone/title_requests"), get(page))
            .with_state(Arc::clone(&queries)),
    )
    .await;
    let titles = Titles::new(client_for(&server.url));

    let all = titles.requests(&CancelToken::new()).await.unwrap();

    assert_eq!(
        all.iter().map(|r| r.memory_id.as_str()).collect::<Vec<_>>(),
        ["m1", "m2", "m3"]
    );
    assert_eq!(all[0].facts.places, ["Lisbon"]);
    assert_eq!(
        *queries.lock().unwrap(),
        [
            (DEVICE.to_owned(), None),
            (DEVICE.to_owned(), Some("c2".to_owned()))
        ]
    );
}

fn draft(n: usize) -> TitleDraftItem {
    TitleDraftItem {
        memory_id: format!("m{n}"),
        facts_revision: 4,
        draft: "Five days in Lisbon".into(),
    }
}

#[tokio::test]
async fn drafts_go_in_batches_of_50_and_the_refusals_come_back_with_their_sentences() {
    let sizes: Arc<Mutex<Vec<usize>>> = Arc::default();
    async fn answer(State(sizes): State<Arc<Mutex<Vec<usize>>>>, body: Bytes) -> axum::Json<Value> {
        let request: Value = serde_json::from_slice(&body).unwrap();
        let items = request["items"].as_array().unwrap();
        sizes.lock().unwrap().push(items.len());
        let first = items[0]["memory_id"].as_str().unwrap().to_owned();
        axum::Json(json!({
            "stored": items.len() - 1,
            "refused": [{"memory_id": first, "code": "title_facts_changed",
                         "sentence": "That memory changed while the title was being written."}],
        }))
    }
    let server = serve(
        Router::new()
            .route(&route("phone/title_drafts"), post(answer))
            .with_state(Arc::clone(&sizes)),
    )
    .await;
    let titles = Titles::new(client_for(&server.url));
    let drafts: Vec<TitleDraftItem> = (0..120).map(draft).collect();

    let outcome = titles
        .send_drafts(&drafts, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(*sizes.lock().unwrap(), [50, 50, 20]);
    assert_eq!(outcome.stored, 117);
    assert_eq!(outcome.refused.len(), 3);
    assert_eq!(outcome.refused[0].code, "title_facts_changed");
}

#[tokio::test]
async fn a_server_with_drafts_off_refuses_with_its_own_words() {
    let server = serve(Router::new().route(
        &route("phone/title_drafts"),
        post(|| async {
            (
                StatusCode::CONFLICT,
                axum::Json(json!({"detail": {"error": "title_drafts_off",
                    "message": "This server does not take title drafts from phones."}})),
            )
        }),
    ))
    .await;
    let titles = Titles::new(client_for(&server.url));

    let refused = titles.send_drafts(&[draft(1)], &CancelToken::new()).await;

    match refused {
        Err(ClientError::Refused { code, message, .. }) => {
            assert_eq!(code, "title_drafts_off");
            assert_eq!(
                message,
                "This server does not take title drafts from phones."
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_draft_is_one_line_of_at_most_80_characters() {
    assert!(check_draft("Five days in Lisbon").is_ok());
    assert!(
        check_draft(&"é".repeat(80)).is_ok(),
        "80 characters, not 80 bytes"
    );
    for (what, text) in [
        ("empty", String::new()),
        ("only spaces", "   ".into()),
        ("81 characters", "x".repeat(81)),
        ("two lines", "Five days\nin Lisbon".into()),
    ] {
        assert!(check_draft(&text).is_err(), "{what} is refused");
    }
}
