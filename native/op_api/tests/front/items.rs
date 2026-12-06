//! The item handling every photo-path call shares, through a test route over `run_items`.

#![expect(
    clippy::large_futures,
    reason = "a test drives a whole router and store in one future, awaited once on the test thread"
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use http::StatusCode;
use op_api::errors::ApiError;
use op_api::photo_path::items::{Call, MAX_ITEMS, on_blocking, run_items};
use op_api::photo_path::wire::{ErrorKind, ItemError, ItemResults};
use op_api::state::AppState;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::support::{bounded, request, send, settings, start_front_with};

const LIMIT: usize = 3;
const UNUSED_UPSTREAM: &str = "127.0.0.1:9";

#[derive(Clone)]
struct Probe {
    state: AppState,
    now: Arc<AtomicUsize>,
    most: Arc<AtomicUsize>,
}

#[derive(Deserialize)]
struct Keys {
    keys: Vec<String>,
}

/// Items `landing/1/<n>` finish in reverse order of `n` (they yield `20 - n` times), so a result
/// list in input order proves the order is kept and not the order of finishing.
async fn probe(
    State(p): State<Probe>,
    Json(body): Json<Keys>,
) -> Result<Json<ItemResults>, ApiError> {
    run_items(&p.state, Call::new("probe"), &body.keys, |key| {
        let (now, most) = (Arc::clone(&p.now), Arc::clone(&p.most));
        async move {
            let name = key.as_str().rsplit('/').next().unwrap_or("").to_owned();
            match name.as_str() {
                "missing" => Err(ItemError::new(ErrorKind::NotFound, "no such file")),
                "panics" => on_blocking(|| -> Value { panic!("file work bug") }).await,
                n => {
                    let n: usize = n.parse().unwrap();
                    let inside = now.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(inside, Ordering::SeqCst);
                    for _ in 0..(20 - n) {
                        tokio::task::yield_now().await;
                    }
                    now.fetch_sub(1, Ordering::SeqCst);
                    let twice = on_blocking(move || n * 2).await?;
                    Ok(json!({"key": key.as_str(), "twice": twice}))
                }
            }
        }
    })
    .await
}

async fn serve_probe() -> (crate::support::Front, Probe) {
    let settings = settings(
        UNUSED_UPSTREAM.parse().unwrap(),
        &[("OP_PHOTO_PATH_BLOCKING", "3")],
    );
    let state = AppState::new(&settings).await.unwrap();
    assert_eq!(state.blocking_limit, LIMIT);
    let p = Probe {
        state,
        now: Arc::default(),
        most: Arc::default(),
    };
    let router = Router::new()
        .route("/probe", post(probe))
        .with_state(p.clone());
    (start_front_with(settings, Some(router)).await, p)
}

async fn call(front: &crate::support::Front, keys: &[String]) -> crate::support::Answer {
    send(
        request(front, "POST", "/probe")
            .header("content-type", "application/json")
            .body(Body::from(json!({ "keys": keys }).to_string()))
            .unwrap(),
    )
    .await
}

fn landing(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| format!("landing/1/{n}")).collect()
}

#[tokio::test]
async fn items_come_back_in_input_order_with_errors_in_place_and_bounded_concurrency() {
    bounded("items_in_order", async {
        let (front, p) = serve_probe().await;
        let mut keys = landing(&["0", "1", "2", "3", "4", "5", "6", "7"]);
        keys.insert(2, "nowhere/x".to_owned());
        keys.insert(4, "landing/1/missing".to_owned());
        keys.push("landing/1/panics".to_owned());
        let answer = call(&front, &keys).await;
        assert_eq!(answer.status, StatusCode::OK);
        let results = answer.json()["results"].as_array().unwrap().clone();
        assert_eq!(results.len(), keys.len());
        for (i, (key, entry)) in keys.iter().zip(&results).enumerate() {
            match (key.as_str(), i) {
                ("nowhere/x", _) => {
                    assert_eq!(entry["key"], key.as_str());
                    assert_eq!(entry["error"]["kind"], "bad_key", "{entry}");
                }
                ("landing/1/missing", _) => {
                    assert_eq!(entry["error"]["kind"], "not_found", "{entry}");
                }
                ("landing/1/panics", _) => {
                    assert_eq!(entry["error"]["kind"], "failed", "{entry}");
                    assert_eq!(entry["key"], key.as_str());
                }
                _ => {
                    assert_eq!(entry["key"], key.as_str(), "{entry}");
                    let n: u64 = key.rsplit('/').next().unwrap().parse().unwrap();
                    assert_eq!(entry["twice"], n * 2);
                }
            }
        }
        let most = p.most.load(Ordering::SeqCst);
        assert!(
            (2..=LIMIT).contains(&most),
            "at most {LIMIT} in work, saw {most}"
        );
        front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn more_than_512_keys_is_a_422_and_the_call_is_counted_once_as_rejected() {
    bounded("more_than_512", async {
        let (front, p) = serve_probe().await;
        let keys: Vec<String> = (0..=MAX_ITEMS).map(|_| "landing/1/0".to_owned()).collect();
        let answer = call(&front, &keys).await;
        assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(answer.json()["detail"][0]["loc"], json!(["body", "keys"]));
        let metrics = p.state.metrics.render().unwrap();
        assert!(
            metrics.contains("photo_path_calls_total{call=\"probe\",outcome=\"rejected\"} 1"),
            "{metrics}"
        );
        let exactly = call(&front, &keys[..MAX_ITEMS]).await;
        assert_eq!(exactly.status, StatusCode::OK);
        front.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_is_counted_once_by_how_it_ended() {
    bounded("counted_once", async {
        let (front, p) = serve_probe().await;
        call(&front, &landing(&["0", "1", "2"])).await;
        let metrics = p.state.metrics.render().unwrap();
        assert!(
            metrics.contains("photo_path_calls_total{call=\"probe\",outcome=\"ok\"} 1"),
            "{metrics}"
        );
        assert!(!metrics.contains("outcome=\"item_errors\""), "{metrics}");
        call(&front, &landing(&["0", "missing", "2"])).await;
        let metrics = p.state.metrics.render().unwrap();
        for line in [
            "photo_path_calls_total{call=\"probe\",outcome=\"ok\"} 1",
            "photo_path_calls_total{call=\"probe\",outcome=\"item_errors\"} 1",
        ] {
            assert!(metrics.contains(line), "{line}: {metrics}");
        }
        front.stop().await;
    })
    .await;
}
