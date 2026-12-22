//! The client's rules: what is retried, what is not, what a refusal carries, the credential and
//! the cancel token.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, put};
use op_phone_core::client::{CancelToken, ClientError, Route};
use op_phone_core::wire::{DeviceTokenRequest, PhoneConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::common::{SECRET, client_for, route, serve};

const CONFIG: &str = r#"{"upload_base_url":"https://h.example/phone/v1/uploads/","upload_max_bytes":10,"check_max_items":1000,"verify_max_items":500,"feed_kinds":["photo.v2"],"page_size":1000,"cache_cap_default_bytes":2000000000,"refusals":{},"hints":true,"hint_kinds":["text","aesthetics"],"title_drafts":false}"#;

#[derive(Default)]
struct Hits(AtomicUsize);

fn counted(hits: &Arc<Hits>) -> usize {
    hits.0.load(Ordering::SeqCst)
}

#[tokio::test]
async fn a_503_is_retried_until_the_server_answers_and_carries_the_credential() {
    let hits = Arc::new(Hits::default());
    async fn config(State(hits): State<Arc<Hits>>, headers: HeaderMap) -> impl IntoResponse {
        let n = hits.0.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            headers["authorization"].to_str().unwrap(),
            format!("Bearer {SECRET}")
        );
        if n < 2 {
            return (StatusCode::SERVICE_UNAVAILABLE, "busy").into_response();
        }
        CONFIG.into_response()
    }
    let server = serve(
        Router::new()
            .route(&route("phone/config"), get(config))
            .with_state(Arc::clone(&hits)),
    )
    .await;
    let got: PhoneConfig = client_for(&server.url)
        .config(&CancelToken::new())
        .await
        .unwrap();
    assert_eq!(got.page_size, 1000);
    assert_eq!(counted(&hits), 3, "two 503s, then the answer");
}

#[tokio::test]
async fn a_server_that_keeps_failing_is_given_up_on_after_the_attempts() {
    let hits = Arc::new(Hits::default());
    async fn always(State(hits): State<Arc<Hits>>) -> StatusCode {
        hits.0.fetch_add(1, Ordering::SeqCst);
        StatusCode::SERVICE_UNAVAILABLE
    }
    let server = serve(
        Router::new()
            .route(&route("phone/config"), get(always))
            .with_state(Arc::clone(&hits)),
    )
    .await;
    let error = client_for(&server.url)
        .config(&CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(error, ClientError::Server { status: 503 });
    assert_eq!(counted(&hits), 4, "the policy's four attempts");
}

#[tokio::test]
async fn a_422_is_the_servers_answer_and_is_never_retried() {
    let hits = Arc::new(Hits::default());
    async fn refuse(State(hits): State<Arc<Hits>>) -> impl IntoResponse {
        hits.0.fetch_add(1, Ordering::SeqCst);
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            r#"{"detail":{"error":"sync_type_unknown","message":"This server does not know that kind."}}"#,
        )
    }
    let server = serve(
        Router::new()
            .route(&route("phone/config"), get(refuse))
            .with_state(Arc::clone(&hits)),
    )
    .await;
    let error = client_for(&server.url)
        .config(&CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::Refused {
            status: 422,
            code: "sync_type_unknown".into(),
            message: "This server does not know that kind.".into(),
        }
    );
    assert_eq!(counted(&hits), 1);
}

#[tokio::test]
async fn a_server_that_cannot_be_reached_is_offline_after_the_attempts() {
    // A port nothing listens on: bind, note it, drop the listener.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let started = Instant::now();
    let error = client_for(&url)
        .config(&CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::Offline("The server could not be reached.".into()),
        "the app shows this sentence as it is"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "back-off is capped"
    );
}

#[tokio::test]
async fn an_answer_that_breaks_off_says_the_connection_was_lost() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\n{")
                .await;
        }
    });
    let error = client_for(&url)
        .config(&CancelToken::new())
        .await
        .unwrap_err();
    server.abort();
    assert_eq!(
        error,
        ClientError::Offline("The connection to the server was lost.".into())
    );
}

#[tokio::test]
async fn the_device_code_exchange_is_single_use_and_is_not_repeated() {
    let hits = Arc::new(Hits::default());
    async fn token(State(hits): State<Arc<Hits>>) -> StatusCode {
        hits.0.fetch_add(1, Ordering::SeqCst);
        StatusCode::SERVICE_UNAVAILABLE
    }
    let server = serve(
        Router::new()
            .route("/curation/auth/device/token", axum::routing::post(token))
            .with_state(Arc::clone(&hits)),
    )
    .await;
    let request = DeviceTokenRequest {
        code: "c".repeat(20),
        code_verifier: "v".repeat(43),
    };
    let error = client_for(&server.url)
        .exchange_code(&request, &CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(error, ClientError::Server { status: 503 });
    assert_eq!(counted(&hits), 1, "a repeated code would be refused anyway");
    assert!(!Route::DeviceToken.idempotent());
}

#[tokio::test]
async fn a_pending_pairing_poll_is_the_refusal_with_its_code_and_is_not_repeated() {
    let hits = Arc::new(Hits::default());
    async fn token(State(hits): State<Arc<Hits>>, headers: HeaderMap) -> impl IntoResponse {
        hits.0.fetch_add(1, Ordering::SeqCst);
        // A native app sends neither (RFC 8252 section 8.1); the server exempts these routes from its
        // browser rule because of that, so a client that sent them would hide a real phone's 403.
        if headers.contains_key("origin") || headers.contains_key("sec-fetch-site") {
            return (
                StatusCode::FORBIDDEN,
                r#"{"detail":{"error":"csrf_origin_mismatch","message":"x"}}"#,
            );
        }
        (
            StatusCode::BAD_REQUEST,
            r#"{"detail":{"error":"authorization_pending","message":"Waiting for the computer to approve this phone."}}"#,
        )
    }
    let server = serve(
        Router::new()
            .route(
                "/curation/auth/device/pairing/token",
                axum::routing::post(token),
            )
            .with_state(Arc::clone(&hits)),
    )
    .await;
    let request = DeviceTokenRequest {
        code: "c".repeat(20),
        code_verifier: "v".repeat(43),
    };
    let error = client_for(&server.url)
        .pairing_token(&request, &CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::Refused {
            status: 400,
            code: "authorization_pending".into(),
            message: "Waiting for the computer to approve this phone.".into(),
        }
    );
    assert_eq!(counted(&hits), 1, "the shell decides when to poll again");
    assert!(!Route::PairingToken.idempotent());
    assert!(!Route::PairingClaim.idempotent());
    assert!(Route::PairingPreview.idempotent());
}

#[tokio::test]
async fn a_cancelled_call_returns_at_once_instead_of_waiting_for_the_server() {
    async fn forever() -> StatusCode {
        tokio::time::sleep(Duration::from_secs(60)).await;
        StatusCode::OK
    }
    let server = serve(Router::new().route(&route("phone/devices/{id}"), put(forever))).await;
    let cancel = CancelToken::new();
    let stopper = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        stopper.cancel();
    });
    let report = op_phone_core::wire::DeviceReport {
        name: "n".into(),
        platform: op_phone_core::wire::Platform::Ios,
        os_version: "18".into(),
        app_version: "1".into(),
        backed_up: 0,
        waiting: 0,
        failed: 0,
        last_backup_at: None,
        last_error: None,
        settings: BTreeMap::default(),
        in_flight: 0,
        pass_total: 0,
        pass_state: op_phone_core::wire::PassState::Idle,
        pass_started_at: None,
    };
    let started = Instant::now();
    let error = client_for(&server.url)
        .put_device(&report, &cancel)
        .await
        .unwrap_err();
    assert_eq!(error, ClientError::Cancelled);
    assert!(started.elapsed() < Duration::from_secs(5));
}
