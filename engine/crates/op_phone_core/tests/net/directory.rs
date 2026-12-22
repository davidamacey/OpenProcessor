//! The three calls that come before a library is chosen or after a device is forgotten: the
//! sign-in methods, the libraries a person may pick, and the forgetting of a device.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::{delete, get};
use op_phone_core::client::{CancelToken, ClientError};

use super::common::{DEVICE, LIBRARY, SECRET, client_for, serve};

/// A server that adds a field and a method kind the app has never heard of.
const STATUS: &str = r#"{"setup_required":false,"setup_message":null,"methods":[{"method":"password","label":"Email and password","offered":true,"reason":null,"reason_code":null,"button_text":null,"failure_message":null},{"method":"passkey","label":"Passkey","offered":false,"reason":"Passkeys need HTTPS.","reason_code":"passkey_unavailable"},{"method":"carrier_pigeon","label":"Pigeon","offered":true}],"password_min_length":15,"secure_context":false,"messages":{},"future_field":[1,2]}"#;

#[tokio::test]
async fn auth_status_reads_the_served_methods_and_ignores_fields_it_does_not_know() {
    async fn status() -> impl IntoResponse {
        ([("content-type", "application/json")], STATUS)
    }
    let server = serve(Router::new().route("/curation/auth/status", get(status))).await;

    let got = client_for(&server.url)
        .auth_status(&CancelToken::new())
        .await
        .unwrap();

    assert!(!got.setup_required);
    assert_eq!(got.setup_message, None);
    let labels: Vec<_> = got.methods.iter().map(|m| m.label.as_str()).collect();
    assert_eq!(labels, ["Email and password", "Passkey", "Pigeon"]);
    assert!(got.methods[0].offered && !got.methods[1].offered);
    assert_eq!(
        got.methods[1].reason.as_deref(),
        Some("Passkeys need HTTPS.")
    );
}

#[tokio::test]
async fn a_server_that_needs_setup_says_so_in_its_own_words() {
    async fn status() -> impl IntoResponse {
        (
            [("content-type", "application/json")],
            r#"{"setup_required":true,"setup_message":"Run the setup command on the server.","methods":[]}"#,
        )
    }
    let server = serve(Router::new().route("/curation/auth/status", get(status))).await;
    let got = client_for(&server.url)
        .auth_status(&CancelToken::new())
        .await
        .unwrap();
    assert!(got.setup_required && got.methods.is_empty());
    assert_eq!(
        got.setup_message.as_deref(),
        Some("Run the setup command on the server.")
    );
}

/// The contract's own example of a device, so no second copy of the shape is held here.
fn device_example() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/openapi/library_models.json");
    let models: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    models["components"]["schemas"]["PhoneDevice"]["examples"][0].to_string()
}

type Seen = Arc<Mutex<Vec<HashMap<String, String>>>>;

fn project(slug: &str, kind: &str, writable: bool, selectable: bool) -> String {
    format!(
        r#"{{"slug":"{slug}","display_name":"Name of {slug}","description":"","kind":"{kind}","writable":{writable},"selectable":{selectable},"status":"active","future_field":true}}"#
    )
}

#[tokio::test]
async fn list_libraries_pages_with_the_cursor_and_keeps_only_owned_writable_libraries() {
    let seen: Seen = Seen::default();
    async fn projects(State(seen): State<Seen>, headers: HeaderMap, uri: Uri) -> impl IntoResponse {
        assert_eq!(
            headers["authorization"].to_str().unwrap(),
            format!("Bearer {SECRET}")
        );
        let query: HashMap<String, String> = reqwest::Url::parse(&format!("http://host{uri}"))
            .unwrap()
            .query_pairs()
            .into_owned()
            .collect();
        let page = match query.get("cursor").map(String::as_str) {
            None => format!(
                r#"{{"projects":[{},{}],"next_cursor":"page 2&more=1"}}"#,
                project("family", "library", true, true),
                project("labelling", "workspace", true, true)
            ),
            Some("page 2&more=1") => format!(
                r#"{{"projects":[{},{},{}],"next_cursor":null}}"#,
                project("shared", "library", false, true),
                project("sealed", "library", true, false),
                project("trips", "library", true, true)
            ),
            Some(other) => panic!("unexpected cursor {other}"),
        };
        seen.lock().unwrap().push(query);
        ([("content-type", "application/json")], page)
    }
    let server = serve(
        Router::new()
            .route("/curation/projects", get(projects))
            .with_state(Arc::clone(&seen)),
    )
    .await;

    let got = client_for(&server.url)
        .list_libraries(&CancelToken::new())
        .await
        .unwrap();

    let slugs: Vec<_> = got.iter().map(|l| l.slug.as_str()).collect();
    assert_eq!(slugs, ["family", "trips"]);
    assert_eq!(got[0].display_name, "Name of family");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    for query in seen.iter() {
        assert_eq!(query["selectable"], "true");
        assert_eq!(query["limit"], "200");
    }
}

#[tokio::test]
async fn list_libraries_stops_at_a_cursor_that_never_ends() {
    async fn endless() -> impl IntoResponse {
        (
            [("content-type", "application/json")],
            r#"{"projects":[],"next_cursor":"again"}"#,
        )
    }
    let server = serve(Router::new().route("/curation/projects", get(endless))).await;
    let error = client_for(&server.url)
        .list_libraries(&CancelToken::new())
        .await
        .unwrap_err();
    assert!(matches!(error, ClientError::Protocol(_)), "{error:?}");
}

#[tokio::test]
async fn forget_device_deletes_the_device_row_of_the_named_library() {
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    async fn forget(
        State(seen): State<Arc<Mutex<Vec<String>>>>,
        Path((library, device)): Path<(String, String)>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        assert_eq!(
            headers["authorization"].to_str().unwrap(),
            format!("Bearer {SECRET}")
        );
        seen.lock().unwrap().push(format!("{library}/{device}"));
        ([("content-type", "application/json")], device_example())
    }
    let server = serve(
        Router::new()
            .route(
                "/curation/projects/{library}/library/phone/devices/{device}",
                delete(forget),
            )
            .with_state(Arc::clone(&seen)),
    )
    .await;

    let gone = client_for(&server.url)
        .forget_device("other-library", DEVICE, false, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(gone.device_id, DEVICE);
    assert_eq!(*seen.lock().unwrap(), [format!("other-library/{DEVICE}")]);
    assert_ne!(LIBRARY, "other-library");
}

#[tokio::test]
async fn revoking_the_own_key_is_one_delete_signed_with_that_key() {
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    async fn end(State(seen): State<Arc<Mutex<Vec<String>>>>, headers: HeaderMap) -> StatusCode {
        seen.lock()
            .unwrap()
            .push(headers["authorization"].to_str().unwrap().to_owned());
        StatusCode::NO_CONTENT
    }
    let server = serve(
        Router::new()
            .route("/curation/auth/device/key", delete(end))
            .with_state(Arc::clone(&seen)),
    )
    .await;

    client_for(&server.url)
        .revoke_own_key(&CancelToken::new())
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), [format!("Bearer {SECRET}")]);
}

#[tokio::test]
async fn the_server_is_asked_to_keep_the_key_only_when_the_caller_says_so() {
    let seen: Arc<Mutex<Vec<Option<String>>>> = Arc::default();
    async fn forget(
        State(seen): State<Arc<Mutex<Vec<Option<String>>>>>,
        uri: Uri,
    ) -> impl IntoResponse {
        seen.lock().unwrap().push(uri.query().map(str::to_owned));
        ([("content-type", "application/json")], device_example())
    }
    let server = serve(
        Router::new()
            .route(
                "/curation/projects/{library}/library/phone/devices/{device}",
                delete(forget),
            )
            .with_state(Arc::clone(&seen)),
    )
    .await;
    let client = client_for(&server.url);

    for keep_key in [false, true] {
        client
            .forget_device(LIBRARY, DEVICE, keep_key, &CancelToken::new())
            .await
            .unwrap();
    }

    assert_eq!(
        *seen.lock().unwrap(),
        [None, Some("keep_key=true".to_owned())]
    );
}

#[tokio::test]
async fn forgetting_a_device_the_server_does_not_know_is_its_served_refusal() {
    async fn missing() -> impl IntoResponse {
        (
            StatusCode::NOT_FOUND,
            r#"{"detail":{"error":"device_not_found","message":"This phone is not on the server."}}"#,
        )
    }
    let server = serve(Router::new().route(
        "/curation/projects/{library}/library/phone/devices/{device}",
        delete(missing),
    ))
    .await;
    let error = client_for(&server.url)
        .forget_device(LIBRARY, DEVICE, false, &CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::Refused {
            status: 404,
            code: "device_not_found".into(),
            message: "This phone is not on the server.".into(),
        }
    );
}

#[tokio::test]
async fn a_library_or_device_that_would_change_the_path_is_refused_before_any_call() {
    let client = client_for("http://127.0.0.1:9");
    for (library, device) in [
        ("a/b", DEVICE),
        (LIBRARY, "x?y=1"),
        ("", DEVICE),
        (LIBRARY, ".."),
    ] {
        let error = client
            .forget_device(library, device, false, &CancelToken::new())
            .await
            .unwrap_err();
        assert!(
            matches!(error, ClientError::Protocol(_)),
            "{library} {device}: {error:?}"
        );
    }
}
