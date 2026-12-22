//! The tus 1.0 fallback against a small tus server: it resumes from the offset the server holds,
//! sends the upload's headers as tus metadata, and returns the server's `OP-` answer.

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{head, post};
use op_phone_core::backup::{Backup, BackupError};
use op_phone_core::client::tus::{CHUNK_BYTES, OnProgress, UploadJob};
use op_phone_core::client::{CancelToken, ClientError};
use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{apply_check, check_batch, list_assets, record_hashes};
use op_phone_core::store::Store;
use op_phone_core::store::assets::{
    self, AssetKey, AssetState, LocalAsset, ResourceKind, UploadRole,
};
use op_phone_core::store::uploads::{self, UploadState};
use op_phone_core::wire::{BackupPresence, CheckResult, PhoneConfig};
use tempfile::TempDir;

use super::common::{SECRET, client_for, serve, shared_store};

#[derive(Default)]
struct Tus {
    data: Vec<u8>,
    length: u64,
    log: Vec<String>,
    metadata: String,
    refuse_creation: bool,
    /// The creation answers this instead.
    creation_answer: Option<Answer>,
    /// The `PATCH` that brings the last byte keeps the bytes and answers this.
    last_byte_answer: Option<Answer>,
}

/// A status, a body and a `Retry-After`.
#[derive(Clone, Copy)]
struct Answer(u16, &'static str, Option<u64>);

fn answered(Answer(status, body, retry_after): Answer) -> Response {
    let mut headers = tus_headers();
    if let Some(secs) = retry_after {
        headers.insert("retry-after", HeaderValue::from(secs));
    }
    (StatusCode::from_u16(status).unwrap(), headers, body).into_response()
}

type Shared = Arc<Mutex<Tus>>;

fn tus_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("tus-resumable", HeaderValue::from_static("1.0.0"));
    headers
}

async fn create(State(tus): State<Shared>, headers: HeaderMap) -> impl IntoResponse {
    let mut tus = tus.lock().unwrap();
    assert_eq!(
        headers["authorization"].to_str().unwrap(),
        format!("Bearer {SECRET}")
    );
    if tus.refuse_creation {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            tus_headers(),
            r#"{"detail":{"error":"quota_exceeded","message":"Your library is full."}}"#,
        )
            .into_response();
    }
    if let Some(answer) = tus.creation_answer {
        return answered(answer);
    }
    tus.log.push("POST".into());
    tus.length = headers["upload-length"].to_str().unwrap().parse().unwrap();
    headers["upload-metadata"]
        .to_str()
        .unwrap()
        .clone_into(&mut tus.metadata);
    let mut out = tus_headers();
    out.insert("location", HeaderValue::from_static("/phone/v1/uploads/u1"));
    (StatusCode::CREATED, out).into_response()
}

async fn offset(State(tus): State<Shared>) -> impl IntoResponse {
    let mut tus = tus.lock().unwrap();
    let held = tus.data.len();
    tus.log.push(format!("HEAD:{held}"));
    let mut out = tus_headers();
    out.insert("upload-offset", HeaderValue::from(held));
    out.insert("upload-length", HeaderValue::from(tus.length));
    out.insert("cache-control", HeaderValue::from_static("no-store"));
    (StatusCode::OK, out)
}

async fn append(State(tus): State<Shared>, headers: HeaderMap, body: Bytes) -> impl IntoResponse {
    let mut tus = tus.lock().unwrap();
    assert_eq!(
        headers["content-type"].to_str().unwrap(),
        "application/offset+octet-stream",
        "tus 1.0 PATCH"
    );
    let at: usize = headers["upload-offset"].to_str().unwrap().parse().unwrap();
    tus.log.push(format!("PATCH:{at}"));
    if at != tus.data.len() {
        return (StatusCode::CONFLICT, tus_headers()).into_response();
    }
    tus.data.extend_from_slice(&body);
    if tus.data.len() as u64 == tus.length
        && let Some(answer) = tus.last_byte_answer
    {
        return answered(answer);
    }
    let mut out = tus_headers();
    out.insert("upload-offset", HeaderValue::from(tus.data.len()));
    if tus.data.len() as u64 == tus.length {
        out.insert("op-image-id", HeaderValue::from_static("srv-1"));
        out.insert("op-result", HeaderValue::from_static("accepted"));
    }
    (StatusCode::NO_CONTENT, out).into_response()
}

async fn server(tus: &Shared) -> super::common::Server {
    serve(
        Router::new()
            .route("/phone/v1/uploads/", post(create))
            .route("/phone/v1/uploads/u1", head(offset).patch(append))
            .with_state(Arc::clone(tus)),
    )
    .await
}

fn job(dir: &TempDir, size: usize) -> (UploadJob, Vec<u8>) {
    let data: Vec<u8> = (0..size)
        .map(|i| u8::try_from(i * 31 % 251).unwrap())
        .collect();
    let file = dir.path().join("export.bin");
    std::fs::write(&file, &data).unwrap();
    (
        UploadJob {
            file,
            role: UploadRole::Original,
            sha256: "ab".repeat(32),
            image_id: "img1".into(),
            of_image_id: None,
            local_ref: "L1".into(),
            original_name: None,
        },
        data,
    )
}

#[tokio::test]
async fn an_interrupted_upload_continues_from_the_offset_the_server_holds() {
    let tus: Shared = Arc::default();
    let server = server(&tus).await;
    let dir = TempDir::new().unwrap();
    let (job, data) = job(&dir, CHUNK_BYTES * 2 + 12_345);
    let base = format!("{}/phone/v1/uploads/", server.url);
    let client = client_for(&server.url);

    // The connection is lost after the first chunk is acknowledged.
    let cancel = CancelToken::new();
    let stopper = cancel.clone();
    let stop_after_first: OnProgress = Arc::new(move |offset| {
        if offset >= CHUNK_BYTES as u64 {
            stopper.cancel();
        }
    });
    let error = client
        .tus_upload(&base, &job, Some(stop_after_first), &cancel)
        .await
        .unwrap_err();
    assert_eq!(error, ClientError::Cancelled);
    assert!(
        job.file.with_extension("bin.tus").exists(),
        "the upload's address is kept"
    );

    let outcome = client
        .tus_upload(&base, &job, None, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(outcome.image_id, "srv-1");
    assert_eq!(outcome.result, "accepted");
    let tus = tus.lock().unwrap();
    assert_eq!(tus.data, data, "every byte arrived, once");
    assert_eq!(
        tus.log.iter().filter(|l| *l == "POST").count(),
        1,
        "one upload was created"
    );
    // The second run asked where the server was, then sent from there.
    let last_head = tus
        .log
        .iter()
        .rposition(|l| l.starts_with("HEAD:"))
        .unwrap();
    let held = tus.log[last_head].trim_start_matches("HEAD:").to_owned();
    assert_eq!(
        tus.log[last_head + 1],
        format!("PATCH:{held}"),
        "{:?}",
        tus.log
    );
    assert!(held.parse::<usize>().unwrap() >= CHUNK_BYTES);
    assert!(!job.file.with_extension("bin.tus").exists());
}

#[tokio::test]
async fn the_creation_carries_the_uploads_headers_as_tus_metadata() {
    let tus: Shared = Arc::default();
    let server = server(&tus).await;
    let dir = TempDir::new().unwrap();
    let (mut job, _) = job(&dir, 1000);
    job.role = UploadRole::Motion;
    job.of_image_id = Some("orig".into());
    client_for(&server.url)
        .tus_upload(
            &format!("{}/phone/v1/uploads/", server.url),
            &job,
            None,
            &CancelToken::new(),
        )
        .await
        .unwrap();
    let metadata = tus.lock().unwrap().metadata.clone();
    // Values are base64 (tus 1.0 creation): `motion`, `orig`, the library and the device.
    for expected in [
        "OP-Role bW90aW9u",
        "OP-Of b3JpZw==",
        "OP-Library bGli",
        "OP-Device NmYxYzJkM2UtNGE1Yi00YzZkLThlN2YtOWEwYjFjMmQzZTRm",
        "OP-Local-Ref TDE=",
        "OP-Sha256 ",
    ] {
        assert!(metadata.contains(expected), "{expected} not in {metadata}");
    }
}

#[tokio::test]
async fn a_refusal_of_the_creation_is_the_servers_served_answer() {
    let tus: Shared = Arc::new(Mutex::new(Tus {
        refuse_creation: true,
        ..Tus::default()
    }));
    let server = server(&tus).await;
    let dir = TempDir::new().unwrap();
    let (job, _) = job(&dir, 1000);
    let error = client_for(&server.url)
        .tus_upload(
            &format!("{}/phone/v1/uploads/", server.url),
            &job,
            None,
            &CancelToken::new(),
        )
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::Refused {
            status: 413,
            code: "quota_exceeded".into(),
            message: "Your library is full.".into()
        }
    );
}

/// One photo `L1`, hashed and queued for upload.
fn queued(store: &Mutex<Store>) -> AssetKey {
    let mut store = store.lock().unwrap();
    let key = AssetKey {
        local_ref: "L1".into(),
        kind: ResourceKind::Photo,
    };
    let listed = [LocalAsset {
        key: key.clone(),
        modified_ms: 1,
        size: Some(1000),
        created_ms: 1,
        original_name: None,
    }];
    list_assets(&mut store, &listed).unwrap();
    let hashes = FileHashes {
        size: 1000,
        sha256: "ab".repeat(32),
        imohash: "cd".repeat(16),
        image_id: "img1".into(),
    };
    record_hashes(&mut store, &key, &hashes).unwrap();
    let asked = check_batch(&store).unwrap();
    let results: Vec<CheckResult> = asked
        .iter()
        .map(|item| CheckResult {
            item_ref: item.item_ref.clone(),
            state: BackupPresence::Absent,
        })
        .collect();
    apply_check(&mut store, &asked, &results).unwrap();
    key
}

const NOW: i64 = 1_000_000;

/// The backup's tus upload of the queued photo against `tus`: the error, the store and the sidecar.
async fn refused_backup(tus: Tus) -> (BackupError, Arc<Mutex<Store>>, AssetKey, bool) {
    let tus: Shared = Arc::new(Mutex::new(tus));
    let server = server(&tus).await;
    let dir = TempDir::new().unwrap();
    let (job, _) = job(&dir, 1000);
    let store = shared_store();
    let key = queued(&store);
    let config = PhoneConfig {
        upload_base_url: format!("{}/phone/v1/uploads/", server.url),
        upload_max_bytes: 1 << 30,
        check_max_items: 1000,
        verify_max_items: 500,
        feed_kinds: vec![],
        page_size: 1000,
        cache_cap_default_bytes: 1 << 30,
        refusals: std::collections::BTreeMap::new(),
        hints: false,
        hint_kinds: vec![],
        title_drafts: false,
    };
    let error = Backup::new(Arc::clone(&store), client_for(&server.url))
        .tus_upload(&config, &key, &job.file, NOW, None, &CancelToken::new())
        .await
        .unwrap_err();
    let kept = job.file.with_extension("bin.tus").exists();
    (error, store, key, kept)
}

#[tokio::test]
async fn a_busy_server_makes_the_upload_wait_as_asked_without_a_failure() {
    let (error, store, key, _) = refused_backup(Tus {
        creation_answer: Some(Answer(
            503,
            r#"{"detail":{"error":"processing_backlog","message":"Still busy."}}"#,
            Some(60),
        )),
        ..Tus::default()
    })
    .await;

    assert!(
        matches!(
            error,
            BackupError::Client(ClientError::Server { status: 503 })
        ),
        "{error:?}"
    );
    let row = uploads::get(store.lock().unwrap().conn(), &key)
        .unwrap()
        .unwrap();
    assert_eq!(
        (row.state, row.attempts, row.next_attempt_at),
        (UploadState::Queued, 0, NOW + 60)
    );
}

#[tokio::test]
async fn a_failed_server_is_a_server_error_with_a_counted_failure() {
    let (error, store, key, _) = refused_backup(Tus {
        creation_answer: Some(Answer(500, "boom", None)),
        ..Tus::default()
    })
    .await;

    assert!(
        matches!(
            error,
            BackupError::Client(ClientError::Server { status: 500 })
        ),
        "{error:?}"
    );
    let row = uploads::get(store.lock().unwrap().conn(), &key)
        .unwrap()
        .unwrap();
    assert_eq!(row.attempts, 1);
    assert_eq!(row.last_code.as_deref(), Some("server"));
}

#[tokio::test]
async fn a_digest_mismatch_sends_the_resource_back_to_be_read_again() {
    let (error, store, key, sidecar_kept) = refused_backup(Tus {
        last_byte_answer: Some(Answer(
            422,
            r#"{"detail":{"error":"digest_mismatch","message":"The file changed."}}"#,
            None,
        )),
        ..Tus::default()
    })
    .await;

    assert!(
        matches!(
            &error,
            BackupError::Client(ClientError::Refused { code, .. }) if code == "digest_mismatch"
        ),
        "{error:?}"
    );
    let store = store.lock().unwrap();
    let row = assets::get(store.conn(), &key).unwrap().unwrap();
    assert_eq!(row.state, AssetState::New, "exported and hashed again");
    assert_eq!(row.sha256, None);
    assert!(uploads::get(store.conn(), &key).unwrap().is_none());
    assert!(
        !sidecar_kept,
        "an upload the server refused is not continued"
    );
}
