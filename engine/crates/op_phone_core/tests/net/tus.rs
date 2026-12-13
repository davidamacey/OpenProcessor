//! The tus 1.0 fallback against a small tus server: it resumes from the offset the server holds,
//! sends the upload's headers as tus metadata, and returns the server's `OP-` answer.

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{head, post};
use op_phone_core::client::tus::{CHUNK_BYTES, OnProgress, UploadJob};
use op_phone_core::client::{CancelToken, ClientError};
use op_phone_core::store::assets::UploadRole;
use tempfile::TempDir;

use super::common::{SECRET, client_for, serve};

#[derive(Default)]
struct Tus {
    data: Vec<u8>,
    length: u64,
    log: Vec<String>,
    metadata: String,
    refuse_creation: bool,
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
    let mut out = tus_headers();
    out.insert("upload-offset", HeaderValue::from(tus.data.len()));
    if tus.data.len() as u64 == tus.length {
        out.insert("op-image-id", HeaderValue::from_static("srv-1"));
        out.insert("op-result", HeaderValue::from_static("ingested"));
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
    assert_eq!(outcome.result, "ingested");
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
