//! A fake of the two Python calls the upload route makes (`INTERFACE.md` sections 4.1 and 4.2),
//! and a multipart body builder. The project `p<number>` has the project key `<number>`;
//! `missing` is unknown, and the slugs of [`REFUSED_SLUGS`] get the refusal named with them.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Path, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use http::StatusCode;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

/// How the fake answers `uploaded`.
#[derive(Clone, Copy)]
pub enum Mode {
    /// 200 with one successful result per photo.
    Ok,
    /// 503 with a detail, a code and no photo row written.
    Unavailable,
    /// 500.
    Error,
    /// 409 with a JSON body of Python's own (a refusal the client can act on).
    Refused,
}

/// What the test can see and do.
pub struct Control {
    /// The body of every `uploaded` call, in arrival order.
    pub uploaded: Arc<Mutex<Vec<Value>>>,
    /// A permit is added when an `uploaded` call has arrived.
    pub arrived: Arc<Semaphore>,
    /// `uploaded` answers when it gets a permit here; start with `Semaphore::new(1 << 20)` to never
    /// wait.
    pub gate: Arc<Semaphore>,
    /// When set, `Mode::Ok` answers this instead of one success per photo.
    pub answer: Arc<Mutex<Option<Value>>>,
}

#[derive(Clone)]
struct Fake {
    mode: Mode,
    control: Arc<Control>,
}

/// The built-in library the core routes use, and its project key in the fake.
pub const CORE_SLUG: &str = "core";
/// The key the fake gives [`CORE_SLUG`].
pub const CORE_KEY: i64 = 4242;

/// The body of the 404 for an unknown project.
pub fn not_found_body() -> Value {
    json!({"detail": "Project 'missing' not found"})
}

/// The body of the 409 that `Mode::Refused` answers to `uploaded`.
pub fn uploaded_refusal_body() -> Value {
    json!({"detail": "The project is being deleted", "code": "project_deleting"})
}

/// Slugs the lookup refuses, with the status each gets: a project being deleted (409), a status
/// that is neither 404 nor 409 (422), and one that is a server error (500).
pub const REFUSED_SLUGS: [(&str, StatusCode); 3] = [
    ("deleting", StatusCode::CONFLICT),
    ("malformed", StatusCode::UNPROCESSABLE_ENTITY),
    ("broken", StatusCode::INTERNAL_SERVER_ERROR),
];

/// The body of the refusal of `slug` in [`REFUSED_SLUGS`].
pub fn refusal_body(slug: &str) -> Value {
    json!({"detail": format!("Project '{slug}' is refused"), "code": "project_refused"})
}

async fn project(Path(slug): Path<String>) -> Response {
    if let Some((_, status)) = REFUSED_SLUGS.iter().find(|(name, _)| *name == slug) {
        return (*status, axum::Json(refusal_body(&slug))).into_response();
    }
    if slug == CORE_SLUG {
        return axum::Json(json!({"project_key": CORE_KEY})).into_response();
    }
    match slug.strip_prefix('p').and_then(|n| n.parse::<i64>().ok()) {
        Some(key) => axum::Json(json!({"project_key": key})).into_response(),
        None => (StatusCode::NOT_FOUND, axum::Json(not_found_body())).into_response(),
    }
}

async fn uploaded(State(fake): State<Fake>, axum::Json(body): axum::Json<Value>) -> Response {
    fake.control.uploaded.lock().unwrap().push(body.clone());
    fake.control.arrived.add_permits(1);
    fake.control.gate.acquire().await.unwrap().forget();
    match fake.mode {
        Mode::Ok => {
            let scripted = fake.control.answer.lock().unwrap().clone();
            axum::Json(scripted.unwrap_or_else(|| ok_answer(&body))).into_response()
        }
        Mode::Unavailable => (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"detail": "the engine is down", "code": "engine_unavailable"})),
        )
            .into_response(),
        Mode::Error => (StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response(),
        Mode::Refused => {
            (StatusCode::CONFLICT, axum::Json(uploaded_refusal_body())).into_response()
        }
    }
}

/// What the fake answers for `request`: a success per photo, its `image_id` `img<index>`.
pub fn ok_answer(request: &Value) -> Value {
    let photos = request["photos"].as_array().unwrap();
    let results: Vec<Value> = photos
        .iter()
        .map(|p| {
            json!({
                "status": "success",
                "image_id": format!("img{}", p["index"]),
                "image_path": p["key"],
                "imohash": p["imohash"],
                "source_identifier": p["identifier"],
            })
        })
        .collect();
    json!({"results": results, "summary": {"successful": photos.len()}})
}

/// Start the fake on a free loopback port.
pub async fn start(mode: Mode) -> (SocketAddr, Arc<Control>) {
    let control = Arc::new(Control {
        uploaded: Arc::default(),
        arrived: Arc::new(Semaphore::new(0)),
        gate: Arc::new(Semaphore::new(1 << 20)),
        answer: Arc::default(),
    });
    let fake = Fake {
        mode,
        control: Arc::clone(&control),
    };
    let router = Router::new()
        .route("/internal/ingest/v1/projects/{slug}", get(project))
        .route("/internal/ingest/v1/uploaded", post(uploaded))
        .with_state(fake);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await });
    (addr, control)
}

/// One part of a form.
#[derive(Clone, Copy)]
pub enum Part<'a> {
    /// A text field.
    Text(&'a str, &'a str),
    /// A file field named `images`.
    File(&'a str, &'a [u8]),
    /// A file in the field named first (the core `image`), with the file name second.
    FileIn(&'a str, &'a str, &'a [u8]),
}

/// The boundary of every body this module builds.
pub const BOUNDARY: &str = "----op-test-boundary";

/// The head of one part, up to the first byte of its content.
pub fn part_head(part: &Part<'_>) -> String {
    match part {
        Part::Text(name, _) => {
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
        }
        Part::FileIn(field, filename, _) => format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{field}\"; \
             filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n"
        ),
        Part::File(filename, _) => format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"images\"; \
             filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n"
        ),
    }
}

/// The body of a form with `parts` in the order given.
pub fn multipart(parts: &[Part<'_>]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(part_head(part).as_bytes());
        match part {
            Part::Text(_, value) => body.extend_from_slice(value.as_bytes()),
            Part::File(_, data) | Part::FileIn(_, _, data) => body.extend_from_slice(data),
        }
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}
