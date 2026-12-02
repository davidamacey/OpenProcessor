//! A stub Python API, a running front and a client, for the tests that need real sockets.
//!
//! Every wait in these tests is on an event the test itself causes (a channel, a permit, a
//! connection closing); nothing sleeps to let time pass.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use futures_util::{Stream, StreamExt};
use http::{HeaderMap, StatusCode};
use http_body_util::BodyExt;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use op_api::serve::{ServeConfig, Stopped, serve};
use op_api::settings::{ApiSettings, PY_API_URL};
use op_config::Env;
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpSocket};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

type EventReceiver = mpsc::Receiver<Result<Bytes, Infallible>>;
type BreakableReceiver = mpsc::Receiver<Result<Bytes, std::io::Error>>;

/// What the tests can do to the stub from outside.
pub struct StubControl {
    /// Send server-sent events from `/events`; the first request to `/events` takes the receiver.
    pub events: mpsc::Sender<Result<Bytes, Infallible>>,
    /// `/hold` answers when a permit is added.
    pub hold: Arc<Semaphore>,
    /// How many requests `/hold` has received.
    pub held: Arc<Semaphore>,
    /// How many requests of any path the stub has received.
    pub requests: Arc<AtomicUsize>,
    /// A permit is added each time a `/watch` or `/watch-events` request ends on the stub's side
    /// (its handler or its body is dropped because the connection closed).
    pub cancelled: Arc<Semaphore>,
    /// A permit is added each time a `/watch` or `/watch-events` request has begun.
    pub watching: Arc<Semaphore>,
    /// The body of `/truncate` (an answer that promises 100 bytes): send a piece, then an error.
    pub truncate: mpsc::Sender<Result<Bytes, std::io::Error>>,
    /// The body of `/truncate-chunked` (no length promised): send a piece, then an error.
    pub truncate_chunked: mpsc::Sender<Result<Bytes, std::io::Error>>,
}

#[derive(Clone)]
struct StubState {
    events: Arc<Mutex<Option<EventReceiver>>>,
    hold: Arc<Semaphore>,
    held: Arc<Semaphore>,
    requests: Arc<AtomicUsize>,
    cancelled: Arc<Semaphore>,
    watching: Arc<Semaphore>,
    truncate: Arc<Mutex<Option<BreakableReceiver>>>,
    truncate_chunked: Arc<Mutex<Option<BreakableReceiver>>>,
}

/// What `/echo` saw of a request.
pub async fn echo(request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let bytes = body
        .collect()
        .await
        .map(http_body_util::Collected::to_bytes)
        .unwrap_or_default();
    let mut headers: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, value) in &parts.headers {
        headers
            .entry(name.as_str().to_owned())
            .or_default()
            .push(String::from_utf8_lossy(value.as_bytes()).into_owned());
    }
    let body = json!({
        "method": parts.method.as_str(),
        "target": parts.uri.to_string(),
        "version": format!("{:?}", parts.version),
        "headers": headers,
        "body_len": bytes.len(),
        "body_sum": bytes.iter().map(|b| u64::from(*b)).sum::<u64>(),
    });
    (
        StatusCode::OK,
        [("x-from-upstream", "yes"), ("server", "stub")],
        axum::Json(body),
    )
        .into_response()
}

fn stub_router(state: StubState) -> Router {
    Router::new()
        .route("/echo", any(echo))
        .route("/echo/{*rest}", any(echo))
        .route("/metrics", any(echo))
        .route("/stream-echo", any(stream_echo))
        .route("/events", get(events))
        .route("/hold", get(hold))
        .route("/headers-out", get(headers_out))
        .route("/session-out", get(session_out))
        .route("/accel", get(accel))
        .route("/cors-upstream", get(cors_upstream))
        .route("/status/{code}", any(status))
        .route("/watch", any(watch))
        .route("/watch-upload", any(watch_upload))
        .route("/watch-events", get(watch_events))
        .route("/truncate", get(truncate))
        .route("/truncate-chunked", get(truncate_chunked))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            count_request,
        ))
        .with_state(state)
}

/// Adds a permit to `cancelled` when dropped.
struct CancelSignal(Arc<Semaphore>);

impl Drop for CancelSignal {
    fn drop(&mut self) {
        self.0.add_permits(1);
    }
}

/// Waits for ever: it only ends because the connection closed, which drops the handler.
async fn watch(State(state): State<StubState>) -> Response {
    let _signal = CancelSignal(Arc::clone(&state.cancelled));
    state.watching.add_permits(1);
    std::future::pending::<()>().await;
    StatusCode::OK.into_response()
}

/// Reads the request body to its end or its first error, which is how an upload that is cut off
/// ends on the stub's side.
async fn watch_upload(State(state): State<StubState>, request: Request) -> Response {
    let _signal = CancelSignal(Arc::clone(&state.cancelled));
    state.watching.add_permits(1);
    let mut body = request.into_body().into_data_stream();
    while let Some(Ok(_)) = body.next().await {}
    StatusCode::OK.into_response()
}

/// One event, then silence for ever; the body is dropped when the connection closes.
struct Silent {
    sent: bool,
    _signal: CancelSignal,
}

impl Stream for Silent {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.sent {
            return Poll::Pending;
        }
        self.sent = true;
        Poll::Ready(Some(Ok(Bytes::from_static(b": open\n\n"))))
    }
}

async fn watch_events(State(state): State<StubState>) -> Response {
    state.watching.add_permits(1);
    (
        [("content-type", "text/event-stream")],
        Body::from_stream(Silent {
            sent: false,
            _signal: CancelSignal(Arc::clone(&state.cancelled)),
        }),
    )
        .into_response()
}

/// The answer of `/truncate` and `/truncate-chunked` is what the test sends on the channel: the
/// test sends a piece, reads it on the client side (so the head is out), then sends the error.
async fn truncate(State(state): State<StubState>) -> Response {
    let receiver = state.truncate.lock().ok().and_then(|mut slot| slot.take());
    let Some(receiver) = receiver else {
        return StatusCode::GONE.into_response();
    };
    let mut response = Body::from_stream(ReceiverStream::new(receiver)).into_response();
    response
        .headers_mut()
        .insert("content-length", "100".parse().unwrap());
    response
}

async fn truncate_chunked(State(state): State<StubState>) -> Response {
    let receiver = state
        .truncate_chunked
        .lock()
        .ok()
        .and_then(|mut slot| slot.take());
    let Some(receiver) = receiver else {
        return StatusCode::GONE.into_response();
    };
    Body::from_stream(ReceiverStream::new(receiver)).into_response()
}

async fn count_request(
    State(state): State<StubState>,
    request: Request,
    next: axum::middleware::Next,
) -> Response {
    state.requests.fetch_add(1, Ordering::SeqCst);
    next.run(request).await
}

/// Answers with the request body as it arrives, frame by frame.
async fn stream_echo(request: Request) -> Response {
    Body::from_stream(request.into_body().into_data_stream()).into_response()
}

async fn events(State(state): State<StubState>) -> Response {
    let receiver = state.events.lock().ok().and_then(|mut slot| slot.take());
    let Some(receiver) = receiver else {
        return StatusCode::GONE.into_response();
    };
    (
        [
            ("content-type", "text/event-stream"),
            ("cache-control", "no-cache"),
        ],
        Body::from_stream(ReceiverStream::new(receiver)),
    )
        .into_response()
}

async fn hold(State(state): State<StubState>) -> Response {
    state.held.add_permits(1);
    if let Ok(permit) = state.hold.acquire().await {
        permit.forget();
    }
    "released".into_response()
}

async fn headers_out() -> Response {
    let mut response = "body".into_response();
    let headers = response.headers_mut();
    headers.insert("connection", "x-secret".parse().unwrap());
    headers.insert("x-secret", "1".parse().unwrap());
    headers.insert("keep-alive", "timeout=5".parse().unwrap());
    headers.append("set-cookie", "a=1".parse().unwrap());
    headers.append("set-cookie", "b=2".parse().unwrap());
    response
}

/// What the Python API answers a sign-in: the session cookie and `Cache-Control: no-store`.
async fn session_out() -> Response {
    let mut response = "signed in".into_response();
    let headers = response.headers_mut();
    headers.append(
        "set-cookie",
        "__Host-op_session=t; Secure; HttpOnly; SameSite=Lax; Path=/; Max-Age=60"
            .parse()
            .unwrap(),
    );
    headers.insert("cache-control", "no-store".parse().unwrap());
    response
}

/// What a video route of the Python API answers: an empty body with `X-Accel-Redirect` when the
/// proxy in front said it can serve an internal path, the bytes themselves otherwise.
async fn accel(headers: HeaderMap) -> Response {
    let supported = headers
        .get("x-accel-support")
        .is_some_and(|value| value == "x-accel-redirect");
    if !supported {
        return "streamed by the API".into_response();
    }
    let mut response = Response::new(Body::empty());
    let out = response.headers_mut();
    out.insert(
        "x-accel-redirect",
        "/_op_store/projects/7/seg_00001.m4s".parse().unwrap(),
    );
    out.insert("content-type", "video/mp4".parse().unwrap());
    out.insert("cache-control", "private, max-age=3600".parse().unwrap());
    out.insert(
        "content-disposition",
        "inline; filename=\"a.mp4\"".parse().unwrap(),
    );
    response
}

/// An answer that carries the CORS headers the Python API's middleware would add.
async fn cors_upstream() -> Response {
    let mut response = "cors".into_response();
    let headers = response.headers_mut();
    headers.insert(
        "access-control-allow-origin",
        "http://upstream.test".parse().unwrap(),
    );
    headers.insert("access-control-allow-credentials", "true".parse().unwrap());
    response
}

async fn status(axum::extract::Path(code): axum::extract::Path<u16>) -> Response {
    (StatusCode::from_u16(code).unwrap(), "stub says so").into_response()
}

/// Start a stub Python API on a free loopback port.
pub async fn start_stub() -> (SocketAddr, StubControl) {
    let (events_tx, events_rx) = mpsc::channel(8);
    let hold = Arc::new(Semaphore::new(0));
    let held = Arc::new(Semaphore::new(0));
    let requests = Arc::new(AtomicUsize::new(0));
    let cancelled = Arc::new(Semaphore::new(0));
    let watching = Arc::new(Semaphore::new(0));
    let (truncate_tx, truncate_rx) = mpsc::channel(4);
    let (truncate_chunked_tx, truncate_chunked_rx) = mpsc::channel(4);
    let state = StubState {
        events: Arc::new(Mutex::new(Some(events_rx))),
        hold: Arc::clone(&hold),
        held: Arc::clone(&held),
        requests: Arc::clone(&requests),
        cancelled: Arc::clone(&cancelled),
        watching: Arc::clone(&watching),
        truncate: Arc::new(Mutex::new(Some(truncate_rx))),
        truncate_chunked: Arc::new(Mutex::new(Some(truncate_chunked_rx))),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, stub_router(state)).await });
    (
        addr,
        StubControl {
            events: events_tx,
            hold,
            held,
            requests,
            cancelled,
            watching,
            truncate: truncate_tx,
            truncate_chunked: truncate_chunked_tx,
        },
    )
}

/// A running front.
pub struct Front {
    /// Where it listens.
    pub addr: SocketAddr,
    /// The internal listener of the same front, when it was built with [`op_api::build`] by
    /// [`start_front_with`] (it serves the front's own metrics). Stopped with this one.
    pub internal: Option<Box<Front>>,
    stop: Option<oneshot::Sender<()>>,
    done: Option<tokio::task::JoinHandle<Stopped>>,
}

impl Front {
    /// Send the stop signal and wait for the server to return.
    pub async fn stop(mut self) -> Stopped {
        self.signal_stop();
        self.finished_within().await
    }

    /// Send the stop signal and do not wait.
    pub fn signal_stop(&mut self) {
        if let Some(stop) = self.stop.take() {
            stop.send(()).ok();
        }
        if let Some(internal) = self.internal.as_mut() {
            internal.signal_stop();
        }
    }

    /// Wait for the server to return after a signal.
    pub async fn finished(mut self) -> Stopped {
        self.finished_within().await
    }

    async fn finished_within(&mut self) -> Stopped {
        let done = self.done.take().unwrap();
        let stopped = tokio::time::timeout(Duration::from_secs(45), done)
            .await
            .expect("the front did not return within 45 s of the stop signal")
            .unwrap();
        if let Some(internal) = self.internal.take() {
            Box::pin(internal.finished()).await;
        }
        stopped
    }
}

/// The folders every test front shares: a store with its `landing` folder inside and a sources
/// folder, under the build's scratch folder (`CARGO_TARGET_TMPDIR`), made once.
pub fn shared_folders() -> &'static (PathBuf, PathBuf) {
    static FOLDERS: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    FOLDERS.get_or_init(|| {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("front");
        let (store, sources) = (base.join("store"), base.join("sources"));
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&sources).unwrap();
        (
            std::fs::canonicalize(store).unwrap(),
            std::fs::canonicalize(sources).unwrap(),
        )
    })
}

/// The maintenance file every test front reads: its folder exists and the file does not, so the
/// install is not in maintenance.
pub fn maintenance_file() -> PathBuf {
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("front/maintenance");
    std::fs::create_dir_all(&folder).unwrap();
    folder.join("state.json")
}

/// A loopback address that refuses every connection, and the socket that holds it. A socket that
/// is bound and never told to listen answers a connect with a reset, and while it lives nobody
/// else can bind its port, so nothing can start to listen there between the bind and the test.
/// (Binding a listener and dropping it frees the port for any other process or test.)
pub fn refusing_address() -> (TcpSocket, SocketAddr) {
    let socket = TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = socket.local_addr().unwrap();
    (socket, addr)
}

/// The settings a test front runs with: the upstream at `upstream`, one ExifTool process, the
/// shared folders and the rest as the defaults; `extra` wins.
pub fn settings(upstream: SocketAddr, extra: &[(&str, &str)]) -> ApiSettings {
    let url = format!("http://{upstream}");
    let (store, sources) = shared_folders();
    let mut pairs = vec![
        (PY_API_URL.to_owned(), url),
        (
            "OP_API_INTERNAL_LISTEN".to_owned(),
            "127.0.0.1:0".to_owned(),
        ),
        (
            "OP_STORAGE_URL".to_owned(),
            format!("file://{}", store.display()),
        ),
        (
            "OP_LANDING_ROOT".to_owned(),
            store.join("landing").display().to_string(),
        ),
        ("OP_SOURCE_ROOT".to_owned(), sources.display().to_string()),
        ("OP_EXIFTOOL_POOL_SIZE".to_owned(), "1".to_owned()),
        (
            "OP_MAINTENANCE_FILE".to_owned(),
            maintenance_file().display().to_string(),
        ),
        // the upload disk guard measures the real volume under the temp folder, so a test that is
        // not about the guard must not depend on how full the host disk is
        ("OP_DISK_LOW_PCT".to_owned(), "0".to_owned()),
        ("OP_DISK_CRITICAL_PCT".to_owned(), "0".to_owned()),
    ];
    pairs.extend(
        extra
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
    );
    ApiSettings::from_env(&Env::from_pairs(pairs)).unwrap()
}

/// Start a front in front of `upstream`; `extra` are environment settings.
pub async fn start_front(upstream: SocketAddr, extra: &[(&str, &str)]) -> Front {
    start_front_with(settings(upstream, extra), None).await
}

/// Start a front from settings, optionally with a router built by the test.
pub async fn start_front_with(settings: ApiSettings, router: Option<Router>) -> Front {
    match router {
        Some(router) => serve_router(&settings, router).await,
        None => {
            let built = op_api::build(&settings).await.unwrap();
            let mut front = serve_router(&settings, built.public).await;
            front.internal = Some(Box::new(serve_router(&settings, built.internal).await));
            front
        }
    }
}

/// Start the public and the internal listener of one built front, as the `api` role does.
pub async fn start_both(settings: ApiSettings) -> (Front, Front) {
    let built = op_api::build(&settings).await.unwrap();
    (
        serve_router(&settings, built.public).await,
        serve_router(&settings, built.internal).await,
    )
}

async fn serve_router(settings: &ApiSettings, router: Router) -> Front {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let config = ServeConfig {
        keep_alive: settings.keep_alive,
        shutdown_grace: settings.shutdown_grace,
        max_connections: settings.max_connections,
    };
    let (stop, stopped) = oneshot::channel::<()>();
    let done = tokio::spawn(async move {
        serve(listener, router, config, async {
            stopped.await.ok();
        })
        .await
    });
    Front {
        addr,
        internal: None,
        stop: Some(stop),
        done: Some(done),
    }
}

/// How long one test may take in all. The exchanges inside a test have shorter bounds of their
/// own; this one turns anything that never happens into a failure in seconds, naming the test.
const TEST_DEADLINE: Duration = Duration::from_secs(60);

/// Run one test body, failing it if it takes more than [`TEST_DEADLINE`].
pub async fn bounded(name: &str, body: impl std::future::Future<Output = ()>) {
    tokio::time::timeout(TEST_DEADLINE, body)
        .await
        .unwrap_or_else(|_| {
            panic!("{name}: not finished in {TEST_DEADLINE:?}; something it awaits never happened")
        });
}

/// Wait for the stub to add a permit to `semaphore` (`what` names the event), and take it.
pub async fn permit(semaphore: &Semaphore, what: &str) {
    tokio::time::timeout(Duration::from_secs(20), semaphore.acquire())
        .await
        .unwrap_or_else(|_| panic!("waited 20 s for {what}"))
        .unwrap()
        .forget();
}

/// A client with its own pool.
pub fn client() -> Client<HttpConnector, Body> {
    Client::builder(TokioExecutor::new()).build_http()
}

/// What an answer holds once its body has been read.
pub struct Answer {
    /// The status line.
    pub status: StatusCode,
    /// The headers.
    pub headers: HeaderMap,
    /// The whole body.
    pub body: Bytes,
}

impl Answer {
    /// The body as JSON.
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("{e}: {:?}", self.body))
    }
}

/// Send `request` and read the whole answer, bounded so a hang fails the test.
pub async fn send(request: http::Request<Body>) -> Answer {
    let response = tokio::time::timeout(Duration::from_secs(20), client().request(request))
        .await
        .expect("the front did not answer in time")
        .expect("the request failed");
    let (parts, body) = response.into_parts();
    let body = tokio::time::timeout(Duration::from_secs(20), body.collect())
        .await
        .expect("the body did not end in time")
        .expect("reading the body failed")
        .to_bytes();
    Answer {
        status: parts.status,
        headers: parts.headers,
        body,
    }
}

/// A request to the front at `path`.
pub fn request(front: &Front, method: &str, path: &str) -> http::request::Builder {
    http::Request::builder()
        .method(method)
        .uri(format!("http://{}{path}", front.addr))
}

/// GET `path` on the internal listener of a front made by [`start_front`] and read the answer.
pub async fn get_internal(front: &Front, path: &str) -> Answer {
    let internal = front
        .internal
        .as_ref()
        .expect("a front built with `op_api::build`");
    get_path(internal, path).await
}

/// GET `path` and read the answer.
pub async fn get_path(front: &Front, path: &str) -> Answer {
    send(request(front, "GET", path).body(Body::empty()).unwrap()).await
}
