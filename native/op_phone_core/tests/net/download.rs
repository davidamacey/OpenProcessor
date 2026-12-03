//! The download of originals and members: resume by `Range`, a server that ignores it, a size that
//! does not add up, a cancel that keeps the half file, and the media request a player makes itself.

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use axum::routing::get;
use op_phone_core::cache::Variant;
use op_phone_core::client::CancelToken;
use op_phone_core::client::ClientError;
use op_phone_core::client::download::{MediaPart, Progress};
use op_phone_core::client::library::LibraryError;
use tokio_stream::StreamExt;

use super::common::{SECRET, route, serve};
use super::library::fixture;

/// What the listener was told: bytes so far and the total.
type Heard = (u64, Option<u64>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// Honour `Range`.
    Plain,
    /// The first answer ends at half of the file with a broken connection; later ones are plain.
    CutFirst,
    /// The first answer is cut at half, later ones ignore `Range`.
    CutThenIgnore,
    /// A `206` that says the file is longer than the bytes it sends.
    Short,
    /// The first answer sends one chunk and then waits for ever; later ones are plain.
    StallFirst,
    /// A request with a `Range` is answered `416`; one without is plain.
    RangeNotSatisfiable,
    /// A `206` for another start than asked.
    WrongStart,
}

#[derive(Clone)]
struct Origin {
    data: Arc<Vec<u8>>,
    mode: Mode,
    ranges: Arc<Mutex<Vec<Option<String>>>>,
    calls: Arc<AtomicUsize>,
}

impl Origin {
    fn new(mode: Mode, len: usize) -> Self {
        let data = (0..len)
            .map(|i| u8::try_from(i * 31 % 251).unwrap())
            .collect();
        Self {
            data: Arc::new(data),
            mode,
            ranges: Arc::default(),
            calls: Arc::default(),
        }
    }

    fn seen(&self) -> Vec<Option<String>> {
        self.ranges.lock().unwrap().clone()
    }
}

fn start_of(range: Option<&str>) -> Option<usize> {
    range?
        .strip_prefix("bytes=")?
        .strip_suffix('-')?
        .parse()
        .ok()
}

fn answer(
    status: StatusCode,
    content_range: Option<String>,
    declared: usize,
    body: Body,
) -> Response {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(declared));
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("video/quicktime"),
    );
    if let Some(range) = content_range {
        headers.insert(
            header::CONTENT_RANGE,
            HeaderValue::from_str(&range).unwrap(),
        );
    }
    response
}

fn whole(data: &[u8]) -> Response {
    answer(StatusCode::OK, None, data.len(), Body::from(data.to_vec()))
}

fn partial(data: &[u8], from: usize) -> Response {
    let rest = data[from..].to_vec();
    let range = format!("bytes {from}-{}/{}", data.len() - 1, data.len());
    answer(
        StatusCode::PARTIAL_CONTENT,
        Some(range),
        rest.len(),
        Body::from(rest),
    )
}

/// The first `keep` bytes of the answer, then a broken connection (or silence).
fn broken(data: &[u8], from: usize, keep: usize, silent: bool) -> Response {
    let first = Bytes::copy_from_slice(&data[from..from + keep]);
    let stream = tokio_stream::iter([0, 1]).then(move |n| {
        let first = first.clone();
        async move {
            if n == 0 {
                Ok(first)
            } else if silent {
                std::future::pending::<()>().await;
                Ok(Bytes::new())
            } else {
                tokio::time::sleep(Duration::from_millis(100)).await;
                Err(io::Error::other("the network went away"))
            }
        }
    });
    let (status, range) = if from == 0 {
        (StatusCode::OK, None)
    } else {
        (
            StatusCode::PARTIAL_CONTENT,
            Some(format!("bytes {from}-{}/{}", data.len() - 1, data.len())),
        )
    };
    answer(status, range, data.len() - from, Body::from_stream(stream))
}

async fn original(State(origin): State<Origin>, headers: HeaderMap) -> Response {
    let range = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    origin.ranges.lock().unwrap().push(range.clone());
    let call = origin.calls.fetch_add(1, Ordering::SeqCst);
    let data = origin.data.as_slice();
    let from = start_of(range.as_deref());
    match (origin.mode, from) {
        (Mode::CutFirst, None) if call == 0 => broken(data, 0, data.len() / 2, false),
        (Mode::CutThenIgnore, _) if call == 0 => broken(data, 0, data.len() / 2, false),
        (Mode::StallFirst, None) if call == 0 => broken(data, 0, data.len() / 2, true),
        (Mode::CutThenIgnore, _) => whole(data),
        (Mode::Short, _) => answer(
            StatusCode::PARTIAL_CONTENT,
            Some(format!("bytes 0-{}/{}", data.len() / 2 - 1, data.len() * 2)),
            data.len() / 2,
            Body::from(data[..data.len() / 2].to_vec()),
        ),
        (Mode::RangeNotSatisfiable, Some(_)) => {
            let mut response = Response::new(Body::empty());
            *response.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
            response
        }
        (Mode::WrongStart, Some(from)) => {
            let mut response = partial(data, from);
            response.headers_mut().insert(
                header::CONTENT_RANGE,
                HeaderValue::from_str(&format!("bytes 0-{}/{}", data.len() - 1, data.len()))
                    .unwrap(),
            );
            response
        }
        (_, Some(from)) => partial(data, from),
        (_, None) => whole(data),
    }
}

async fn origin_server(mode: Mode, len: usize) -> (super::common::Server, Origin) {
    let origin = Origin::new(mode, len);
    let server = serve(
        Router::new()
            .route(&route("phone/photos/{id}/original"), get(original))
            .route(&route("phone/photos/{id}/members/{role}"), get(original))
            .with_state(origin.clone()),
    )
    .await;
    (server, origin)
}

fn part_file(f: &super::library::Fixture, id: &str, part: MediaPart) -> std::path::PathBuf {
    f.originals.partial_path(part.variant(), id).unwrap()
}

#[tokio::test]
async fn a_cut_at_half_resumes_with_a_range_and_the_file_equals_the_source() {
    let (server, origin) = origin_server(Mode::CutFirst, 300_000).await;
    let f = fixture(&server.url);

    let file = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(std::fs::read(&file.path).unwrap(), *origin.data);
    assert_eq!(file.size_bytes, 300_000);
    assert_eq!(file.content_type.as_deref(), Some("video/quicktime"));
    let seen = origin.seen();
    assert_eq!(seen[0], None);
    let resumed = start_of(seen[1].as_deref()).expect("the second request names a start");
    assert!(resumed > 0 && resumed <= 150_000, "{seen:?}");
    assert!(
        !part_file(&f, "p1", MediaPart::Original).exists(),
        "the part file became the file"
    );
    assert_eq!(
        f.originals.content_type(Variant::Original, "p1").as_deref(),
        Some("video/quicktime")
    );
}

#[tokio::test]
async fn a_server_that_ignores_range_still_gives_the_right_file() {
    let (server, origin) = origin_server(Mode::CutThenIgnore, 200_000).await;
    let f = fixture(&server.url);
    let file = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap();
    assert_eq!(std::fs::read(&file.path).unwrap(), *origin.data);
    assert_eq!(origin.seen().len(), 2, "the whole file again after the cut");
}

#[tokio::test]
async fn a_size_that_does_not_add_up_fails_and_removes_the_part_file() {
    let (server, _) = origin_server(Mode::Short, 100_000).await;
    let f = fixture(&server.url);
    let error = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap_err();
    assert!(
        matches!(&error, LibraryError::Client(ClientError::Protocol(_))),
        "{error:?}"
    );
    assert!(!part_file(&f, "p1", MediaPart::Original).exists());
    assert!(f.originals.get(Variant::Original, "p1").unwrap().is_none());
}

#[tokio::test]
async fn a_range_answered_with_another_start_fails_and_removes_the_part_file() {
    let (server, _) = origin_server(Mode::WrongStart, 100_000).await;
    let f = fixture(&server.url);
    std::fs::write(part_file(&f, "p1", MediaPart::Original), vec![1_u8; 10]).unwrap();
    let error = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap_err();
    assert!(
        matches!(&error, LibraryError::Client(ClientError::Protocol(_))),
        "{error:?}"
    );
    assert!(!part_file(&f, "p1", MediaPart::Original).exists());
}

#[tokio::test]
async fn a_416_removes_the_part_file_and_starts_again_once() {
    let (server, origin) = origin_server(Mode::RangeNotSatisfiable, 50_000).await;
    let f = fixture(&server.url);
    std::fs::write(part_file(&f, "p1", MediaPart::Motion), vec![9_u8; 80_000]).unwrap();
    let file = f
        .calls
        .original("p1", MediaPart::Motion, None, &CancelToken::new())
        .await
        .unwrap();
    assert_eq!(std::fs::read(&file.path).unwrap(), *origin.data);
    let seen = origin.seen();
    assert_eq!(seen.len(), 2);
    assert!(seen[0].is_some() && seen[1].is_none(), "{seen:?}");
}

#[tokio::test]
async fn a_cancel_mid_body_leaves_a_part_file_the_next_call_continues() {
    let (server, origin) = origin_server(Mode::StallFirst, 200_000).await;
    let f = fixture(&server.url);
    let token = CancelToken::new();
    let stopper = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(400)).await;
        stopper.cancel();
    });
    let outcome = tokio::time::timeout(
        Duration::from_secs(10),
        f.calls.original("p1", MediaPart::Original, None, &token),
    )
    .await
    .expect("the cancel ended the call");
    assert!(
        matches!(outcome, Err(LibraryError::Client(ClientError::Cancelled))),
        "{outcome:?}"
    );
    let kept = std::fs::metadata(part_file(&f, "p1", MediaPart::Original))
        .unwrap()
        .len();
    assert_eq!(kept, 100_000, "the first half is on disk");

    let file = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap();
    assert_eq!(std::fs::read(&file.path).unwrap(), *origin.data);
    assert_eq!(
        origin.seen().last().unwrap().as_deref(),
        Some("bytes=100000-")
    );
}

#[tokio::test]
async fn the_listener_hears_once_per_mebibyte_and_at_the_end_and_a_cached_file_needs_no_request() {
    let len = 2_621_440 + 7;
    let (server, origin) = origin_server(Mode::Plain, len).await;
    let f = fixture(&server.url);
    let told: Arc<Mutex<Vec<Heard>>> = Arc::default();
    let sink = Arc::clone(&told);
    let progress: Progress = Arc::new(move |done, total| sink.lock().unwrap().push((done, total)));

    f.calls
        .original(
            "p1",
            MediaPart::Original,
            Some(progress),
            &CancelToken::new(),
        )
        .await
        .unwrap();

    let heard = told.lock().unwrap().clone();
    let told = heard;
    assert_eq!(*told.last().unwrap(), (len as u64, Some(len as u64)));
    assert!(told.len() <= 3 + 1, "{told:?}");
    assert!(told.windows(2).all(|w| w[1].0 > w[0].0), "{told:?}");
    for pair in told.windows(2).take(told.len().saturating_sub(2)) {
        assert!(pair[1].0 - pair[0].0 >= 1 << 20, "{told:?}");
    }

    let again = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap();
    assert_eq!(again.size_bytes, len as u64);
    assert_eq!(
        origin.calls.load(Ordering::SeqCst),
        1,
        "the second call came from the cache"
    );
}

#[tokio::test]
async fn a_second_download_of_the_same_part_while_one_runs_is_refused() {
    let (server, _) = origin_server(Mode::StallFirst, 100_000).await;
    let f = fixture(&server.url);
    let token = CancelToken::new();
    let running = {
        let calls = f.calls.clone();
        let token = token.clone();
        tokio::spawn(async move {
            calls
                .original("p1", MediaPart::Original, None, &token)
                .await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    let error = f
        .calls
        .original("p1", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap_err();
    assert!(
        matches!(&error, LibraryError::Client(ClientError::Protocol(m)) if m.contains("already downloading")),
        "{error:?}"
    );
    token.cancel();
    let _ = running.await;
}

#[tokio::test]
async fn a_photo_not_held_is_gone_for_the_original_and_the_media_request() {
    let (server, origin) = origin_server(Mode::Plain, 10).await;
    let f = fixture(&server.url);
    let error = f
        .calls
        .original("nope", MediaPart::Original, None, &CancelToken::new())
        .await
        .unwrap_err();
    assert!(
        matches!(&error, LibraryError::Gone { image_id } if image_id == "nope"),
        "{error:?}"
    );
    let error = f
        .calls
        .media_request("nope", MediaPart::Motion)
        .unwrap_err();
    assert!(matches!(&error, LibraryError::Gone { .. }), "{error:?}");
    assert_eq!(origin.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn the_media_request_carries_the_bearer_and_the_right_path_for_each_part() {
    let (server, _) = origin_server(Mode::Plain, 10).await;
    let f = fixture(&server.url);
    for (part, tail) in [
        (MediaPart::Original, "phone/photos/p1/original"),
        (MediaPart::Motion, "phone/photos/p1/members/motion"),
        (MediaPart::Edited, "phone/photos/p1/members/edited"),
    ] {
        let request = f.calls.media_request("p1", part).unwrap();
        assert_eq!(request.url, format!("{}{}", server.url, route(tail)));
        assert_eq!(
            request.headers,
            [("authorization".to_owned(), format!("Bearer {SECRET}"))]
        );
    }
}
