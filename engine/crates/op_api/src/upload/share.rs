//! The two upload routes of a shared album: a link's guests (`POST /curation/s/{link_id}/upload`) and
//! a contributor with an account (`POST /curation/shared/albums/{share_id}/upload`)
//! (`INTERFACE.md` of chapter 15, section 8).
//!
//! They are the curation upload route of [`op_ingest::upload`] again, not a second receiver: the same
//! limits, the same landing folder, the same hashing sink and the same commit. What differs is the layer in
//! front, the outermost one, which asks Python before any byte of the body is read
//! (`POST /internal/ingest/v1/{links|albums}/{id}/share_target`, with the caller's cookie, `Authorization`,
//! `Origin`, `Sec-Fetch-Site` and address, and the body length the client declared). Python runs the share
//! guard and answers the library's key and how many bytes the share may still take, or a refusal that is
//! relayed as it came (an unknown, revoked or expired share is its one 404, a full link its 413). The receiver
//! then stops reading at those bytes, as it does for a person's quota.
//!
//! The receiver's route is `UPLOAD_ROUTE`, so the layer points the request at it after it has judged it. The
//! share the photos are for travels to the commit in a header of the grant's forwarded fields, which the
//! caller cannot set (`for_call` copies a fixed list of the caller's fields); the commit is then made to the
//! share's own `uploaded` route and the header is not sent on.

use axum::Router;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::post;
use http::header::CONTENT_LENGTH;
use http::{HeaderMap, HeaderName, HeaderValue, Uri};
use op_ingest::upload::{Refusal, UPLOAD_ROUTE, UploadGrant};
use op_storage::keys::ProjectId;
use std::net::SocketAddr;
use tower::ServiceExt;

use super::{Checker, lookup_refusal};
use crate::forward::headers::for_call;
use crate::middleware::request_id;

/// `POST /curation/s/{link_id}/upload`.
pub const LINK_UPLOAD_ROUTE: &str = "/curation/s/{link_id}/upload";
/// `POST /curation/shared/albums/{share_id}/upload`.
pub const ALBUM_UPLOAD_ROUTE: &str = "/curation/shared/albums/{share_id}/upload";

/// Carries the share from the layer to the commit, inside the grant's forwarded fields.
const SHARE_FIELD: HeaderName = HeaderName::from_static("x-op-share-upload");

/// The two kinds of share an upload can go to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareKind {
    /// A link's guest; the share is named by the link's id.
    Link,
    /// A person with a grant on an album share; the share is named by the album share's id.
    Album,
}

impl ShareKind {
    /// The segment of Python's internal routes (`/internal/ingest/v1/<segment>/<id>/...`).
    #[must_use]
    pub const fn segment(self) -> &'static str {
        match self {
            Self::Link => "links",
            Self::Album => "albums",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "links" => Some(Self::Link),
            "albums" => Some(Self::Album),
            _ => None,
        }
    }
}

/// The share one upload is for, as the commit needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareMark {
    /// Which kind of share.
    pub kind: ShareKind,
    /// Its wire id, as Python's guard accepted it.
    pub id: String,
}

impl ShareMark {
    /// The field value that names this share (`links:<id>`), or `None` when the id cannot be a header value.
    fn header_value(&self) -> Option<HeaderValue> {
        HeaderValue::from_str(&format!("{}:{}", self.kind.segment(), self.id)).ok()
    }

    /// The share named in `forward` and `forward` without that field, or `None` for a call that is not a
    /// share's.
    #[must_use]
    pub fn take(forward: &HeaderMap) -> Option<(Self, HeaderMap)> {
        let text = forward.get(&SHARE_FIELD)?.to_str().ok()?;
        let (kind, id) = text.split_once(':')?;
        let mark = Self {
            kind: ShareKind::parse(kind)?,
            id: id.to_owned(),
        };
        let mut rest = forward.clone();
        rest.remove(&SHARE_FIELD);
        Some((mark, rest))
    }
}

/// What the layer of one route knows.
#[derive(Clone)]
struct ShareLayer {
    checker: Checker,
    kind: ShareKind,
}

/// The two routes, served by `inner` (the receiver's own router, built from the process's one upload
/// state), behind the share layer.
pub(super) fn router<S>(inner: Router, checker: &Checker) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let layer = |kind: ShareKind| {
        middleware::from_fn_with_state(
            ShareLayer {
                checker: checker.clone(),
                kind,
            },
            share_layer,
        )
    };
    Router::new()
        .route(LINK_UPLOAD_ROUTE, post(relay))
        .layer(layer(ShareKind::Link))
        .merge(
            Router::new()
                .route(ALBUM_UPLOAD_ROUTE, post(relay))
                .layer(layer(ShareKind::Album)),
        )
        .with_state(inner)
}

/// Hand the judged request to the receiver.
async fn relay(State(inner): State<Router>, request: Request) -> Response {
    match inner.oneshot(request).await {
        Ok(response) => response,
        Err(never) => match never {},
    }
}

/// The length the client declared for the body, when it declared one.
fn declared_bytes(headers: &HeaderMap) -> Option<u64> {
    headers.get(CONTENT_LENGTH)?.to_str().ok()?.parse().ok()
}

/// The receiver's route with a project name that is never read: the project is the extension the layer set.
fn receiver_uri() -> Uri {
    Uri::from_maybe_shared(UPLOAD_ROUTE.replace("{project}", "share"))
        .unwrap_or_else(|_| Uri::from_static("/"))
}

/// Ask Python whether this caller may upload to this share, before a byte of the body is read; on an answer
/// the receiver gets the library and what the caller may still send.
async fn share_layer(
    State(layer): State<ShareLayer>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Path(id): Path<String>,
    mut request: Request,
    next: Next,
) -> Response {
    let request_id = request_id::of(&request).unwrap_or("-").to_owned();
    let mut forward = for_call(request.headers(), peer.ip(), &layer.checker.trusted);
    let declared = declared_bytes(request.headers());
    let checked = layer
        .checker
        .py
        .share_target(layer.kind, &id, declared, &forward)
        .await;
    match checked {
        Ok(answer) => {
            let mark = ShareMark {
                kind: layer.kind,
                id,
            };
            let Some(value) = mark.header_value() else {
                return Refusal::Internal.into_response(&request_id);
            };
            forward.insert(SHARE_FIELD, value);
            request
                .extensions_mut()
                .insert(ProjectId(answer.project_key));
            request.extensions_mut().insert(UploadGrant {
                bytes_left: answer.bytes_left,
                forward,
            });
            *request.uri_mut() = receiver_uri();
            next.run(request).await
        }
        Err(lookup) => lookup_refusal(lookup, &request_id),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::Json;
    use axum::body::Body;
    use axum::extract::Extension;
    use http::{Request as HttpRequest, StatusCode};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tokio::net::TcpListener;

    use super::*;
    use crate::forward::trusted::{TrustedFronts, TrustedSpec};
    use crate::upload::{PyCall, PyCallSettings};

    /// What the fake Python was asked, in order: the path, the cookie and the body.
    type Seen = Arc<Mutex<Vec<(String, Option<String>, Value)>>>;

    async fn fake_python(status: StatusCode, answer: Value) -> (PyCall, Seen) {
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&seen);
        let app = Router::new().fallback(move |request: HttpRequest<Body>| {
            let record = Arc::clone(&record);
            let answer = answer.clone();
            async move {
                let path = request.uri().path().to_owned();
                let cookie = request
                    .headers()
                    .get("cookie")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                record.lock().unwrap().push((path, cookie, body));
                (status, Json(answer))
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let py = PyCall::new(&PyCallSettings {
            base: base.parse().unwrap(),
            connect_timeout: std::time::Duration::from_secs(2),
            commit_timeout: std::time::Duration::from_secs(5),
        })
        .unwrap();
        (py, seen)
    }

    /// The receiver stands in as a handler that records the extensions it was given and, with `read`, the
    /// body: a body that is never polled is a body that was never read.
    /// The library, the bytes left and whether the share field is in the forwarded fields.
    type Reached = (Option<i64>, Option<u64>, bool);

    #[derive(Clone, Default)]
    struct Receiver {
        reached: Arc<Mutex<Vec<Reached>>>,
    }

    fn front(py: PyCall, receiver: &Receiver) -> Router {
        let inner = Router::new().route(
            &UPLOAD_ROUTE.replace("{project}", "share"),
            post({
                let receiver = receiver.clone();
                move |Extension(project): Extension<ProjectId>,
                      Extension(grant): Extension<UploadGrant>| {
                    let receiver = receiver.clone();
                    async move {
                        receiver.reached.lock().unwrap().push((
                            Some(project.0),
                            grant.bytes_left,
                            grant.forward.contains_key(&SHARE_FIELD),
                        ));
                        StatusCode::NO_CONTENT
                    }
                }
            }),
        );
        let checker = Checker {
            py,
            trusted: TrustedFronts::fixed(&TrustedSpec::default()),
        };
        router(inner, &checker)
    }

    fn upload(path: &str, body: Body) -> HttpRequest<Body> {
        let mut request = HttpRequest::post(path)
            .header("cookie", "__Host-op_link_x=t")
            .header("content-length", "321")
            .body(body)
            .unwrap();
        request.extensions_mut().insert(ConnectInfo(
            "203.0.113.9:4000".parse::<SocketAddr>().unwrap(),
        ));
        request
    }

    /// A body that says when it is read.
    fn watched() -> (Body, Arc<Mutex<bool>>) {
        let polled = Arc::new(Mutex::new(false));
        let flag = Arc::clone(&polled);
        let stream = futures_util::stream::poll_fn(move |_cx| {
            *flag.lock().unwrap() = true;
            std::task::Poll::Ready(Some(Ok::<_, std::io::Error>(axum::body::Bytes::from("x"))))
        });
        (Body::from_stream(stream), polled)
    }

    const LINK: &str = "/curation/s/7f0e4f9e-0d6c-4b4e-9d57-5b3c1f7d3a11/upload";
    const ALBUM: &str = "/curation/shared/albums/0b1c2d3e-4f50-4162-8374-95a6b7c8d9e0/upload";

    #[tokio::test]
    async fn an_unknown_share_is_answered_before_any_byte_of_the_body_is_read() {
        let refusal = json!({"detail": {"error": "share_not_found", "message": "gone"}});
        let (py, _seen) = fake_python(StatusCode::NOT_FOUND, refusal.clone()).await;
        let receiver = Receiver::default();
        let (body, polled) = watched();
        let response = front(py, &receiver)
            .oneshot(upload(LINK, body))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), refusal);
        assert!(!*polled.lock().unwrap(), "the body was read");
        assert!(receiver.reached.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_full_link_is_the_413_python_sent_and_nothing_reaches_the_receiver() {
        let refusal = json!({"detail": {"error": "share_upload_limit", "message": "full"}});
        let (py, _seen) = fake_python(StatusCode::PAYLOAD_TOO_LARGE, refusal.clone()).await;
        let receiver = Receiver::default();
        let (body, polled) = watched();
        let response = front(py, &receiver)
            .oneshot(upload(ALBUM, body))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), refusal);
        assert!(!*polled.lock().unwrap());
        assert!(receiver.reached.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn the_caller_is_asked_with_their_own_cookie_and_the_declared_length_at_the_shares_own_route()
     {
        let answer = json!({"project_key": 41, "files_left": 3, "bytes_left": 5000});
        let (py, seen) = fake_python(StatusCode::OK, answer).await;
        let receiver = Receiver::default();
        let response = front(py, &receiver)
            .oneshot(upload(LINK, Body::empty()))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        let asked = seen.lock().unwrap().clone();
        assert_eq!(asked.len(), 1);
        assert_eq!(
            asked[0].0,
            "/internal/ingest/v1/links/7f0e4f9e-0d6c-4b4e-9d57-5b3c1f7d3a11/share_target"
        );
        assert_eq!(asked[0].1.as_deref(), Some("__Host-op_link_x=t"));
        assert_eq!(asked[0].2, json!({"declared_bytes": 321}));
        let album = front(
            fake_python(StatusCode::OK, json!({"project_key": 1}))
                .await
                .0,
            &receiver,
        )
        .oneshot(upload(ALBUM, Body::empty()))
        .await
        .unwrap();
        assert_eq!(album.status(), StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn the_receiver_gets_the_library_the_bytes_left_and_the_share_for_the_commit() {
        let answer = json!({"project_key": 41, "files_left": 3, "bytes_left": 5000});
        let (py, _seen) = fake_python(StatusCode::OK, answer).await;
        let receiver = Receiver::default();
        front(py, &receiver)
            .oneshot(upload(LINK, Body::empty()))
            .await
            .unwrap();
        assert_eq!(
            receiver.reached.lock().unwrap().clone(),
            vec![(Some(41), Some(5000), true)]
        );
    }

    #[tokio::test]
    async fn the_commit_of_a_share_goes_to_its_own_route_with_no_share_field_sent_on() {
        let refusal = json!({"detail": "refused"});
        let (py, seen) = fake_python(StatusCode::CONFLICT, refusal).await;
        let mut forward = HeaderMap::new();
        forward.insert("cookie", HeaderValue::from_static("a=b"));
        let mark = ShareMark {
            kind: ShareKind::Link,
            id: "7f0e4f9e-0d6c-4b4e-9d57-5b3c1f7d3a11".to_owned(),
        };
        forward.insert(SHARE_FIELD, mark.header_value().unwrap());
        let request = crate::upload::wire::UploadedRequest {
            project_key: 41,
            source: "upload".to_owned(),
            run_id: None,
            photos: Vec::new(),
            stages: None,
            options: None,
        };
        assert!(py.uploaded(&request, &forward).await.is_err());
        let project = py.uploaded(&request, &HeaderMap::new()).await;
        assert!(project.is_err());
        let asked = seen.lock().unwrap().clone();
        assert_eq!(
            asked[0].0,
            "/internal/ingest/v1/links/7f0e4f9e-0d6c-4b4e-9d57-5b3c1f7d3a11/uploaded"
        );
        assert_eq!(asked[0].1.as_deref(), Some("a=b"));
        assert_eq!(
            asked[0].2,
            json!({"project_key": 41, "source": "upload", "run_id": null, "photos": []})
        );
        assert_eq!(asked[1].0, "/internal/ingest/v1/uploaded");
    }

    #[test]
    fn the_share_survives_the_trip_and_is_not_sent_on_to_python() {
        let mark = ShareMark {
            kind: ShareKind::Album,
            id: "0b1c2d3e-4f50-4162-8374-95a6b7c8d9e0".to_owned(),
        };
        let mut forward = HeaderMap::new();
        forward.insert("cookie", HeaderValue::from_static("a=b"));
        forward.insert(SHARE_FIELD, mark.header_value().unwrap());
        let (found, rest) = ShareMark::take(&forward).unwrap();
        assert_eq!(found, mark);
        assert!(!rest.contains_key(&SHARE_FIELD));
        assert_eq!(rest.get("cookie").unwrap(), "a=b");
        assert!(
            ShareMark::take(&rest).is_none(),
            "a call with no share is the project's own"
        );
    }

    #[test]
    fn the_receivers_route_is_the_curation_upload_route() {
        assert_eq!(
            receiver_uri().path(),
            "/curation/projects/share/ingest/upload"
        );
    }
}
