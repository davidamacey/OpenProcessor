//! Sending a stored file: an answer of the Python API that names a store key is replaced by the
//! object itself.
//!
//! Python decides which stored file a picture route answers and answers `200` with an empty body
//! and the header [`STORE_KEY`]; the front reads the object and sends it with Python's other
//! headers. It is the pattern nginx documents as `X-Accel-Redirect` (an upstream names a location,
//! the proxy sends it: <https://nginx.org/en/docs/http/ngx_http_core_module.html#internal>), with
//! the store in place of nginx's mount, so Python never holds the bytes and a bucket's credentials
//! never leave the server. The `X-Accel-Redirect` answer of a local video route is a separate,
//! older mechanism and passes through untouched: this module acts on [`STORE_KEY`] only.
//!
//! What is sent, by the key's form (`projects/<project>/originals/...` or
//! `projects/<project>/derived/<kind>/...`):
//!
//! | Key | Read through |
//! |---|---|
//! | `crops`, `thumbs`, `sidecars`, `raw_previews` | [`Derived::get`] (small; the disk cache of a bucket) |
//! | an original | [`originals::stream`] |
//! | `exports`, `training`, `snapshots`, `video` | [`Derived::stream`] (large; never held whole) |
//!
//! A key of any other form is a bug of the API and is answered `502`.

use axum::body::Body;
use axum::response::{IntoResponse, Response};
use futures_util::TryStreamExt;
use http::header::CONTENT_LENGTH;
use http::{HeaderValue, Method, StatusCode};
use op_storage::derived::Derived;
use op_storage::error::StorageError;
use op_storage::keys::{DerivedKind, Root, StorageKey};
use op_storage::originals;

use crate::errors::ApiError;
use crate::metrics::Metrics;

/// The header Python answers with: the store key of the file to send, without the `store/` prefix
/// of Python's own paths. The front removes it.
pub const STORE_KEY: &str = "x-op-store-key";

/// Seconds a client is told to wait when the store fails.
const STORE_RETRY_AFTER_S: u32 = 1;

/// Every kind a derived key may name; the check of [`target`] reads this list.
const KINDS: [DerivedKind; 8] = [
    DerivedKind::Crops,
    DerivedKind::Thumbs,
    DerivedKind::Exports,
    DerivedKind::Training,
    DerivedKind::Snapshots,
    DerivedKind::Video,
    DerivedKind::Sidecars,
    DerivedKind::RawPreviews,
];

/// What the front needs of the request, read before the request is handed to the forwarder.
pub struct Ask {
    method: Method,
}

impl Ask {
    /// The parts of `request` a stored file's answer depends on.
    #[must_use]
    pub fn of<B>(request: &http::Request<B>) -> Self {
        Self {
            method: request.method().clone(),
        }
    }
}

/// Where a key points.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Original,
    Derived(DerivedKind),
}

impl Source {
    /// The metrics label: `original` or the kind's own word.
    fn label(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Derived(kind) => kind.as_str(),
        }
    }

    /// Whether the file is read whole through the cache (small) rather than streamed.
    fn is_small(self) -> bool {
        match self {
            Self::Derived(
                DerivedKind::Crops
                | DerivedKind::Thumbs
                | DerivedKind::Sidecars
                | DerivedKind::RawPreviews,
            ) => true,
            Self::Original
            | Self::Derived(
                DerivedKind::Exports
                | DerivedKind::Training
                | DerivedKind::Snapshots
                | DerivedKind::Video,
            ) => false,
        }
    }
}

struct Target {
    key: StorageKey,
    source: Source,
}

/// Fewest segments under `projects/` of a derived file: project, `derived`, kind, image id, name.
const DERIVED_SEGMENTS: usize = 5;

/// The key a header names, `None` when it is not a stored picture's.
fn target(text: &str) -> Option<Target> {
    let key = StorageKey::parse(text).ok()?;
    if key.root() != Root::Projects {
        return None;
    }
    let segments: Vec<&str> = key.segments().collect();
    let source = match segments.get(1).copied()? {
        "originals" => Source::Original,
        "derived" if segments.len() >= DERIVED_SEGMENTS => {
            let word = segments.get(2).copied()?;
            Source::Derived(KINDS.into_iter().find(|kind| kind.as_str() == word)?)
        }
        _ => return None,
    };
    Some(Target { key, source })
}

/// How a send ended, for the metrics and the answer.
struct Sent {
    status: StatusCode,
    length: u64,
    body: Body,
    outcome: &'static str,
}

/// Replace `response` with the stored file it names, when it names one.
///
/// An answer without [`STORE_KEY`], and any answer that is not `200` (a `304` of an `If-None-Match`
/// Python accepted), is returned as it came.
pub async fn replace(
    derived: &Derived,
    metrics: &Metrics,
    ask: Ask,
    response: Response,
) -> Response {
    if response.status() != StatusCode::OK {
        return response;
    }
    let Some(named) = response.headers().get(STORE_KEY).cloned() else {
        return response;
    };
    let (mut parts, _empty) = response.into_parts();
    parts.headers.remove(STORE_KEY);
    parts.headers.remove(CONTENT_LENGTH);
    let Some(target) = named.to_str().ok().and_then(target) else {
        tracing::error!(key = ?named, "the API named a file the front does not send");
        metrics.store_file_sent("unknown", "refused");
        return refused();
    };
    let label = target.source.label();
    match send(derived, &target, &ask).await {
        Ok(sent) => {
            metrics.store_file_sent(label, sent.outcome);
            parts.status = sent.status;
            parts
                .headers
                .insert(CONTENT_LENGTH, HeaderValue::from(sent.length));
            Response::from_parts(parts, sent.body)
        }
        Err(error) => {
            let (answer, outcome) = failed(&error);
            metrics.store_file_sent(label, outcome);
            answer
        }
    }
}

async fn send(derived: &Derived, target: &Target, ask: &Ask) -> Result<Sent, StorageError> {
    if ask.method == Method::HEAD {
        let length = match target.source {
            Source::Original => originals::size(derived.durable(), target.key.as_str()).await?,
            Source::Derived(_) => derived.head(&target.key).await?,
        };
        return Ok(Sent {
            status: StatusCode::OK,
            length,
            body: Body::empty(),
            outcome: "head",
        });
    }
    if target.source.is_small() {
        let bytes = derived.get(&target.key).await?;
        return Ok(Sent {
            status: StatusCode::OK,
            length: bytes.len() as u64,
            body: Body::from(bytes),
            outcome: "ok",
        });
    }
    let stored = match target.source {
        Source::Original => originals::stream(derived.durable(), target.key.as_str(), None).await?,
        Source::Derived(_) => derived.stream(&target.key, None).await?,
    };
    Ok(Sent {
        status: StatusCode::OK,
        length: stored.total,
        body: Body::from_stream(
            stored
                .body
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>),
        ),
        outcome: "ok",
    })
}

fn refused() -> Response {
    ApiError::detail(
        StatusCode::BAD_GATEWAY,
        "the API named a file the front does not send",
    )
    .into_response()
}

/// The answer and the metrics word for a store error.
fn failed(error: &StorageError) -> (Response, &'static str) {
    match error {
        StorageError::NotFound { .. } => (
            ApiError::detail(StatusCode::NOT_FOUND, "Not Found").into_response(),
            "not_found",
        ),
        StorageError::Refused { .. } | StorageError::Key(_) => {
            tracing::error!(%error, "the API named a file the front does not send");
            (refused(), "refused")
        }
        other => {
            tracing::warn!(error = %other, "the store could not send a file");
            let answer = ApiError::detail(
                StatusCode::SERVICE_UNAVAILABLE,
                "The store could not be read; retry shortly",
            )
            .with_retry_after(STORE_RETRY_AFTER_S);
            (answer.into_response(), "unavailable")
        }
    }
}
