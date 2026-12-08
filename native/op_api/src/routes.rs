//! The routes Rust owns. Every request that matches none of them is forwarded to the Python API
//! ([`crate::forward`]).
//!
//! The probes sit outside the load-shed and concurrency layers ([`crate::middleware`]): a front
//! that is full must still answer its health check. A route family a later slice moves to Rust is
//! one line in a function of its own here, alphabetical, and goes through those layers.

use axum::Router;
use axum::extract::Request;
use axum::handler::Handler;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, get};
use http::StatusCode;
use http::header::{ALLOW, HeaderValue};

use crate::errors::ApiError;
use crate::health;
use crate::state::AppState;

/// `/live`: answered even when the front is at its concurrency limit.
pub fn probes() -> Router<AppState> {
    health::routes()
}

/// Answer 404, as the Python API does for a path it has no route for, to a public request for
/// `/internal/...` or `/metrics` (and `/metrics/...`), and forward nothing. The first are calls for
/// our own services on the internal listener, and the Python API's `/internal/` routes are not for
/// the person. The second is the Python API's registry (the front's own is on the internal
/// listener): Prometheus reads it on `api-py` inside the compose network, and a person has no use
/// for the series, which name projects and models. The path is percent-decoded first, because the
/// Python API routes by the decoded path (`/%69nternal/x` and `/internal%2Fx` are `/internal/x`
/// there).
pub async fn refuse_private_paths(request: Request, next: Next) -> Response {
    if is_private(&percent_decoded(request.uri().path())) {
        return ApiError::detail(StatusCode::NOT_FOUND, "Not Found").into_response();
    }
    next.run(request).await
}

fn is_private(path: &str) -> bool {
    path.starts_with("/internal/") || path == "/metrics" || path.starts_with("/metrics/")
}

fn percent_decoded(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| char::from(b).to_digit(16);
        let escaped = match (bytes[i], bytes.get(i + 1), bytes.get(i + 2)) {
            (b'%', Some(&h), Some(&l)) => hex(h).zip(hex(l)),
            _ => None,
        };
        if let Some((h, l)) = escaped {
            out.push(u8::try_from(h * 16 + l).unwrap_or(b'%'));
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A route that answers `GET` only, as a FastAPI `@router.get` route does: any other method,
/// `HEAD` and `OPTIONS` included, is a 405 with `{"detail": "Method Not Allowed"}` and
/// `Allow: GET`. (axum's own `get` also answers `HEAD` and its 405 has no body.)
pub fn get_only<H, T, S>(handler: H) -> MethodRouter<S>
where
    H: Handler<T, S>,
    T: 'static,
    S: Clone + Send + Sync + 'static,
{
    get(handler)
        .head(method_not_allowed)
        .fallback(method_not_allowed)
}

async fn method_not_allowed() -> Response {
    let mut answer =
        ApiError::detail(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed").into_response();
    answer
        .headers_mut()
        .insert(ALLOW, HeaderValue::from_static("GET"));
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_decoded_the_way_the_python_api_reads_it() {
        assert_eq!(percent_decoded("/internal/x"), "/internal/x");
        assert_eq!(percent_decoded("/%69nternal/x"), "/internal/x");
        assert_eq!(percent_decoded("/internal%2fx"), "/internal/x");
        assert_eq!(percent_decoded("/a%zzb%4"), "/a%zzb%4");
        assert_eq!(percent_decoded("/caf%C3%A9"), "/café");
    }

    #[test]
    fn the_internal_and_metrics_paths_are_private_and_their_look_alikes_are_not() {
        for private in [
            "/internal/x",
            "/metrics",
            "/metrics/",
            "/metrics/front",
            "/metrics/anything/else",
            &percent_decoded("/%6Detrics"),
            &percent_decoded("/metrics%2Ffront"),
        ] {
            assert!(is_private(private), "{private}");
        }
        for public in [
            "/metricsx",
            "/metric",
            "/live",
            "/curation/metrics",
            "/internals/x",
            "/",
        ] {
            assert!(!is_private(public), "{public}");
        }
    }
}
