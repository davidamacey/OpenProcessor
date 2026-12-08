//! The forwarder: every request no Rust route owns goes to the Python API, and its answer comes
//! back, so the person sees the API they had.
//!
//! What it keeps: method, path and query, the headers (hop-by-hop ones removed as RFC 9110 says,
//! see [`headers`]), the request body and the response body, both streamed frame by frame with the
//! back pressure of the two sockets (nothing is read ahead of the side that is writing, and
//! nothing is held to count or hash it), and server-sent events, which are just a response body
//! that does not end. It sets `x-forwarded-for` to the peer's address and `x-forwarded-proto` to
//! `http`, except that a peer in the trusted list ([`trusted`]) is believed: Cropwright's nginx
//! says who its client is and what the client used; `host`, `x-forwarded-host` and
//! `x-request-id` pass as they are, so `src/core/request_origin.py` and the logs see what they
//! saw before.
//!
//! The client is hyper-util's legacy client
//! (<https://docs.rs/hyper-util/0.1.21/hyper_util/client/legacy/struct.Client.html>): a pool of
//! keep-alive connections to the Python API, shared by every request. A connection is never
//! upgraded: the `Upgrade` and `Connection` fields are not sent on, so a request for a protocol
//! the front does not understand reaches the Python API as a plain request and is answered as
//! one.

mod connect;
pub mod headers;
mod store_file;
pub mod trusted;

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::response::{IntoResponse, Response};
use http::{StatusCode, Uri, Version};
use http_body_util::BodyExt;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioTimer};

use self::connect::PatientConnector;
use self::trusted::TrustedFronts;
use crate::errors::ApiError;
use crate::metrics::{ForwardFailure, Metrics};
use crate::middleware::request_id;
use crate::settings::Upstream;
use crate::state::AppState;

/// Idle connections kept per upstream address. Bounded: the number in use is bounded by the
/// concurrency limit.
const POOL_MAX_IDLE: usize = 256;
/// An idle pooled connection is dropped after this long: shorter than the 75 s uvicorn keeps an
/// idle connection, so a reused connection is not one the upstream has already closed.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a request waits for the Python API to come back after it was reachable (a restart
/// of it: graceful stop, then start; the live harness allows its boot up to two minutes).
const RESTART_WAIT: Duration = Duration::from_secs(60);
/// Pause between two connection attempts during that wait.
const RESTART_RETRY_EVERY: Duration = Duration::from_millis(250);
/// Seconds a client is told to wait when the Python API cannot be reached.
const UNAVAILABLE_RETRY_AFTER_S: u32 = 5;

/// Sends requests to the Python API.
#[derive(Clone)]
pub struct Forwarder {
    client: Client<PatientConnector, Body>,
    upstream: Upstream,
    metrics: Arc<Metrics>,
    trusted: TrustedFronts,
}

impl Forwarder {
    /// A forwarder to `upstream`, giving up on a connection after `connect_timeout`, that believes
    /// the forwarded address and scheme of the peers in `trusted` only.
    #[must_use]
    pub fn new(
        upstream: Upstream,
        connect_timeout: Duration,
        metrics: Arc<Metrics>,
        trusted: TrustedFronts,
    ) -> Self {
        Self::build(
            upstream,
            connect_timeout,
            RESTART_WAIT,
            RESTART_RETRY_EVERY,
            metrics,
            trusted,
        )
    }

    fn build(
        upstream: Upstream,
        connect_timeout: Duration,
        restart_wait: Duration,
        retry_every: Duration,
        metrics: Arc<Metrics>,
        trusted: TrustedFronts,
    ) -> Self {
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(connect_timeout));
        connector.set_nodelay(true);
        connector.enforce_http(true);
        let client = Client::builder(TokioExecutor::new())
            .pool_timer(TokioTimer::new())
            .pool_idle_timeout(POOL_IDLE_TIMEOUT)
            .pool_max_idle_per_host(POOL_MAX_IDLE)
            .build(PatientConnector::new(connector, restart_wait, retry_every));
        Self {
            client,
            upstream,
            metrics,
            trusted,
        }
    }

    fn target(&self, uri: &Uri) -> Option<Uri> {
        Uri::builder()
            .scheme(self.upstream.scheme.clone())
            .authority(self.upstream.authority.clone())
            .path_and_query(uri.path_and_query()?.clone())
            .build()
            .ok()
    }

    /// Send `request` on as `peer` sent it, and return what the Python API answers.
    pub async fn forward(&self, peer: SocketAddr, request: Request) -> Response {
        let id = request_id::of(&request).map(str::to_owned);
        let (mut parts, body) = request.into_parts();
        let Some(target) = self.target(&parts.uri) else {
            return with_id(
                ApiError::detail(StatusCode::BAD_REQUEST, "Request target not understood"),
                id.as_deref(),
            )
            .into_response();
        };
        headers::strip_hop_by_hop(&mut parts.headers);
        headers::add_forwarded(&mut parts.headers, peer.ip(), &self.trusted);
        parts.uri = target;
        parts.version = Version::HTTP_11;
        // An error of the request body is the client's (it gave up on its upload); the flag lets
        // `failed` tell it from the Python API breaking.
        let client_failed = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&client_failed);
        let body = Body::new(body.map_err(move |error| {
            flag.store(true, Ordering::Relaxed);
            error
        }));
        match self.client.request(Request::from_parts(parts, body)).await {
            Ok(response) => {
                let (mut parts, body) = response.into_parts();
                headers::strip_hop_by_hop(&mut parts.headers);
                Response::from_parts(parts, Body::new(body))
            }
            Err(error) => {
                let by_client = client_failed.load(Ordering::Relaxed);
                self.failed(&error, by_client, id.as_deref())
                    .into_response()
            }
        }
    }

    fn failed(
        &self,
        error: &hyper_util::client::legacy::Error,
        by_client: bool,
        id: Option<&str>,
    ) -> ApiError {
        let (failure, answer) = if error.is_connect() {
            (
                ForwardFailure::Connect,
                ApiError::detail(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "The API is starting or restarting; retry shortly",
                )
                .with_retry_after(UNAVAILABLE_RETRY_AFTER_S),
            )
        } else if by_client {
            (
                ForwardFailure::ClientAborted,
                ApiError::detail(StatusCode::BAD_REQUEST, "The request body was not received"),
            )
        } else {
            (
                ForwardFailure::Upstream,
                ApiError::detail(StatusCode::BAD_GATEWAY, "The API did not answer correctly"),
            )
        };
        if by_client {
            tracing::info!(error = %error, "the client gave up on its request body");
        } else {
            tracing::warn!(error = %error, ?failure, "the Python API could not answer");
        }
        self.metrics.forward_failed(failure);
        with_id(answer, id)
    }
}

fn with_id(error: ApiError, id: Option<&str>) -> ApiError {
    match id {
        Some(id) => error.with_request_id(id),
        None => error,
    }
}

/// The fallback of the router: forward the request. An answer that names a stored file with
/// `x-op-store-key` is replaced by that file (the `store_file` module); every other answer is the
/// Python API's own.
pub async fn handler(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
) -> Response {
    let ask = store_file::Ask::of(&request);
    let response = state.forwarder.forward(peer, request).await;
    store_file::replace(&state.derived, &state.metrics, ask, response).await
}

#[cfg(test)]
mod tests;
