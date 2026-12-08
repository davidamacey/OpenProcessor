//! A refusal that is sent before the body is read must still reach a client that is sending it.
//!
//! The upload routes answer from the middle of a body (the caller's storage left, a file over its
//! cap) or before it (an unknown project, no credential). The answer is written, the handler
//! returns and hyper closes the connection with the rest of the body unread. Closing a socket
//! that still receives data makes the kernel send a reset, which erases the answer the client has
//! not read yet: nginx, which streams the upload with `proxy_request_buffering off`, logs
//! "`writev()` failed (32: Broken pipe) while sending request to upstream" and answers the browser
//! 502 instead of the 413. RFC 9112 section 9.6 ("Tear-down") says what a server does: it keeps
//! reading until the client has finished, and only then closes. This layer reads and discards what
//! is left of the body after the answer is made, like nginx's own `lingering_close`
//! (<https://nginx.org/en/docs/http/ngx_http_core_module.html#lingering_close>), under the same
//! kind of bounds: a time for the whole read, a time for one silence, and the bytes the route
//! would have accepted.
//! <https://www.rfc-editor.org/rfc/rfc9112.html#name-tear-down>

use std::future::poll_fn;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, BodyDataStream, Bytes};
use axum::extract::{Request, State};
use axum::http::header::EXPECT;
use axum::middleware::Next;
use axum::response::Response;
use futures_util::Stream;

/// Seconds the whole read of what is left may take (nginx's `lingering_time` default is 30).
const LINGER_TIME: Duration = Duration::from_secs(30);
/// Seconds of silence that end the read (nginx's `lingering_timeout` default is 5).
const LINGER_IDLE: Duration = Duration::from_secs(5);

type Shared = Arc<Mutex<BodyDataStream>>;

/// The request body, held by the layer and the handler together so the layer can read on after the
/// handler is done with it. Only one of them polls at a time, so the lock is never contended.
struct SharedBody(Shared);

impl Stream for SharedBody {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut body = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        Pin::new(&mut *body).poll_next(cx)
    }
}

/// Run the route, then read what is left of the request body (at most `cap` bytes) before the
/// answer goes out and the connection closes. A body that was read to its end costs one poll.
pub(super) async fn linger_close(State(cap): State<u64>, request: Request, next: Next) -> Response {
    let (parts, body) = request.into_parts();
    // `Expect: 100-continue`: the client has not sent the body and waits for the go-ahead, which
    // hyper gives when the body is first polled. Reading it here would invite what was refused.
    let waits_for_go_ahead = parts.headers.contains_key(EXPECT);
    let shared: Shared = Arc::new(Mutex::new(body.into_data_stream()));
    let request = Request::from_parts(parts, Body::from_stream(SharedBody(Arc::clone(&shared))));
    let response = next.run(request).await;
    if !waits_for_go_ahead {
        let _ = tokio::time::timeout(LINGER_TIME, discard(&shared, cap)).await;
    }
    response
}

/// Read and drop chunks until the body ends, fails, falls silent for [`LINGER_IDLE`] or passes
/// `cap` bytes.
async fn discard(shared: &Shared, cap: u64) {
    let mut read = 0_u64;
    loop {
        let next = poll_fn(|cx| {
            let mut body = shared.lock().unwrap_or_else(PoisonError::into_inner);
            Pin::new(&mut *body).poll_next(cx)
        });
        match tokio::time::timeout(LINGER_IDLE, next).await {
            Ok(Some(Ok(chunk))) => {
                read = read.saturating_add(chunk.len() as u64);
                if read > cap {
                    return;
                }
            }
            Ok(Some(Err(_)) | None) | Err(_) => return,
        }
    }
}
