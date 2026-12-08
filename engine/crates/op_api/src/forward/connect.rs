//! The connector of the forwarder: it keeps trying for a bounded time when the Python API was
//! reachable before and is not now, which is what a restart of it looks like from here.
//!
//! The wait is in the connector, before the request is handed to a connection, so the request
//! and its streamed body are not touched and nothing is replayed: a retry above the client could
//! not resend a body that was already consumed. hyper-util's client does not retry a failed
//! connect itself (<https://docs.rs/hyper-util/0.1.21/hyper_util/client/legacy/struct.Client.html>
//! retries only a request cancelled on a reused connection), so the wait is made here.
//!
//! An upstream that was never reachable is answered at once: that is a wrong address or a start
//! in the wrong order, not a restart, and waiting would only hide it.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use http::Uri;
use hyper_util::client::legacy::connect::HttpConnector;
use tokio::time::{Instant, sleep};
use tower::{Service, ServiceExt};

type Inner = HttpConnector;
type Connected = <Inner as Service<Uri>>::Response;
type ConnectError = <Inner as Service<Uri>>::Error;

/// An [`HttpConnector`] that retries for `wait` once a connection to the upstream has succeeded.
#[derive(Clone)]
pub(super) struct PatientConnector {
    inner: Inner,
    wait: Duration,
    retry_every: Duration,
    was_reachable: Arc<AtomicBool>,
}

impl PatientConnector {
    pub(super) fn new(inner: Inner, wait: Duration, retry_every: Duration) -> Self {
        Self {
            inner,
            wait,
            retry_every,
            was_reachable: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Service<Uri> for PatientConnector {
    type Response = Connected;
    type Error = ConnectError;
    type Future = Pin<Box<dyn Future<Output = Result<Connected, ConnectError>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, dst: Uri) -> Self::Future {
        let inner = self.inner.clone();
        let (wait, retry_every) = (self.wait, self.retry_every);
        let was_reachable = Arc::clone(&self.was_reachable);
        Box::pin(async move {
            let deadline = Instant::now() + wait;
            loop {
                match inner.clone().oneshot(dst.clone()).await {
                    Ok(connection) => {
                        was_reachable.store(true, Ordering::Relaxed);
                        return Ok(connection);
                    }
                    Err(error) => {
                        let may_wait = was_reachable.load(Ordering::Relaxed)
                            && Instant::now() + retry_every <= deadline;
                        if !may_wait {
                            return Err(error);
                        }
                        sleep(retry_every).await;
                    }
                }
            }
        })
    }
}
