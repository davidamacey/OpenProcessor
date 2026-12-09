//! Serving until told to stop, then finishing the requests in flight within a grace.

use std::future::{Future, IntoFuture};
use std::time::Duration;

use axum::Router;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

/// How long the requests in flight get after the stop signal (a job on the model thread is at most
/// one request timeout long).
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

/// How serving ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stopped {
    /// Every connection finished.
    Drained,
    /// The grace ran out with connections still open; they were cut.
    GraceExpired,
}

/// Serve `router` on `listener` until `stop` resolves, then stop accepting, let the requests in flight
/// finish for at most `grace`, and return (axum's `with_graceful_shutdown`, docs.rs/axum/0.8.9).
///
/// # Errors
///
/// The I/O error that ended the server.
pub async fn serve(
    listener: TcpListener,
    router: Router,
    stop: impl Future<Output = ()> + Send + 'static,
    grace: Duration,
) -> std::io::Result<Stopped> {
    let (stopping, stopped) = oneshot::channel::<()>();
    let server = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            stop.await;
            let _ = stopping.send(());
        })
        .into_future();
    tokio::select! {
        ended = server => ended.map(|()| Stopped::Drained),
        () = async {
            let _ = stopped.await;
            tokio::time::sleep(grace).await;
        } => Ok(Stopped::GraceExpired),
    }
}

/// Resolves on SIGTERM or SIGINT.
///
/// # Errors
///
/// The error of installing the signal handlers.
#[cfg(unix)]
pub fn stop_signal() -> std::io::Result<impl Future<Output = ()> + Send + 'static> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate())?;
    let mut int = signal(SignalKind::interrupt())?;
    Ok(async move {
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
    })
}
