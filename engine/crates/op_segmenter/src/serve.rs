//! Serving until told to stop, then finishing the requests in flight within a grace. A panic of the model
//! thread stops both ports too, and ends the service with a failure.

use std::future::{Future, IntoFuture};
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use op_segment::{SegmentModel, Segmenter};
use op_segment_proto::v1::segmenter_server::SegmenterServer;
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;

use crate::grpc::MaskService;
use crate::routes::{App, router};

/// How long the requests in flight get after the stop signal (a job on the model thread is at most
/// one request timeout long).
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

/// The longest a gRPC call is served when its caller states no shorter deadline: the longest deadline the
/// engine gives its own callers. tonic ends a later one with CANCELLED.
const CALL_LIMIT: Duration = Duration::from_secs(300);
/// The most calls open at once on one connection. Each holds a square of 3 MB: the model's two queues, the
/// job that runs, and as many again on their way in, so that a full queue is answered and State still is.
const MAX_CALLS: u32 = 2 * (2 * crate::QUEUE_CAPACITY as u32 + 1);
/// The flow-control windows of HTTP/2: a square goes over without waiting for window updates
/// (the default is 64 KiB, <https://httpwg.org/specs/rfc9113.html#InitialWindowSize>).
const STREAM_WINDOW: u32 = 4 << 20;
const CONNECTION_WINDOW: u32 = 2 * STREAM_WINDOW;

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
    let (stop, stopped) = announced(stop);
    let server = axum::serve(listener, router)
        .with_graceful_shutdown(stop)
        .into_future();
    within_grace(server, stopped, grace).await
}

/// Serve the gRPC `service` on `listener`, and stop as [`serve`] does (tonic's
/// `serve_with_incoming_shutdown`, docs.rs/tonic/0.14.9).
///
/// # Errors
///
/// The error that ended the server.
pub async fn serve_grpc(
    listener: TcpListener,
    service: SegmenterServer<MaskService>,
    stop: impl Future<Output = ()> + Send + 'static,
    grace: Duration,
) -> Result<Stopped, tonic::transport::Error> {
    let (stop, stopped) = announced(stop);
    let server = Server::builder()
        .timeout(CALL_LIMIT)
        .max_concurrent_streams(MAX_CALLS)
        .initial_stream_window_size(STREAM_WINDOW)
        .initial_connection_window_size(CONNECTION_WINDOW)
        .add_service(service)
        .serve_with_incoming_shutdown(TcpIncoming::from(listener).with_nodelay(Some(true)), stop);
    within_grace(server, stopped, grace).await
}

/// Why the service ended with a failure.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// The HTTP server failed.
    #[error("{0}")]
    Http(#[from] std::io::Error),
    /// The gRPC server failed.
    #[error("{0}")]
    Grpc(#[from] tonic::transport::Error),
    /// The model thread panicked.
    #[error("the model thread panicked: the segmenter ends, to be started again")]
    Panicked,
}

/// Serve `model` on both ports until `stop` resolves or the model thread panics, then let the requests in
/// flight finish as [`serve`] does; a panic has answered its jobs by then.
///
/// # Errors
///
/// What ended a server, or [`RunError::Panicked`].
pub async fn serve_model(
    model: SegmentModel,
    http: TcpListener,
    grpc: TcpListener,
    stop: impl Future<Output = ()> + Send + 'static,
    grace: Duration,
) -> Result<(Stopped, Stopped), RunError> {
    let panicked = model.panicked();
    let model: Arc<dyn Segmenter> = Arc::new(model);
    // one signal for both servers: it is given by dropping the sender
    let (running, stopping) = watch::channel(());
    let mut panics = panicked.clone();
    tokio::spawn(async move {
        tokio::select! {
            () = stop => {}
            // its sender lives as long as the model, which the servers hold
            () = async { let _ = panics.wait_for(|&panicked| panicked).await; } => {}
        }
        drop(running);
    });
    let stopped = || {
        let mut stopping = stopping.clone();
        async move {
            let _ = stopping.changed().await;
        }
    };
    let app = router(App::new(Arc::clone(&model)));
    let http = serve(http, app, stopped(), grace);
    let grpc = serve_grpc(grpc, MaskService::server(model), stopped(), grace);
    // an error of either ends the process
    let ended = tokio::try_join!(async { http.await.map_err(RunError::Http) }, async {
        grpc.await.map_err(RunError::Grpc)
    })?;
    if *panicked.borrow() {
        return Err(RunError::Panicked);
    }
    Ok(ended)
}

/// Log a panic by its place alone: its message can hold a word or a point of a caller.
pub fn log_panics_by_place() {
    std::panic::set_hook(Box::new(|panic| {
        let at = panic
            .location()
            .map_or_else(String::new, ToString::to_string);
        tracing::error!(at, "a thread panicked");
    }));
}

/// `stop`, and a receiver that resolves once it has.
fn announced(
    stop: impl Future<Output = ()> + Send + 'static,
) -> (
    impl Future<Output = ()> + Send + 'static,
    oneshot::Receiver<()>,
) {
    let (stopping, stopped) = oneshot::channel::<()>();
    let stop = async move {
        stop.await;
        let _ = stopping.send(());
    };
    (stop, stopped)
}

/// The end of `server`, at most `grace` after `stopped`.
async fn within_grace<E>(
    server: impl Future<Output = Result<(), E>>,
    stopped: oneshot::Receiver<()>,
    grace: Duration,
) -> Result<Stopped, E> {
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
