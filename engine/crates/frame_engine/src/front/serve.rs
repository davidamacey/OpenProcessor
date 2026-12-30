//! Serving the front: the channel settings of plan 17 section 2.4, the door, the oversize mapping and
//! the drain on shutdown.
//!
//! One front answers on one or two ports: the one of the compose network, and the published one, with
//! TLS, for callers outside it. They share the front's cap, the door and the drain.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_stream::{Stream, StreamExt};
use tokio_util::sync::CancellationToken;
use tonic::codegen::http;
use tonic::service::LayerExt;
use tonic::transport::server::TcpIncoming;
use tonic::transport::{Server, ServerTlsConfig};
use tower::util::MapResponseLayer;

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::vision_service_server::VisionServiceServer;
use op_vision_server::refusal::Refusal;

use super::door::Door;
use super::severable::Severable;
use super::{Front, FrontHandle};
use crate::pipeline::Pipeline;
use crate::proto::grpc_inference_service_server::GrpcInferenceServiceServer;

const MIB: u32 = 1024 * 1024;
/// Calls one connection of the published port may have open at once. Without it a caller outside the
/// host could open streams without end; a client's own limit counts only the calls that signed in.
const PUBLISHED_STREAMS: u32 = 64;
/// How long the connections get to close once the work in flight has ended. A peer that opened one and
/// never spoke holds a graceful stop for ever: tonic waits for it, and no ping is sent before the
/// handshake. Without this limit such a peer used up the whole drain and the container was killed.
pub(crate) const CLOSE: Duration = Duration::from_secs(3);
/// How long the tasks of the severed connections get to end: they only have to be polled once more.
const SEVERED: Duration = Duration::from_secs(1);

/// When the server gives up on a connection that has fallen silent (HTTP/2 PING). tonic sends none
/// unless it is told to
/// (<https://docs.rs/tonic/0.14.9/tonic/transport/server/struct.Server.html#method.http2_keepalive_interval>),
/// and without them a caller whose machine died holds its slots until the kernel gives the socket up,
/// or for ever when there is nothing left to send. A caller that lives answers by itself, whatever
/// it is busy with, and a connection with traffic is not asked.
#[derive(Debug, Clone, Copy)]
pub struct Keepalive {
    /// Silence before a ping.
    pub interval: Duration,
    /// The wait for its answer; the connection and every call on it end after that.
    pub timeout: Duration,
}

/// What the API's own channels ping the engine by (`ENGINE_CHANNEL_OPTIONS` in
/// `src/clients/frame_engine.py`), so both ends give up on each other at the same time.
impl Default for Keepalive {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(30),
            timeout: Duration::from_secs(10),
        }
    }
}

/// Where the front listens.
#[derive(Debug)]
pub struct Ports {
    /// The port of the compose network, without TLS.
    pub inner: TcpListener,
    /// The port for callers outside it.
    pub published: Option<PublishedListener>,
}

/// The listener of the published port.
#[derive(Debug)]
pub struct PublishedListener {
    /// The port.
    pub listener: TcpListener,
    /// Its certificate; `None` only where the host publishes the port on loopback.
    pub tls: Option<ServerTlsConfig>,
}

impl Ports {
    /// The inner port alone.
    #[must_use]
    pub fn inner(inner: TcpListener) -> Self {
        Self {
            inner,
            published: None,
        }
    }
}

/// The connections of `listener`, each of which ends when `sever` is cancelled.
pub(crate) fn incoming(
    listener: TcpListener,
    sever: CancellationToken,
) -> impl Stream<Item = io::Result<Severable>> {
    nodelay(listener).map(move |io| io.map(|io| Severable::new(io, sever.clone())))
}

/// Waits until `by` for `server`, which was told to stop, to end with its connections, then severs the
/// connections that are left: no task may outlive the server with the service it holds.
pub(crate) async fn close<S>(
    mut server: Pin<&mut S>,
    sever: &CancellationToken,
    by: Instant,
) -> Result<(), tonic::transport::Error>
where
    S: Future<Output = Result<(), tonic::transport::Error>>,
{
    if let Ok(ended) = tokio::time::timeout_at(by, server.as_mut()).await {
        return ended;
    }
    sever.cancel();
    let ended = tokio::time::timeout(SEVERED, server).await;
    ended.unwrap_or(Ok(()))
}

/// The connections of `listener` with `TCP_NODELAY`, which tonic sets by itself only on a socket it bound
/// (<https://docs.rs/tonic/0.14.9/tonic/transport/server/struct.Server.html#method.tcp_nodelay>).
/// Without it the last part of an answer waits for the caller's delayed acknowledgement: 40 ms a call.
fn nodelay(listener: TcpListener) -> TcpIncoming {
    TcpIncoming::from(listener).with_nodelay(Some(true))
}

/// Maps the one status tonic answers for an oversize message (`OUT_OF_RANGE`) to the one gRPC
/// C-core answers (`RESOURCE_EXHAUSTED`), which the API retries (plan 17 section 1.1). The
/// status of a request refused before the handler runs is in the response headers (a
/// trailers-only response, gRPC over HTTP/2 protocol document).
fn oversize_as_resource_exhausted<B>(mut response: http::Response<B>) -> http::Response<B> {
    const RESOURCE_EXHAUSTED: &str = "8";
    if is_oversize(&response) {
        response.headers_mut().insert(
            "grpc-status",
            http::HeaderValue::from_static(RESOURCE_EXHAUSTED),
        );
    }
    response
}

/// The oversize answer of the task layer: its own refusal, with the reason a client reads.
fn oversize_as_refusal<B>(mut response: http::Response<B>) -> http::Response<B> {
    if is_oversize(&response) {
        let refusal = Refusal::new(Reason::MessageTooLarge).status();
        // a status that is no header value cannot be made here; the outer mapping still answers it
        let _ = refusal.add_header(response.headers_mut());
    }
    response
}

/// Whether tonic refused the message for its size: no service of the engine answers this status itself.
fn is_oversize<B>(response: &http::Response<B>) -> bool {
    const OUT_OF_RANGE: &str = "11";
    let status = response.headers().get("grpc-status");
    status.is_some_and(|status| status == OUT_OF_RANGE)
}

/// What [`serve`] needs besides the service.
#[derive(Debug, Clone, Copy)]
pub struct ServeConfig {
    /// `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`, both directions.
    pub max_message_mib: u32,
    /// `OP_FRAME_ENGINE_DRAIN_SECONDS`.
    pub drain: Duration,
    /// When a silent connection is given up.
    pub keepalive: Keepalive,
}

/// Serves `front` behind `door` on `ports` until `shutdown` completes, then drains: readiness turns false,
/// photos in flight get `drain` to finish, then the connections are closed gracefully (tonic's
/// `serve_with_incoming_shutdown`: GOAWAY, then the open streams finish, for three seconds at most, after
/// which the connections are severed) and the call returns.
///
/// # Errors
///
/// The gRPC server fails while serving; a late drain is not an error.
pub async fn serve<P: Pipeline>(
    ports: Ports,
    door: &Door,
    front: Front<P>,
    handle: FrontHandle<P>,
    config: ServeConfig,
    shutdown: impl Future<Output = ()>,
) -> Result<(), tonic::transport::Error> {
    let limit = usize::try_from(config.max_message_mib.saturating_mul(MIB)).unwrap_or(usize::MAX);
    let desk = front.desk.clone();
    let vision = front.vision().map(|vision| {
        let most = vision.max_message().min(limit);
        let service = VisionServiceServer::new(vision)
            .max_decoding_message_size(most)
            .max_encoding_message_size(limit);
        MapResponseLayer::new(oversize_as_refusal).named_layer(service)
    });
    let service = GrpcInferenceServiceServer::new(front)
        .max_decoding_message_size(limit)
        .max_encoding_message_size(limit);
    let (stop, stopped) = watch::channel(false);
    let sever = CancellationToken::new();
    let one = |port: TcpListener, tls: Option<ServerTlsConfig>, streams: Option<u32>| {
        let (service, vision, mut stopped) = (service.clone(), vision.clone(), stopped.clone());
        let connections = incoming(port, sever.clone());
        async move {
            let mut server = Server::builder();
            if let Some(tls) = tls {
                server = server.tls_config(tls)?;
            }
            server
                .initial_stream_window_size(MIB)
                .initial_connection_window_size(2 * MIB)
                .http2_keepalive_interval(Some(config.keepalive.interval))
                .http2_keepalive_timeout(Some(config.keepalive.timeout))
                .max_concurrent_streams(streams)
                // the first layer is the outer one: a refusal at the door passes the oversize mapping
                // too, and every service of the port stands behind the door
                .layer(MapResponseLayer::new(oversize_as_resource_exhausted))
                .layer(door.clone())
                .add_service(service)
                .add_optional_service(vision)
                .serve_with_incoming_shutdown(connections, async move {
                    let _ = stopped.wait_for(|stop| *stop).await;
                })
                .await
        }
    };
    let server = async {
        let published = async {
            match ports.published {
                Some(port) => one(port.listener, port.tls, Some(PUBLISHED_STREAMS)).await,
                None => Ok(()),
            }
        };
        tokio::try_join!(one(ports.inner, None, None), published).map(|_| ())
    };
    tokio::pin!(server);
    tokio::select! {
        ended = &mut server => return ended,
        () = shutdown => {}
    }
    let until = Instant::now() + config.drain;
    handle.begin_drain();
    // a clip would use up the whole wait, and its caller be cut off without a word
    if let Some(desk) = desk {
        desk.stop();
    }
    tracing::info!(
        "stopping: draining {} requests in flight",
        handle.in_flight()
    );
    let _ = tokio::time::timeout_at(until, handle.wait_idle()).await;
    let _ = stop.send(true);
    close(server, &sever, until.min(Instant::now() + CLOSE)).await
}

#[cfg(test)]
mod tests {
    use tokio::net::TcpStream;

    use super::*;

    /// Read from the socket, not from the time an answer takes: a busy host takes 40 ms by itself.
    #[tokio::test]
    async fn every_accepted_connection_has_tcp_nodelay() {
        let accepted = async |wrap: fn(TcpListener) -> TcpIncoming| {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let addr = listener.local_addr().expect("address");
            let _caller = TcpStream::connect(addr).await.expect("connect");
            let stream = wrap(listener).next().await.expect("a connection");
            stream.expect("accepted").nodelay().expect("the option")
        };
        assert!(accepted(nodelay).await);
        assert!(
            !accepted(TcpIncoming::from).await,
            "the kernel sets it by itself: this proves nothing"
        );
    }

    #[test]
    fn only_the_oversize_status_is_remapped_and_nothing_else_in_the_response_changes() {
        let with = |status: &str| {
            http::Response::builder()
                .header("grpc-status", status)
                .header("grpc-message", "too%20large")
                .body(())
                .expect("response")
        };
        let mapped = oversize_as_resource_exhausted(with("11"));
        assert_eq!(mapped.headers()["grpc-status"], "8");
        assert_eq!(mapped.headers()["grpc-message"], "too%20large");
        for same in ["0", "3", "5", "8", "13", "14"] {
            assert_eq!(
                oversize_as_resource_exhausted(with(same)).headers()["grpc-status"],
                same
            );
        }
        let none = http::Response::builder().body(()).expect("response");
        assert!(
            oversize_as_resource_exhausted(none)
                .headers()
                .get("grpc-status")
                .is_none()
        );
    }
}
