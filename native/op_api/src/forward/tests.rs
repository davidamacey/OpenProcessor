//! The forwarder against a hand-made upstream that goes away and comes back, as the Python API
//! does when it restarts.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Request;
use http::uri::{Authority, Scheme};
use http::{Method, StatusCode};
use http_body_util::BodyExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket};
use tokio::task::JoinHandle;

use super::Forwarder;
use super::trusted::{TrustedFronts, TrustedSpec};
use crate::metrics::Metrics;
use crate::settings::Upstream;

const WAIT: Duration = Duration::from_millis(1500);
const RETRY: Duration = Duration::from_millis(20);
/// No test of this file may run longer than this; a hang is a failure, not a stuck suite.
const DEADLINE: Duration = Duration::from_secs(20);

fn peer() -> SocketAddr {
    "127.0.0.1:50000".parse().unwrap()
}

fn forwarder(addr: SocketAddr) -> Forwarder {
    let upstream = Upstream {
        scheme: Scheme::HTTP,
        authority: Authority::from_maybe_shared(addr.to_string()).unwrap(),
    };
    Forwarder::build(
        upstream,
        Duration::from_secs(2),
        WAIT,
        RETRY,
        Arc::new(Metrics::new()),
        TrustedFronts::fixed(&TrustedSpec::default()),
    )
}

/// An upstream address that can be taken down and brought back without anyone else being able to
/// take it in between: `serving` listens, `placeholder` is bound to the same port (both set
/// `SO_REUSEPORT`, which lets a second socket bind a port that is in use,
/// <https://man7.org/linux/man-pages/man7/socket.7.html>) and does not listen. While `serving` is
/// open connections go to it; once it is dropped every connection is refused, since a socket that
/// is bound and not listening answers with a reset, and the port is never free. Calling `listen`
/// on the placeholder brings the upstream back on the same address.
fn restartable_upstream() -> (TcpListener, TcpSocket, SocketAddr) {
    let first = TcpSocket::new_v4().unwrap();
    first.set_reuseport(true).unwrap();
    first.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = first.local_addr().unwrap();
    let placeholder = TcpSocket::new_v4().unwrap();
    placeholder.set_reuseport(true).unwrap();
    placeholder.bind(addr).unwrap();
    (first.listen(16).unwrap(), placeholder, addr)
}

/// Answers each connection once with the request body it was sent, then closes it.
fn echo_upstream(listener: TcpListener) -> JoinHandle<()> {
    tokio::spawn(serve(listener))
}

async fn serve(listener: TcpListener) {
    loop {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let mut seen = Vec::new();
        let mut chunk = [0u8; 1024];
        let body_at = loop {
            let n = socket.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break None;
            }
            seen.extend_from_slice(&chunk[..n]);
            if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                break Some(at + 4);
            }
        };
        let Some(body_at) = body_at else { continue };
        let head = String::from_utf8_lossy(&seen[..body_at]).to_lowercase();
        let length: usize = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        while seen.len() < body_at + length {
            let n = socket.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            seen.extend_from_slice(&chunk[..n]);
        }
        let body = &seen[body_at..];
        let answer = format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        let _ = socket.write_all(answer.as_bytes()).await;
        let _ = socket.write_all(body).await;
        let _ = socket.shutdown().await;
    }
}

async fn send(forwarder: &Forwarder, body: &'static str) -> (StatusCode, Option<String>, Vec<u8>) {
    let request = Request::builder()
        .method(Method::POST)
        .uri("/echo")
        .header("content-length", body.len())
        .body(Body::from(body))
        .unwrap();
    let response = forwarder.forward(peer(), request).await;
    let (parts, body) = response.into_parts();
    let retry = parts
        .headers
        .get("retry-after")
        .map(|v| v.to_str().unwrap().to_owned());
    let bytes = body.collect().await.unwrap().to_bytes().to_vec();
    (parts.status, retry, bytes)
}

async fn bounded<T>(what: &str, work: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(DEADLINE, work)
        .await
        .unwrap_or_else(|_| panic!("{what}: not finished in {DEADLINE:?}"))
}

#[tokio::test]
async fn a_request_waits_for_an_upstream_that_was_up_and_comes_back() {
    bounded("comes back", async {
        let (listener, placeholder, addr) = restartable_upstream();
        let front = forwarder(addr);
        let stub = echo_upstream(listener);
        assert_eq!(send(&front, "first").await.0, StatusCode::OK);
        stub.abort();
        let _ = stub.await;

        let back = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            serve(placeholder.listen(16).unwrap()).await;
        });
        let (status, _, body) = send(&front, "after the restart").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, b"after the restart");
        back.abort();
    })
    .await;
}

#[tokio::test]
async fn the_wait_is_bounded_and_ends_in_the_503_with_retry_after() {
    bounded("bounded wait", async {
        let (listener, _placeholder, addr) = restartable_upstream();
        let front = forwarder(addr);
        let stub = echo_upstream(listener);
        assert_eq!(send(&front, "first").await.0, StatusCode::OK);
        stub.abort();
        let _ = stub.await;

        let started = Instant::now();
        let (status, retry, _) = send(&front, "nobody home").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry.as_deref(), Some("5"));
        let waited = started.elapsed();
        assert!(
            waited >= WAIT.checked_sub(RETRY * 2).unwrap(),
            "gave up after {waited:?}, before {WAIT:?}"
        );
        assert!(waited < WAIT * 3, "waited {waited:?}");
    })
    .await;
}

#[tokio::test]
async fn an_upstream_that_was_never_reachable_is_answered_at_once() {
    bounded("never reachable", async {
        let refusing = TcpSocket::new_v4().unwrap();
        refusing.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = refusing.local_addr().unwrap();
        let front = forwarder(addr);

        let started = Instant::now();
        let (status, retry, _) = send(&front, "x").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry.as_deref(), Some("5"));
        assert!(started.elapsed() < WAIT / 2, "{:?}", started.elapsed());
    })
    .await;
}
