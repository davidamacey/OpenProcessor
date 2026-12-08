//! Trusting a server by the key of its certificate: the connect code carries the pin, so a phone
//! reaches an install that signs its certificate with its own authority with nothing installed.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use op_phone_core::client::http::HttpTransport;
use op_phone_core::client::{ApiClient, CancelToken, ClientError, Credential, Transport};
use rcgen::{CertificateParams, KeyPair, PublicKeyData};
use rustls::ServerConfig;
use rustls::crypto::ring;
use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;

use super::common::{DEVICE, LIBRARY, SECRET, fast_retry};

const STATUS: &str = r#"{"setup_required":false,"setup_message":null,"methods":[]}"#;

/// An https server with a self-signed certificate, and the pin of that certificate's key.
struct TlsServer {
    url: String,
    pin: String,
    task: JoinHandle<()>,
}

impl Drop for TlsServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn pin_of(key: &KeyPair) -> String {
    base64::engine::general_purpose::STANDARD.encode(Sha256::digest(key.subject_public_key_info()))
}

async fn serve_tls(mutate: impl FnOnce(&mut CertificateParams)) -> TlsServer {
    let key = KeyPair::generate().unwrap();
    let mut params = CertificateParams::new(vec!["localhost".to_owned()]).unwrap();
    mutate(&mut params);
    let cert = params.self_signed(&key).unwrap();
    let config = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
        )
        .unwrap();
    let acceptor = TlsAcceptor::from(Arc::new(config));
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let url = format!(
        "https://127.0.0.1:{}",
        listener.local_addr().unwrap().port()
    );
    let task = tokio::spawn(async move {
        loop {
            let Ok((socket, _)) = listener.accept().await else {
                return;
            };
            let acceptor = acceptor.clone();
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(socket).await else {
                    return;
                };
                let mut seen = Vec::new();
                let mut chunk = [0_u8; 1024];
                while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
                    match tls.read(&mut chunk).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => seen.extend_from_slice(&chunk[..n]),
                    }
                }
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{STATUS}",
                    STATUS.len()
                );
                let _ = tls.write_all(answer.as_bytes()).await;
                let _ = tls.shutdown().await;
            });
        }
    });
    TlsServer {
        url,
        pin: pin_of(&key),
        task,
    }
}

fn client(url: &str, pin: Option<&str>) -> ApiClient {
    let transport = match pin {
        Some(pin) => HttpTransport::pinned(url, pin).unwrap(),
        None => HttpTransport::new(url).unwrap(),
    };
    ApiClient::new(
        Transport::Http(transport),
        LIBRARY,
        DEVICE,
        Credential::new(Some(SECRET.into())),
    )
    .with_retry(fast_retry())
}

async fn status(client: &ApiClient) -> Result<bool, ClientError> {
    tokio::time::timeout(
        Duration::from_secs(20),
        client.auth_status(&CancelToken::new()),
    )
    .await
    .unwrap()
    .map(|answer| answer.setup_required)
}

#[tokio::test]
async fn a_server_whose_key_is_the_pin_is_trusted_with_no_authority_installed() {
    let server = serve_tls(|_| {}).await;
    assert!(
        !status(&client(&server.url, Some(&server.pin)))
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn a_server_with_another_key_is_refused_and_the_message_says_to_scan_the_code_again() {
    let server = serve_tls(|_| {}).await;
    let other = serve_tls(|_| {}).await;
    let refused = status(&client(&server.url, Some(&other.pin)))
        .await
        .unwrap_err();
    let ClientError::Offline(message) = refused else {
        panic!("a certificate that is not the pinned one is refused as unreachable: {refused:?}");
    };
    assert!(
        message.contains("Scan the connect code"),
        "the app shows this sentence: {message}"
    );
}

#[tokio::test]
async fn an_expired_certificate_is_refused_even_when_its_key_is_the_pin() {
    let server = serve_tls(|params| {
        params.not_before = rcgen::date_time_ymd(2020, 1, 1);
        params.not_after = rcgen::date_time_ymd(2021, 1, 1);
    })
    .await;
    assert!(
        status(&client(&server.url, Some(&server.pin)))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn without_a_pin_a_self_signed_certificate_is_not_trusted() {
    let server = serve_tls(|_| {}).await;
    assert!(status(&client(&server.url, None)).await.is_err());
}

#[test]
fn a_pin_that_is_not_a_base64_sha256_is_refused_when_the_transport_is_built() {
    for bad in ["", "not base64!", "AAAA"] {
        assert!(
            HttpTransport::pinned("https://photos.example.org", bad).is_err(),
            "{bad:?}"
        );
    }
}

#[test]
fn a_pin_needs_an_https_address() {
    let pin = base64::engine::general_purpose::STANDARD.encode([7_u8; 32]);
    assert!(HttpTransport::pinned("http://photos.example.org", &pin).is_err());
}
