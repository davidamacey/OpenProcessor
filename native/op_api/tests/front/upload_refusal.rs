//! A refusal reaches a client that is still sending (chapter 13). nginx with
//! `proxy_request_buffering off` writes the whole body before it reads the answer; when the front
//! answered early and closed with the rest of the body unread, the kernel reset the connection,
//! nginx logged "`writev()` failed (32: Broken pipe) while sending request to upstream" and the
//! browser got a 502 instead of the 413. RFC 9112 section 9.6 (Tear-down): a server that closes
//! with data still arriving risks a reset that erases the answer, so it reads and discards what is
//! left (nginx's own `lingering_close` does the same).
//! <https://www.rfc-editor.org/rfc/rfc9112.html#name-tear-down>

use std::sync::atomic::Ordering;

use http::StatusCode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::fake_python::{self, BOUNDARY, Mode, Part, multipart};
use crate::support::{Front, bounded, start_front};

/// Larger than the socket buffers of both ends, so the client is still writing when the front has
/// answered.
const PHOTO_BYTES: usize = 16 * 1024 * 1024;
const CHUNK: usize = 64 * 1024;

/// The answer to a client that sends all of `body` before it reads: its status and its body text.
async fn post_everything_then_read(front: &Front, path: &str, body: &[u8]) -> (StatusCode, String) {
    let mut socket = TcpStream::connect(front.addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: front\r\nConnection: close\r\n\
         Content-Type: multipart/form-data; boundary={BOUNDARY}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    socket.write_all(head.as_bytes()).await.unwrap();
    for chunk in body.chunks(CHUNK) {
        socket
            .write_all(chunk)
            .await
            .expect("the front reset the connection while the client was still sending");
    }
    let mut raw = Vec::new();
    socket
        .read_to_end(&mut raw)
        .await
        .expect("the answer was lost to a reset");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .and_then(|code| StatusCode::from_u16(code).ok())
        .unwrap_or_else(|| panic!("no status line in {text:?}"));
    (status, text)
}

#[tokio::test]
async fn a_413_for_a_quota_reaches_a_client_that_is_still_sending_the_photo() {
    bounded("a_413_for_a_quota_reaches_a_client_still_sending", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        *control.bytes_left.lock().unwrap() = Some(1000);
        let front = start_front(python, &[]).await;
        let photo = vec![b'x'; PHOTO_BYTES];
        let body = multipart(&[Part::File("big.jpg", &photo)]);
        let (status, text) =
            post_everything_then_read(&front, "/curation/projects/p601/ingest/upload", &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
        assert!(text.contains("quota_exceeded"), "{text}");
        assert!(
            control.uploaded.lock().unwrap().is_empty(),
            "nothing is committed"
        );
    })
    .await;
}

#[tokio::test]
async fn a_401_for_a_missing_credential_reaches_a_client_that_is_still_sending_the_photo() {
    bounded("a_401_reaches_a_client_still_sending", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        control.locked.store(true, Ordering::SeqCst);
        let front = start_front(python, &[]).await;
        let photo = vec![b'x'; PHOTO_BYTES];
        let body = multipart(&[Part::File("big.jpg", &photo)]);
        let (status, text) =
            post_everything_then_read(&front, "/curation/projects/p602/ingest/upload", &body).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
        assert!(text.contains("not_signed_in"), "{text}");
    })
    .await;
}
