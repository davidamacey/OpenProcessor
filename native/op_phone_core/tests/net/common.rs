//! A bounded local server and a client for it.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use op_phone_core::client::http::HttpTransport;
use op_phone_core::client::{ApiClient, Credential, RetryPolicy, Transport};
use op_phone_core::store::Store;
use tokio::task::JoinHandle;

pub const DEVICE: &str = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";
pub const SECRET: &str = "op_test_0000_secret";
pub const LIBRARY: &str = "lib";
pub const KINDS: [&str; 3] = ["photo.v1", "album.v1", "album_member.v1"];

/// A running server, stopped when dropped.
pub struct Server {
    pub url: String,
    task: JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub async fn serve(router: Router) -> Server {
    let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    Server { url, task }
}

/// Retries that wait for milliseconds.
pub fn fast_retry() -> RetryPolicy {
    RetryPolicy {
        attempts: 4,
        base: Duration::from_millis(5),
        cap: Duration::from_millis(40),
    }
}

pub fn client_for(url: &str) -> ApiClient {
    ApiClient::new(
        Transport::Http(HttpTransport::new(url).unwrap()),
        LIBRARY,
        DEVICE,
        Credential::new(Some(SECRET.into())),
    )
    .with_retry(fast_retry())
}

/// The path of a phone route of the library.
pub fn route(tail: &str) -> String {
    format!("/curation/projects/{LIBRARY}/library/{tail}")
}

pub fn shared_store() -> Arc<Mutex<Store>> {
    Arc::new(Mutex::new(Store::open_in_memory().unwrap()))
}

pub fn kinds() -> Vec<String> {
    KINDS.iter().map(|k| (*k).to_owned()).collect()
}

/// The feed line of photo number `n`; its ack is `photo.v1:<100 + n>:<n>:0`.
pub fn photo_line(n: u64) -> String {
    format!(
        r#"{{"type":"photo.v1","data":{{"image_id":"p{n}","aspect":1.5,"thumbhash":null,"taken_local":null,"taken_utc":null,"favourite":false,"in_timeline":true,"media":"photo","duration_s":null,"stack_id":null,"stack_pick":"none","badges":[],"alt":"Photo","updated":"2026-12-01T10:00:00Z"}},"ack":"photo.v1:{}:{n}:0"}}"#,
        100 + n
    )
}

/// The last line of a stream: every kind at horizon 200.
pub const COMPLETE: &str = r#"{"type":"sync.complete.v1","data":{"horizon":"200","acks":["photo.v1:200:0:0","album.v1:200:0:0","album_member.v1:200:0:0"]},"ack":"photo.v1:200:0:0"}"#;
