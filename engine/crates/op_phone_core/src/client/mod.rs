//! The phone core's HTTP client: one place that knows the routes, the credential, the timeouts
//! and the retry rule, over a [`Transport`] that is either the network or the stub.
//!
//! * Every call has a timeout: 10 s to connect, 30 s for a whole JSON call, 60 s without a byte
//!   for a streamed body (the feed, a picture, an upload chunk). A feed is read for as long as it
//!   sends, so it has no total limit.
//! * A call is retried only on a 503 and on a connection error or timeout, and only when the route
//!   is idempotent (the device-code exchange is single use and is never repeated), with a capped
//!   exponential back-off that honours a `Retry-After` of the server up to the cap. A 4xx is the
//!   server's answer and is never retried.
//! * The credential is handed in by the shell (from its keychain) and held in memory only; it is
//!   never written to the store or the log.
//! * Every wait can be cancelled with a [`CancelToken`]: the foreign-function layer has no native
//!   cancellation (<https://mozilla.github.io/uniffi-rs/latest/futures.html>).

use std::fmt;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::wire::SyncStreamRequest;

pub mod backup;
pub mod covers;
pub mod devices;
pub mod directory;
pub mod download;
pub mod feed;
pub mod hints;
pub mod http;
pub mod library;
pub mod media;
pub mod pin;
pub mod titles;
pub mod tus;

pub use crate::cancel::CancelToken;
use crate::stub::StubTransport;

/// Seconds allowed to open a connection.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Seconds allowed for one whole JSON call.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Seconds a streamed body may stay silent.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(60);
/// The most bytes read for one buffered answer.
pub const MAX_ANSWER_BYTES: usize = 64 * 1024 * 1024;

/// Why a call failed, in the words the shell can act on.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ClientError {
    /// The server could not be reached or went silent (after the retries of an idempotent call).
    #[error("the server cannot be reached: {0}")]
    Offline(String),
    /// The server refused the call: its error code and its served sentence.
    #[error("refused ({status}, {code}): {message}")]
    Refused {
        /// The HTTP status.
        status: u16,
        /// The served error code (`detail.error`), or empty when the body had none.
        code: String,
        /// The served sentence (`detail.message`), or empty.
        message: String,
    },
    /// The server failed (5xx) and kept failing after the retries.
    #[error("the server failed ({status})")]
    Server {
        /// The HTTP status.
        status: u16,
    },
    /// The caller cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The answer was not what the contract says.
    #[error("the server's answer is not understood: {0}")]
    Protocol(String),
}

impl From<crate::cancel::Cancelled> for ClientError {
    fn from(_: crate::cancel::Cancelled) -> Self {
        Self::Cancelled
    }
}

/// A call that did not reach the server's logic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportError(pub String);

/// The routes the phone calls, under `{L}` = `/curation/projects/{library}/library`
/// (`INTERFACE.md` section 10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route<'a> {
    /// `POST {L}/phone/sync/stream`.
    SyncStream,
    /// `POST {L}/phone/sync/ack`.
    SyncAck,
    /// `DELETE {L}/phone/sync/ack`.
    SyncReset,
    /// `GET {L}/phone/config`.
    Config,
    /// `PUT {L}/phone/devices/{device_id}`.
    PutDevice,
    /// `POST {L}/phone/backup/check`.
    BackupCheck,
    /// `POST {L}/phone/backup/verify`.
    BackupVerify,
    /// `POST {L}/imports/phone/batch`.
    ImportBatch,
    /// `GET {L}/phone/photos/{image_id}/thumbnail`.
    Thumbnail(&'a str),
    /// `GET {L}/phone/photos/{image_id}/preview`.
    Preview(&'a str),
    /// `GET {L}/phone/shared/{share_id}/photos/{image_id}/thumbnail`: a photo of an album shared
    /// with the person (the share's own picture, never the owner's route).
    SharedThumbnail(&'a str, &'a str),
    /// `GET {L}/phone/shared/{share_id}/photos/{image_id}/preview`.
    SharedPreview(&'a str, &'a str),
    /// `GET {L}/photos/{image_id}`: one photo's detail.
    PhotoDetail(&'a str),
    /// `POST {L}/photos/annotations`: the favourite act.
    Annotate,
    /// `POST {L}/photos/trash`: move photos to the library's trash.
    Trash,
    /// `POST {L}/photos/restore`: move photos out of the trash.
    Restore,
    /// `GET {L}/phone/photos/{image_id}/original`: the stored original file.
    Original(&'a str),
    /// `GET {L}/phone/photos/{image_id}/members/{role}`: `motion` or `edited`.
    Member(&'a str, &'a str),
    /// `POST /curation/auth/device/token` (outside the library).
    DeviceToken,
    /// `POST /curation/auth/device/pairing/preview` (outside the library, public): whose account and
    /// which library a pairing code from the signed-in computer joins.
    PairingPreview,
    /// `POST /curation/auth/device/pairing/claim` (outside the library, public): ask to join.
    PairingClaim,
    /// `POST /curation/auth/device/pairing/token` (outside the library, public): poll for the key.
    PairingToken,
    /// `GET /curation/auth/status` (outside the library, public).
    AuthStatus,
    /// `GET /curation/projects?selectable=true&limit=200[&cursor=..]` (outside the library): the
    /// projects the credential may open, one page after the cursor.
    ListProjects(Option<&'a str>),
    /// `DELETE {L}/phone/devices/{device_id}[?keep_key=true]`.
    ForgetDevice {
        /// Ask the server to drop the device but leave this phone's key working.
        keep_key: bool,
    },
    /// `DELETE /curation/auth/device/key` (outside the library): the key that signs the call ends.
    EndOwnKey,
    /// `POST {L}/phone/hints`.
    Hints,
    /// `POST {L}/phone/photos/redaction`: what to draw over the thumbnails of a grid.
    PhotoCovers,
    /// `GET {L}/phone/title_requests?device_id=&cursor=`.
    TitleRequests {
        /// The device asking.
        device_id: &'a str,
        /// The page after this cursor, or the first page.
        cursor: Option<&'a str>,
    },
    /// `POST {L}/phone/title_drafts`.
    TitleDrafts,
}

impl Route<'_> {
    /// Every route without a parameter, for the stub's coverage test.
    #[cfg(any(test, feature = "test-support"))]
    pub const FIXED: [Route<'static>; 22] = [
        Route::SyncStream,
        Route::SyncAck,
        Route::SyncReset,
        Route::Config,
        Route::PutDevice,
        Route::BackupCheck,
        Route::BackupVerify,
        Route::ImportBatch,
        Route::DeviceToken,
        Route::PairingPreview,
        Route::PairingClaim,
        Route::PairingToken,
        Route::AuthStatus,
        Route::ListProjects(None),
        Route::ForgetDevice { keep_key: false },
        Route::EndOwnKey,
        Route::Hints,
        Route::PhotoCovers,
        Route::TitleDrafts,
        Route::Annotate,
        Route::Trash,
        Route::Restore,
    ];

    /// The HTTP method.
    #[must_use]
    pub fn method(&self) -> &'static str {
        match self {
            Self::SyncStream
            | Self::SyncAck
            | Self::BackupCheck
            | Self::BackupVerify
            | Self::ImportBatch
            | Self::Hints
            | Self::PhotoCovers
            | Self::TitleDrafts
            | Self::Annotate
            | Self::Trash
            | Self::Restore
            | Self::DeviceToken
            | Self::PairingPreview
            | Self::PairingClaim
            | Self::PairingToken => "POST",
            Self::SyncReset | Self::ForgetDevice { .. } | Self::EndOwnKey => "DELETE",
            Self::PutDevice => "PUT",
            Self::Config
            | Self::Thumbnail(_)
            | Self::Preview(_)
            | Self::SharedThumbnail(..)
            | Self::SharedPreview(..)
            | Self::PhotoDetail(_)
            | Self::Original(_)
            | Self::Member(..)
            | Self::AuthStatus
            | Self::TitleRequests { .. }
            | Self::ListProjects(_) => "GET",
        }
    }

    /// The query string pairs, in order; the transport encodes them.
    #[must_use]
    pub fn query(&self) -> Vec<(&'static str, &str)> {
        match self {
            Self::ListProjects(cursor) => {
                let mut pairs = vec![("selectable", "true"), ("limit", "200")];
                pairs.extend(cursor.map(|c| ("cursor", c)));
                pairs
            }
            Self::TitleRequests { device_id, cursor } => {
                let mut pairs = vec![("device_id", *device_id)];
                pairs.extend(cursor.map(|c| ("cursor", c)));
                pairs
            }
            Self::ForgetDevice { keep_key: true } => vec![("keep_key", "true")],
            _ => Vec::new(),
        }
    }

    /// Whether a repeat of the call changes nothing more than the first did.
    #[must_use]
    pub fn idempotent(&self) -> bool {
        // a claim happens once and an approved poll spends the code: neither is sent twice
        !matches!(
            self,
            Self::DeviceToken | Self::PairingClaim | Self::PairingToken
        )
    }

    /// The path below the server's address, for `library` and `device_id`.
    #[must_use]
    pub fn path(&self, library: &str, device_id: &str) -> String {
        let base = format!("/curation/projects/{library}/library");
        match self {
            Self::SyncStream => format!("{base}/phone/sync/stream"),
            Self::SyncAck | Self::SyncReset => format!("{base}/phone/sync/ack"),
            Self::Config => format!("{base}/phone/config"),
            Self::PutDevice | Self::ForgetDevice { .. } => {
                format!("{base}/phone/devices/{device_id}")
            }
            Self::BackupCheck => format!("{base}/phone/backup/check"),
            Self::BackupVerify => format!("{base}/phone/backup/verify"),
            Self::ImportBatch => format!("{base}/imports/phone/batch"),
            Self::Hints => format!("{base}/phone/hints"),
            Self::PhotoCovers => format!("{base}/phone/photos/redaction"),
            Self::TitleRequests { .. } => format!("{base}/phone/title_requests"),
            Self::TitleDrafts => format!("{base}/phone/title_drafts"),
            Self::PhotoDetail(id) => format!("{base}/photos/{id}"),
            Self::Annotate => format!("{base}/photos/annotations"),
            Self::Trash => format!("{base}/photos/trash"),
            Self::Restore => format!("{base}/photos/restore"),
            Self::Original(id) => format!("{base}/phone/photos/{id}/original"),
            Self::Member(id, role) => format!("{base}/phone/photos/{id}/members/{role}"),
            Self::Thumbnail(id) => format!("{base}/phone/photos/{id}/thumbnail"),
            Self::Preview(id) => format!("{base}/phone/photos/{id}/preview"),
            Self::SharedThumbnail(share, id) => {
                format!("{base}/phone/shared/{share}/photos/{id}/thumbnail")
            }
            Self::SharedPreview(share, id) => {
                format!("{base}/phone/shared/{share}/photos/{id}/preview")
            }
            Self::DeviceToken => "/curation/auth/device/token".to_owned(),
            Self::PairingPreview => "/curation/auth/device/pairing/preview".to_owned(),
            Self::PairingClaim => "/curation/auth/device/pairing/claim".to_owned(),
            Self::PairingToken => "/curation/auth/device/pairing/token".to_owned(),
            Self::AuthStatus => "/curation/auth/status".to_owned(),
            Self::EndOwnKey => "/curation/auth/device/key".to_owned(),
            Self::ListProjects(_) => "/curation/projects".to_owned(),
        }
    }
}

/// One call, as a transport sees it.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    /// The route.
    pub route: Route<'a>,
    /// The JSON body, when the route has one.
    pub body: Option<Vec<u8>>,
    /// `Range: bytes=<n>-`: the answer starts at this byte (a resumed download).
    pub range_from: Option<u64>,
}

/// A buffered answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    /// The HTTP status.
    pub status: u16,
    /// The body.
    pub body: Vec<u8>,
    /// The server's `Retry-After`, in seconds, when it sent one.
    pub retry_after: Option<u64>,
}

/// The seconds of a `Retry-After` header value. RFC 9110 section 10.2.3 allows an HTTP-date or
/// `delay-seconds` (`1*DIGIT`); the server's hooks send seconds, so only that form is read, and
/// anything else (a date, a sign, a fraction, a number too large) is no wait at all.
#[must_use]
pub fn delay_seconds(value: &str) -> Option<u64> {
    let digits = value.trim();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The body of a streamed answer, read chunk by chunk.
#[derive(Debug)]
pub enum ByteStream {
    /// A network body.
    Http(reqwest::Response),
    /// Prepared chunks.
    Stub(std::collections::VecDeque<Vec<u8>>),
}

impl ByteStream {
    /// A header of the answer, as text.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<String> {
        match self {
            Self::Http(response) => response
                .headers()
                .get(name)?
                .to_str()
                .ok()
                .map(str::to_owned),
            Self::Stub(_) => None,
        }
    }

    /// The length the server announced for the body.
    #[must_use]
    pub fn content_length(&self) -> Option<u64> {
        match self {
            Self::Http(response) => response.content_length(),
            Self::Stub(chunks) => Some(chunks.iter().map(|c| c.len() as u64).sum()),
        }
    }

    /// The next chunk, or `None` at the end of the body.
    ///
    /// # Errors
    ///
    /// [`TransportError`] when the connection broke or went silent.
    pub async fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, TransportError> {
        match self {
            Self::Http(response) => response
                .chunk()
                .await
                .map(|chunk| chunk.map(|bytes| bytes.to_vec()))
                .map_err(|e| TransportError(e.without_url().to_string())),
            Self::Stub(chunks) => Ok(chunks.pop_front()),
        }
    }
}

/// Where calls go: the network or the stub.
#[derive(Debug, Clone)]
pub enum Transport {
    /// The server.
    Http(http::HttpTransport),
    /// The wire examples of the contract (screens and tests).
    Stub(Arc<StubTransport>),
}

/// The secret of the device's key, held in memory.
#[derive(Clone, Default)]
pub struct Credential(Arc<RwLock<Option<String>>>);

impl Credential {
    /// A credential holding `secret`.
    #[must_use]
    pub fn new(secret: Option<String>) -> Self {
        Self(Arc::new(RwLock::new(secret)))
    }

    /// Replace the secret (after the device connect, or on sign-out with `None`).
    pub fn set(&self, secret: Option<String>) {
        if let Ok(mut held) = self.0.write() {
            *held = secret;
        }
    }

    /// The secret, when there is one.
    #[must_use]
    pub fn get(&self) -> Option<String> {
        self.0.read().ok().and_then(|held| held.clone())
    }
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.get().is_some() {
            "Credential(held)"
        } else {
            "Credential(none)"
        })
    }
}

/// How a call is repeated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// The most attempts, the first included.
    pub attempts: u32,
    /// The wait before the first repeat.
    pub base: Duration,
    /// The longest wait.
    pub cap: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            attempts: 4,
            base: Duration::from_millis(500),
            cap: Duration::from_secs(8),
        }
    }
}

impl RetryPolicy {
    /// The wait before repeat number `repeat` (from 1): doubled each time, never above the cap, and
    /// at least the server's `Retry-After` when that fits under the cap.
    #[must_use]
    pub fn wait(&self, repeat: u32, retry_after: Option<u64>) -> Duration {
        let doubled = self
            .base
            .saturating_mul(2_u32.saturating_pow(repeat.saturating_sub(1)));
        let asked = retry_after.map_or(Duration::ZERO, Duration::from_secs);
        doubled.max(asked).min(self.cap)
    }
}

/// The client of one library of one server for one device.
#[derive(Debug, Clone)]
pub struct ApiClient {
    transport: Transport,
    library: String,
    device_id: String,
    credential: Credential,
    retry: RetryPolicy,
}

impl ApiClient {
    /// A client over `transport`.
    #[must_use]
    pub fn new(
        transport: Transport,
        library: &str,
        device_id: &str,
        credential: Credential,
    ) -> Self {
        Self {
            transport,
            library: library.to_owned(),
            device_id: device_id.to_owned(),
            credential,
            retry: RetryPolicy::default(),
        }
    }

    /// The same client with another retry rule (tests wait for milliseconds).
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// The device's id.
    #[must_use]
    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    /// The retry rule.
    #[must_use]
    pub fn retry(&self) -> RetryPolicy {
        self.retry
    }

    /// The transport (the upload code asks whether it is the stub).
    #[must_use]
    pub fn transport(&self) -> &Transport {
        &self.transport
    }

    /// The credential's holder (the shell sets it after the device connect).
    #[must_use]
    pub fn credential(&self) -> &Credential {
        &self.credential
    }

    /// The library's slug.
    #[must_use]
    pub fn library(&self) -> &str {
        &self.library
    }

    /// This client's credential and transport, bound to another library and device.
    fn bound_to(&self, library: &str, device_id: &str) -> Self {
        Self {
            library: library.to_owned(),
            device_id: device_id.to_owned(),
            ..self.clone()
        }
    }

    pub(crate) fn path(&self, route: &Route<'_>) -> String {
        route.path(&self.library, &self.device_id)
    }

    async fn send_once(&self, request: &Request<'_>) -> Result<Response, TransportError> {
        match &self.transport {
            Transport::Http(http) => {
                http.send(
                    request,
                    &self.path(&request.route),
                    self.credential.get().as_deref(),
                )
                .await
            }
            Transport::Stub(stub) => stub.send(request),
        }
    }

    /// Send a request, retrying a 503 and a connection error when the route allows, and map the
    /// answer to a success body or a [`ClientError`].
    async fn send(
        &self,
        request: &Request<'_>,
        cancel: &CancelToken,
    ) -> Result<Response, ClientError> {
        let attempts = if request.route.idempotent() {
            self.retry.attempts.max(1)
        } else {
            1
        };
        let mut repeat = 0;
        loop {
            let outcome = cancel.run(self.send_once(request)).await?;
            let (error, retry_after) = match outcome {
                Ok(response) if response.status == 503 => {
                    (ClientError::Server { status: 503 }, response.retry_after)
                }
                Ok(response) if response.status >= 500 => {
                    return Err(ClientError::Server {
                        status: response.status,
                    });
                }
                Ok(response) if response.status >= 400 => return Err(refusal(&response)),
                Ok(response) => return Ok(response),
                Err(TransportError(message)) => (ClientError::Offline(message), None),
            };
            repeat += 1;
            if repeat >= attempts {
                return Err(error);
            }
            cancel
                .run(tokio::time::sleep(self.retry.wait(repeat, retry_after)))
                .await?;
        }
    }

    /// Call a route with a JSON body and read the JSON answer.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn call<T: DeserializeOwned>(
        &self,
        route: Route<'_>,
        body: Option<&impl Serialize>,
        cancel: &CancelToken,
    ) -> Result<T, ClientError> {
        let response = self.send(&request_of(route, body)?, cancel).await?;
        serde_json::from_slice(&response.body).map_err(|e| ClientError::Protocol(e.to_string()))
    }

    /// Call a route whose answer has no body (204).
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn call_empty(
        &self,
        route: Route<'_>,
        body: Option<&impl Serialize>,
        cancel: &CancelToken,
    ) -> Result<(), ClientError> {
        self.send(&request_of(route, body)?, cancel).await?;
        Ok(())
    }

    /// Call a route that answers bytes (a picture).
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn call_bytes(
        &self,
        route: Route<'_>,
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, ClientError> {
        let none: Option<&()> = None;
        Ok(self.send(&request_of(route, none)?, cancel).await?.body)
    }

    /// Open the feed: the answer streams, so only the opening is retried.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn open_stream(
        &self,
        request: &SyncStreamRequest,
        cancel: &CancelToken,
    ) -> Result<ByteStream, ClientError> {
        let request = request_of(Route::SyncStream, Some(request))?;
        let (status, stream) = self.open_raw(&request, cancel).await?;
        if status < 400 {
            return Ok(stream);
        }
        Err(rejected(status, stream).await)
    }

    /// Open a call whose answer streams: a 503 and a connection error are retried, any other status
    /// is returned with the body for the caller to judge (a download reads a `206` and a `416`).
    ///
    /// # Errors
    ///
    /// [`ClientError`] when the retries ran out, or the call was cancelled.
    pub async fn open_raw(
        &self,
        request: &Request<'_>,
        cancel: &CancelToken,
    ) -> Result<(u16, ByteStream), ClientError> {
        let attempts = self.retry.attempts.max(1);
        let mut repeat = 0;
        loop {
            let opened = cancel
                .run(async {
                    match &self.transport {
                        Transport::Http(http) => {
                            http.open(
                                request,
                                &self.path(&request.route),
                                self.credential.get().as_deref(),
                            )
                            .await
                        }
                        Transport::Stub(stub) => stub.open(request),
                    }
                })
                .await?;
            let (error, retry_after) = match opened {
                Ok((503, retry_after, _)) => (ClientError::Server { status: 503 }, retry_after),
                Ok((status, _, stream)) => return Ok((status, stream)),
                Err(TransportError(message)) => (ClientError::Offline(message), None),
            };
            repeat += 1;
            if repeat >= attempts {
                return Err(error);
            }
            cancel
                .run(tokio::time::sleep(self.retry.wait(repeat, retry_after)))
                .await?;
        }
    }
}

/// The error of an answer that is not a success: the served refusal of a 4xx, the failure of a 5xx.
pub(crate) async fn rejected(status: u16, stream: ByteStream) -> ClientError {
    if status < 400 {
        return ClientError::Protocol(format!(
            "the server answered {status}, which is not expected"
        ));
    }
    let body = drain(stream).await;
    if status >= 500 {
        return ClientError::Server { status };
    }
    refusal(&Response {
        status,
        body,
        retry_after: None,
    })
}

async fn drain(mut stream: ByteStream) -> Vec<u8> {
    let mut body = Vec::new();
    while let Ok(Some(chunk)) = stream.next_chunk().await {
        body.extend_from_slice(&chunk);
        if body.len() > 64 * 1024 {
            break;
        }
    }
    body
}

fn request_of<'a>(
    route: Route<'a>,
    body: Option<&impl Serialize>,
) -> Result<Request<'a>, ClientError> {
    let body = body
        .map(|b| serde_json::to_vec(b).map_err(|e| ClientError::Protocol(e.to_string())))
        .transpose()?;
    Ok(Request {
        route,
        body,
        range_from: None,
    })
}

/// The refusal of a 4xx: the served code and sentence of `{"detail": {"error", "message"}}`.
pub(crate) fn refusal(response: &Response) -> ClientError {
    let detail: serde_json::Value =
        serde_json::from_slice(&response.body).unwrap_or(serde_json::Value::Null);
    let text = |key: &str| {
        detail
            .pointer(&format!("/detail/{key}"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    ClientError::Refused {
        status: response.status,
        code: text("error"),
        message: text("message"),
    }
}
