//! The fallback upload: tus 1.0 over the core's own client, for when the platform has no
//! resumable session (`INTERFACE.md` section 7 item 6; chapter 17's Android always uses it).
//!
//! The protocol is the three requests of <https://tus.io/protocols/resumable-upload> (create with
//! `POST`, read the offset with `HEAD`, append with `PATCH`), written once by the maintained
//! client crate `tus-uploader` 0.1.0 (MIT or Apache-2.0, released 14 July 2026,
//! <https://docs.rs/tus-uploader/0.1.0/>), which this module drives through the core's `reqwest`
//! client: the same timeouts, TLS and credential as every other call.
//!
//! An upload is resumed from where the server says it is: the URL the server gave at creation is
//! kept in a small file beside the exported file (`<file>.tus`), so a restart, a cancel or a lost
//! connection continues with `HEAD` and appends the rest, never from zero. The headers of
//! `INTERFACE.md` section 7 item 2 travel as the tus `Upload-Metadata` of the creation, which
//! tusd's `pre-create` hook reads as it reads the headers of the iOS session.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tus_uploader::async_trait::async_trait;
use tus_uploader::http::header::AUTHORIZATION;
use tus_uploader::http::{HeaderMap, HeaderValue};
use tus_uploader::url::Url;
use tus_uploader::{
    Client, FileSource, NewUpload, Result as TusResult, Transport, TransportRequest,
    TransportResponse, UploadSource,
};

use super::{ApiClient, CancelToken, ClientError, Response, Transport as ApiTransport, refusal};
use crate::cancel::Cancelled;
use crate::store::assets::UploadRole;
use crate::upload_answer::{RawAnswer, Verdict, parse};

/// Bytes sent in one `PATCH`.
pub const CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// The server's answer to a finished upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadOutcome {
    /// The image id the server gave (`OP-Image-Id`); it differs from the one the core computed
    /// only after an imohash collision.
    pub image_id: String,
    /// What the server did (`OP-Result`: `accepted`, `duplicate` or `member`).
    pub result: String,
}

/// What to send.
#[derive(Debug, Clone)]
pub struct UploadJob {
    /// The exported file.
    pub file: PathBuf,
    /// Its role.
    pub role: UploadRole,
    /// The SHA-256 of the whole file in hex (`OP-Sha256`).
    pub sha256: String,
    /// The image id the core computed.
    pub image_id: String,
    /// For a member, the image id of its original (`OP-Of`).
    pub of_image_id: Option<String>,
    /// The resource's local reference, already hashed (`OP-Local-Ref`).
    pub local_ref: String,
    /// The name the platform gave the resource (`OP-Name`).
    pub original_name: Option<String>,
}

/// Bytes the server holds of the upload, told as they advance.
pub type OnProgress = Arc<dyn Fn(u64) + Send + Sync>;

/// An answer of the upload service that is not the protocol's success, in the shape the session
/// path reads ([`RawAnswer`]).
#[derive(Debug)]
pub(crate) struct Answered {
    pub(crate) status: u16,
    /// Only `Retry-After`, the one header of such an answer that is read.
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Vec<u8>,
}

impl Answered {
    /// The served code and sentence of a 4xx; a failure of the server otherwise.
    fn error(&self) -> ClientError {
        if !(400..500).contains(&self.status) {
            return ClientError::Server {
                status: self.status,
            };
        }
        refusal(&Response {
            status: self.status,
            body: self.body.clone(),
            retry_after: None,
        })
    }
}

/// Why an upload did not finish.
#[derive(Debug)]
pub(crate) enum UploadFailure {
    /// The server answered: the caller records what the answer says.
    Answered(Answered),
    /// There is no answer to read.
    Client(ClientError),
}

impl From<ClientError> for UploadFailure {
    fn from(error: ClientError) -> Self {
        Self::Client(error)
    }
}

impl From<Cancelled> for UploadFailure {
    fn from(cancelled: Cancelled) -> Self {
        Self::Client(cancelled.into())
    }
}

impl From<UploadFailure> for ClientError {
    fn from(failure: UploadFailure) -> Self {
        match failure {
            UploadFailure::Answered(answer) => answer.error(),
            UploadFailure::Client(error) => error,
        }
    }
}

/// Only a connection or a file that failed is [`ClientError::Offline`]; an answer of the server
/// keeps its status, body and `Retry-After`.
fn failed(error: &tus_uploader::Error) -> UploadFailure {
    match error {
        tus_uploader::Error::UnexpectedResponse {
            status,
            body,
            retry_after,
            ..
        } if !status.is_success() => UploadFailure::Answered(Answered {
            status: status.as_u16(),
            headers: retry_after
                .map(|wait| ("retry-after".to_owned(), wait.as_secs().to_string()))
                .into_iter()
                .collect(),
            body: body.clone().into_bytes(),
        }),
        tus_uploader::Error::Transport { .. } | tus_uploader::Error::Io(_) => {
            ClientError::Offline(error.to_string()).into()
        }
        other => ClientError::Protocol(other.to_string()).into(),
    }
}

/// Our transport: `tus-uploader`'s `reqwest` transport, remembering the headers of the last
/// answer, which carry `OP-Image-Id` and `OP-Result` after the last byte.
#[derive(Clone)]
struct Recording {
    inner: tus_uploader::ReqwestTransport,
    last: Arc<Mutex<Option<HeaderMap>>>,
}

#[async_trait]
impl Transport for Recording {
    async fn send(&self, request: TransportRequest) -> TusResult<TransportResponse> {
        let response = self.inner.send(request).await?;
        if let Ok(mut last) = self.last.lock() {
            *last = Some(response.headers().clone());
        }
        Ok(response)
    }
}

fn sidecar(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".tus");
    PathBuf::from(name)
}

/// The longest name sent, in bytes of UTF-8 (the server keeps at most 255).
pub const MAX_NAME_BYTES: usize = 255;

/// `name` cut to [`MAX_NAME_BYTES`] bytes at a character boundary, so the text stays valid UTF-8.
#[must_use]
pub fn clip_name(name: &str) -> &str {
    if name.len() <= MAX_NAME_BYTES {
        return name;
    }
    let mut end = MAX_NAME_BYTES;
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    &name[..end]
}

/// The fields every upload carries (`INTERFACE.md` section 7 item 2), in one place: the tus client
/// sends them as `Upload-Metadata`, and the shell's own session as headers of the same names.
/// `OP-Name` is the resource's original file name, when the platform gave one.
#[must_use]
pub fn upload_fields(
    library: &str,
    device_id: &str,
    role: UploadRole,
    sha256: &str,
    local_ref: &str,
    of_image_id: Option<&str>,
    original_name: Option<&str>,
) -> Vec<(String, String)> {
    let mut fields = vec![
        ("OP-Library".to_owned(), library.to_owned()),
        ("OP-Device".to_owned(), device_id.to_owned()),
        ("OP-Role".to_owned(), role.as_str().to_owned()),
        ("OP-Sha256".to_owned(), sha256.to_owned()),
        ("OP-Local-Ref".to_owned(), local_ref.to_owned()),
    ];
    if let Some(of) = of_image_id {
        fields.push(("OP-Of".to_owned(), of.to_owned()));
    }
    if let Some(name) = original_name.map(clip_name).filter(|name| !name.is_empty()) {
        fields.push(("OP-Name".to_owned(), name.to_owned()));
    }
    fields
}

fn gone(error: &tus_uploader::Error) -> bool {
    matches!(error, tus_uploader::Error::UnexpectedResponse { status, .. }
        if matches!(status.as_u16(), 404 | 410))
}

impl ApiClient {
    /// Upload `job` to the upload service at `upload_base_url` (the served `PhoneConfig`), creating
    /// the upload, or continuing the one kept in the file's sidecar from the offset the server
    /// reports.
    ///
    /// # Errors
    ///
    /// [`ClientError`]: [`ClientError::Offline`] for a connection that failed (call again to
    /// continue), [`ClientError::Cancelled`], [`ClientError::Server`] for a server that failed or
    /// asked the phone to wait, or the refusal of the server's hooks.
    pub async fn tus_upload(
        &self,
        upload_base_url: &str,
        job: &UploadJob,
        on_progress: Option<OnProgress>,
        cancel: &CancelToken,
    ) -> Result<UploadOutcome, ClientError> {
        Ok(self
            .tus_send(upload_base_url, job, on_progress, cancel)
            .await?)
    }

    /// [`Self::tus_upload`], handing the server's answer on as it came. The kept address of an
    /// upload the server refused by code is dropped: continuing it would report a success.
    pub(crate) async fn tus_send(
        &self,
        upload_base_url: &str,
        job: &UploadJob,
        on_progress: Option<OnProgress>,
        cancel: &CancelToken,
    ) -> Result<UploadOutcome, UploadFailure> {
        let ApiTransport::Http(http) = self.transport() else {
            // The stub has no upload service: the file counts as taken under its own id.
            return Ok(UploadOutcome {
                image_id: job.image_id.clone(),
                result: if job.of_image_id.is_some() {
                    "member"
                } else {
                    "accepted"
                }
                .into(),
            });
        };
        let last = Arc::new(Mutex::new(None));
        let transport = Recording {
            inner: http.client().clone().into(),
            last: Arc::clone(&last),
        };
        let mut headers = HeaderMap::new();
        if let Some(secret) = self.credential().get() {
            let mut value = HeaderValue::from_str(&format!("Bearer {secret}"))
                .map_err(|e| ClientError::Protocol(e.to_string()))?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }
        let endpoint =
            Url::parse(upload_base_url).map_err(|e| ClientError::Protocol(e.to_string()))?;
        let client = Client::with_transport(endpoint, transport)
            .with_headers(headers)
            .with_max_chunk_size(CHUNK_BYTES)
            .with_max_retries(0);
        let work = self.upload_file(&client, job, on_progress);
        if let Err(failure) = cancel.run(work).await? {
            if let UploadFailure::Answered(answer) = &failure
                && matches!(answer.error(), ClientError::Refused { code, .. } if !code.is_empty())
            {
                let _ = tokio::fs::remove_file(sidecar(&job.file)).await;
            }
            return Err(failure);
        }
        let _ = tokio::fs::remove_file(sidecar(&job.file)).await;
        let held: Vec<(String, String)> = last
            .lock()
            .ok()
            .and_then(|held| held.clone())
            .unwrap_or_default()
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect();
        let answer = RawAnswer {
            status: 204,
            headers: &held,
            body: &[],
        };
        let (image_id, result) = match parse(&answer, &std::collections::BTreeMap::new()) {
            Verdict::Accepted { image_id, result } => (image_id, result),
            Verdict::Refused { .. } | Verdict::Retry { .. } => (None, String::new()),
        };
        Ok(UploadOutcome {
            image_id: image_id.unwrap_or_else(|| job.image_id.clone()),
            result,
        })
    }

    async fn upload_file(
        &self,
        client: &Client<Recording>,
        job: &UploadJob,
        on_progress: Option<OnProgress>,
    ) -> Result<(), UploadFailure> {
        let io = |e: std::io::Error| ClientError::Offline(e.to_string());
        let mut progress = move |offset: u64, _total: u64| {
            if let Some(tell) = &on_progress {
                tell(offset);
            }
        };
        let sidecar = sidecar(&job.file);
        if let Ok(saved) = tokio::fs::read_to_string(&sidecar).await
            && let Ok(upload) = client.upload_at(saved.trim())
        {
            let source = FileSource::open(&job.file).await.map_err(|e| failed(&e))?;
            match upload.upload_with_progress(source, &mut progress).await {
                Ok(_) => return Ok(()),
                // The server forgot the upload (expired or removed): start a new one.
                Err(e) if gone(&e) => {}
                Err(e) => return Err(failed(&e)),
            }
        }
        let source = FileSource::open(&job.file).await.map_err(|e| failed(&e))?;
        let fields = upload_fields(
            self.library(),
            self.device_id(),
            job.role,
            &job.sha256,
            &job.local_ref,
            job.of_image_id.as_deref(),
            job.original_name.as_deref(),
        );
        let new = NewUpload::new(source.len(), fields.into_iter().collect::<HashMap<_, _>>());
        let (upload, _) = client.create_upload(new).await.map_err(|e| failed(&e))?;
        tokio::fs::write(&sidecar, upload.url().as_str())
            .await
            .map_err(io)?;
        upload
            .upload_with_progress(source, &mut progress)
            .await
            .map_err(|e| failed(&e))?;
        Ok(())
    }
}
