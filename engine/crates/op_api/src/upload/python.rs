//! The calls the upload route makes to the Python API, with `reqwest`
//! (<https://docs.rs/reqwest/0.13.5/reqwest/struct.ClientBuilder.html>): one connect timeout and one
//! total timeout on the client, JSON in and out, no proxy. A call that never connected is safe to
//! send again, so it is `Unavailable`. So is a call that timed out: the client's resend is safe
//! because the landing files of the first try are gone and the content key makes a second ingest of
//! the same bytes a duplicate. Any other failure of a sent call is `Failed`.

use axum::body::Bytes;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, HeaderValue, StatusCode};
use op_ingest::upload::{SinkBatch, SinkError};
use reqwest::Response;

use super::PyCall;
use super::share::{ShareKind, ShareMark};
use super::wire::{ProjectKeyAnswer, ShareTargetRequest, UnavailableBody, UploadedRequest};

/// The code of a refusal made because the Python API cannot be reached.
const UNREACHABLE_CODE: &str = "ingest_unreachable";
const UNREACHABLE_DETAIL: &str = "The ingest service is not reachable; retry shortly";

/// Why the project of an upload request could not be resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectLookup {
    /// Python answered a 4xx (404 for an unknown project, 409 for one being deleted, built,
    /// failed or archived): its status, body and content type are relayed unchanged.
    Refused {
        /// Python's status.
        status: StatusCode,
        /// Python's body.
        body: Bytes,
        /// Python's content type.
        content_type: Option<HeaderValue>,
    },
    /// Not now and nothing was done: the client may resend.
    Unavailable {
        /// What to tell the client.
        detail: String,
        /// The stable machine code.
        code: String,
    },
    /// The lookup failed; the message is logged, not sent.
    Failed(String),
}

impl PyCall {
    /// Ask Python whether the caller may upload to `slug`, with the caller's credential and origin
    /// in `forward` (`POST /internal/ingest/v1/projects/{slug}/upload_check`), and learn the
    /// project key and how many bytes the caller may still upload.
    ///
    /// # Errors
    ///
    /// [`ProjectLookup`]: `Refused` for any 4xx of Python (401, 403 and 404 included), `Unavailable`
    /// for its 503 or an unreachable service, `Failed` for anything else.
    pub async fn upload_check(
        &self,
        slug: &str,
        forward: &HeaderMap,
    ) -> Result<ProjectKeyAnswer, ProjectLookup> {
        let url = self.url(&["internal", "ingest", "v1", "projects", slug, "upload_check"]);
        self.lookup(self.client.post(url).headers(forward.clone()))
            .await
    }

    /// Ask Python whether the caller may upload to a share (`POST /internal/ingest/v1/{links|albums}/{id}/share_target`),
    /// with the caller's credential and origin in `forward` and the length the client declared for the body,
    /// and learn the library's key and how many bytes the share may still take.
    ///
    /// # Errors
    ///
    /// As [`PyCall::upload_check`]: an unknown, revoked or expired share is Python's 404, relayed.
    pub async fn share_target(
        &self,
        kind: ShareKind,
        id: &str,
        declared_bytes: Option<u64>,
        forward: &HeaderMap,
    ) -> Result<ProjectKeyAnswer, ProjectLookup> {
        let url = self.url(&[
            "internal",
            "ingest",
            "v1",
            kind.segment(),
            id,
            "share_target",
        ]);
        let body = ShareTargetRequest { declared_bytes };
        self.lookup(self.client.post(url).headers(forward.clone()).json(&body))
            .await
    }

    async fn lookup(
        &self,
        call: reqwest::RequestBuilder,
    ) -> Result<ProjectKeyAnswer, ProjectLookup> {
        let response = call.send().await.map_err(|e| {
            if e.is_connect() || e.is_timeout() {
                tracing::warn!(error = %e, "the project lookup did not reach Python");
                ProjectLookup::Unavailable {
                    detail: UNREACHABLE_DETAIL.to_owned(),
                    code: UNREACHABLE_CODE.to_owned(),
                }
            } else {
                ProjectLookup::Failed(e.to_string())
            }
        })?;
        match response.status() {
            StatusCode::OK => response.json::<ProjectKeyAnswer>().await.map_err(|e| {
                ProjectLookup::Failed(format!("the project answer is not valid: {e}"))
            }),
            status if status.is_client_error() => {
                let (body, content_type) = relayed_parts(response)
                    .await
                    .map_err(ProjectLookup::Failed)?;
                Err(ProjectLookup::Refused {
                    status,
                    body,
                    content_type,
                })
            }
            StatusCode::SERVICE_UNAVAILABLE => {
                let (detail, code) = unavailable(response).await;
                Err(ProjectLookup::Unavailable { detail, code })
            }
            other => Err(ProjectLookup::Failed(format!(
                "Python answered the project lookup with {other}"
            ))),
        }
    }

    /// Tell Python the photos of one upload have landed
    /// (`POST /internal/ingest/v1/uploaded`, with the caller's credential and origin in `forward`,
    /// so a session that ended during a long upload is refused here) and return its results.
    ///
    /// # Errors
    ///
    /// [`SinkError::Unavailable`] for Python's 503 (it wrote no photo row), for a service that
    /// could not be reached and for a call that timed out; [`SinkError::Refused`] for any 4xx,
    /// relayed as it came; [`SinkError::Failed`] for any other status or an answer that does not
    /// parse.
    pub async fn uploaded(
        &self,
        request: &UploadedRequest,
        forward: &HeaderMap,
    ) -> Result<SinkBatch, SinkError> {
        let (url, forward) = match ShareMark::take(forward) {
            Some((mark, rest)) => (
                self.url(&[
                    "internal",
                    "ingest",
                    "v1",
                    mark.kind.segment(),
                    &mark.id,
                    "uploaded",
                ]),
                rest,
            ),
            None => (
                self.url(&["internal", "ingest", "v1", "uploaded"]),
                forward.clone(),
            ),
        };
        let response = self
            .client
            .post(url)
            .headers(forward)
            .json(request)
            .send()
            .await
            .map_err(|e| {
                if e.is_connect() || e.is_timeout() {
                    SinkError::Unavailable {
                        detail: UNREACHABLE_DETAIL.to_owned(),
                        code: UNREACHABLE_CODE.to_owned(),
                    }
                } else {
                    SinkError::Failed(format!("the call to Python failed: {e}"))
                }
            })?;
        match response.status() {
            StatusCode::OK => response.json::<SinkBatch>().await.map_err(|e| {
                SinkError::Failed(format!("Python's answer to `uploaded` is not valid: {e}"))
            }),
            StatusCode::SERVICE_UNAVAILABLE => {
                let (detail, code) = unavailable(response).await;
                Err(SinkError::Unavailable { detail, code })
            }
            status if status.is_client_error() => {
                let (body, content_type) =
                    relayed_parts(response).await.map_err(SinkError::Failed)?;
                Err(SinkError::Refused {
                    status,
                    body,
                    content_type,
                })
            }
            other => Err(SinkError::Failed(format!(
                "Python answered `uploaded` with {other}"
            ))),
        }
    }
}

/// The body and content type of a 4xx of Python, which the route relays unchanged.
async fn relayed_parts(response: Response) -> Result<(Bytes, Option<HeaderValue>), String> {
    let content_type = response.headers().get(CONTENT_TYPE).cloned();
    let body = response.bytes().await.map_err(|e| e.to_string())?;
    Ok((body, content_type))
}

/// The detail and code of Python's 503, with a default for each that is missing.
async fn unavailable(response: Response) -> (String, String) {
    let body: UnavailableBody = response.json().await.unwrap_or_default();
    let detail = match body.detail {
        Some(serde_json::Value::String(text)) => text,
        Some(other) => other.to_string(),
        None => "The ingest service cannot take the upload now; retry shortly".to_owned(),
    };
    (
        detail,
        body.code.unwrap_or_else(|| "ingest_unavailable".to_owned()),
    )
}
