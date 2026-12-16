//! Every way the front's upload route (`POST /curation/projects/{project}/ingest/upload`, served by
//! `op_api::upload`) refuses a request, with the status and JSON body the Python route it replaced
//! answered (the limits and handlers still in `src/core/upload_limits.py`,
//! `src/core/disk_space.py` and `src/core/error_handlers.py`, and the FastAPI and Starlette forms
//! for what they reject before the route runs). Bodies that Python builds from an
//! `HTTPException` carry only `detail`; the ones its own handlers build also carry `request_id`.

use axum::Json;
use axum::body::Bytes;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::disk_space::{DiskError, InsufficientStorage};

/// Seconds a refused client is told to wait; the engine-unavailable answer says the same.
pub const RETRY_AFTER_SECONDS: u32 = 5;

/// The code and sentence of [`Refusal::QuotaExceeded`]: `quota_exceeded` of
/// `src/domain/account_words.py`, whose test holds the two copies equal.
pub const QUOTA_EXCEEDED_CODE: &str = "quota_exceeded";
/// The served sentence of [`QUOTA_EXCEEDED_CODE`].
pub const QUOTA_EXCEEDED_MESSAGE: &str = "That would pass your storage limit. Remove some photos or ask an administrator for more space.";

/// A request that is refused as a whole. Nothing of it is kept.
#[derive(Debug)]
pub enum Refusal {
    /// FastAPI's 422 list: the `images` field is missing or holds text, or a text field arrived
    /// as a file.
    Validation(Vec<Value>),
    /// More photos than the per-request limit: 413.
    TooManyImages {
        /// Photos the request carried.
        sent: usize,
        /// The limit.
        limit: usize,
    },
    /// `image_paths` is not JSON: 422. The tail of the message is the JSON parser's own.
    PathsNotJson(String),
    /// `image_paths` is JSON but not a list of non-empty strings: 422.
    PathsNotList,
    /// `image_paths` has a different number of entries than there are photos: 422.
    PathsMismatch {
        /// Entries in the list.
        paths: usize,
        /// Photos sent.
        images: usize,
    },
    /// The accepted photos add up to more than the per-request limit: 413.
    TotalTooLarge {
        /// The limit in bytes.
        limit: u64,
    },
    /// The caller's storage left is smaller than the photos of the request: 413 `quota_exceeded`,
    /// with the sentence the accounts words serve for that code. The body is cut as soon as the
    /// photos on the way pass what is left.
    QuotaExceeded,
    /// A file, or the whole body, is over the size limit: 413.
    FileTooLarge {
        /// The file cap in MB, named in the answer.
        max_file_size_mb: u64,
    },
    /// The landing volume is too full: 507.
    InsufficientStorage(InsufficientStorage),
    /// The body is not a form the parser accepts: 400.
    Malformed(String),
    /// The body stayed silent for too long: 408.
    BodyIdle {
        /// The limit in seconds.
        seconds: u64,
    },
    /// The part could not be admitted inside the wait: 503 with `Retry-After`.
    Busy,
    /// The sink cannot take the photos now and nothing was kept: 503 with `Retry-After`.
    Unavailable {
        /// What to tell the client.
        detail: String,
        /// The stable machine code.
        code: String,
    },
    /// A 4xx of the ingest service itself, relayed unchanged.
    Relayed {
        /// The service's status.
        status: StatusCode,
        /// The service's body.
        body: Bytes,
        /// The service's content type.
        content_type: Option<HeaderValue>,
    },
    /// The server failed: 500. The cause is logged, not sent.
    Internal,
}

impl Refusal {
    /// The HTTP status of the answer.
    #[must_use]
    pub fn status(&self) -> StatusCode {
        match self {
            Self::Validation(_)
            | Self::PathsNotJson(_)
            | Self::PathsNotList
            | Self::PathsMismatch { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            Self::TooManyImages { .. }
            | Self::TotalTooLarge { .. }
            | Self::FileTooLarge { .. }
            | Self::QuotaExceeded => StatusCode::PAYLOAD_TOO_LARGE,
            Self::InsufficientStorage(_) => StatusCode::INSUFFICIENT_STORAGE,
            Self::Malformed(_) => StatusCode::BAD_REQUEST,
            Self::BodyIdle { .. } => StatusCode::REQUEST_TIMEOUT,
            Self::Busy | Self::Unavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Relayed { status, .. } => *status,
            Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// The JSON body of the answer.
    #[must_use]
    pub fn body(&self, request_id: &str) -> Value {
        match self {
            Self::Validation(list) => json!({ "detail": list }),
            Self::TooManyImages { sent, limit } => {
                json!({ "detail": format!("{sent} images exceeds the per-request limit of {limit}") })
            }
            Self::PathsNotJson(why) => {
                json!({ "detail": format!("image_paths is not JSON: {why}") })
            }
            Self::PathsNotList => json!({ "detail": "image_paths must be a JSON list of strings" }),
            Self::PathsMismatch { paths, images } => json!({
                "detail": format!("image_paths has {paths} entries but {images} images were sent")
            }),
            Self::TotalTooLarge { limit } => json!({
                "detail": format!("total upload bytes exceeds the per-request limit of {limit} bytes")
            }),
            Self::QuotaExceeded => json!({
                "detail": { "error": QUOTA_EXCEEDED_CODE, "message": QUOTA_EXCEEDED_MESSAGE }
            }),
            Self::FileTooLarge { max_file_size_mb } => json!({
                "detail": format!("File too large. Maximum: {max_file_size_mb}MB"),
                "max_file_size_mb": max_file_size_mb,
                "request_id": request_id,
            }),
            Self::InsufficientStorage(full) => json!({
                "detail": {
                    "error": "insufficient_storage",
                    "message": full.to_string(),
                    "volume": full.volume,
                }
            }),
            Self::Malformed(why) => json!({ "detail": why }),
            Self::BodyIdle { seconds } => json!({
                "detail": format!("the upload stopped sending data: no bytes arrived for {seconds} s")
            }),
            Self::Busy => json!({
                "detail": "The server is busy taking uploads; retry shortly",
                "code": "upload_busy",
                "request_id": request_id,
            }),
            Self::Unavailable { detail, code } => {
                json!({ "detail": detail, "code": code, "request_id": request_id })
            }
            Self::Relayed { body, .. } => serde_json::from_slice(body)
                .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(body).into_owned())),
            Self::Internal => {
                json!({ "detail": "Internal server error", "request_id": request_id })
            }
        }
    }

    /// The answer, with `Retry-After` where a retry is the right reply.
    #[must_use]
    pub fn into_response(self, request_id: &str) -> Response {
        if let Self::Relayed {
            status,
            body,
            content_type,
        } = self
        {
            let mut response = (status, body).into_response();
            if let Some(content_type) = content_type {
                response
                    .headers_mut()
                    .insert(header::CONTENT_TYPE, content_type);
            }
            return response;
        }
        let mut response = (self.status(), Json(self.body(request_id))).into_response();
        if matches!(self, Self::Busy | Self::Unavailable { .. }) {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(RETRY_AFTER_SECONDS));
        }
        response
    }
}

impl From<DiskError> for Refusal {
    fn from(error: DiskError) -> Self {
        match error {
            DiskError::Critical(full) => Self::InsufficientStorage(full),
            DiskError::Unmeasurable(e) => {
                tracing::error!(error = %e, "the landing volume could not be measured");
                Self::Internal
            }
        }
    }
}

/// FastAPI's entry for a required field that is absent.
#[must_use]
pub fn missing_entry(field: &str) -> Value {
    json!({ "type": "missing", "loc": ["body", field], "msg": "Field required", "input": null })
}

/// FastAPI's entry for a form field the route does not take.
#[must_use]
pub fn extra_forbidden(field: &str) -> Value {
    json!({
        "type": "extra_forbidden",
        "loc": ["body", field],
        "msg": "Extra inputs are not permitted",
    })
}

/// The entry for a form field a core route took once and no longer takes: it names the field
/// and what replaces it, so a client that still sends it is told and not silently ignored.
#[must_use]
pub fn removed_field(field: &str, replacement: &str) -> Value {
    json!({
        "type": "removed_field",
        "loc": ["body", field],
        "msg": format!("`{field}` was removed: send {replacement} in the `stages` field instead"),
        "replacement": replacement,
    })
}

/// FastAPI's entry for a part named `images` that is text: `ordinal` counts every `images`
/// value of the request, files and text alike.
#[must_use]
pub fn images_not_a_file(ordinal: usize, text: &str) -> Value {
    json!({
        "type": "value_error",
        "loc": ["body", "images", ordinal],
        "msg": "Value error, Expected UploadFile, received: <class 'str'>",
        "input": text,
        "ctx": { "error": {} },
    })
}

/// FastAPI's entry for a file sent where a text field belongs. Python also echoes its own
/// object's `repr` as `input`; the Rust answer leaves that out.
#[must_use]
pub fn text_sent_as_file(field: &str) -> Value {
    json!({
        "type": "string_type",
        "loc": ["body", field],
        "msg": "Input should be a valid string",
    })
}
