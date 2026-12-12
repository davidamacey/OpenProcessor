//! The bodies of the two calls to the Python API (`INTERFACE.md` sections 4.1 and 4.2, chapter 13's section 8). The
//! answer of `uploaded` is [`op_ingest::upload::SinkBatch`], the receiver's own type.

use op_ingest::upload::CoreOptions;
use serde::{Deserialize, Serialize};

/// The answer of `POST /internal/ingest/v1/projects/{slug}/upload_check`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct ProjectKeyAnswer {
    /// `projects.lock_key`.
    pub project_key: i64,
    /// Bytes the person may still upload; absent or `null` is no limit.
    #[serde(default)]
    pub bytes_left: Option<u64>,
}

/// The body of the share upload routes' `share_target` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ShareTargetRequest {
    /// The length the client declared for the body; `null` when it declared none.
    pub declared_bytes: Option<u64>,
}

/// One landed photo as `uploaded` lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UploadedPhoto {
    /// Its send index: its place in the client's form. A photo refused before the hand over
    /// leaves a gap, so the indexes rise but need not run from 0.
    pub index: usize,
    /// The landing key, `landing/<project key>/<sha256>.<upload id>.<index>`.
    pub key: String,
    /// The client's identifier for the photo.
    pub identifier: String,
    /// The extension the photo is stored under, lower case with the dot.
    pub extension: String,
    /// Bytes.
    pub size: u64,
    /// The duplicate probe hash, 32 hex characters.
    pub imohash: String,
    /// The SHA-256, 64 hex characters.
    pub sha256: String,
    /// The stages this photo skips (`stages_by_file` of the form, by send index), narrowing the
    /// request's `stages`; left out when the photo names none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stages: Option<serde_json::Value>,
    /// The choice this video asks for (`stages_by_file` of the form, by send index), narrowing the
    /// library's video choice; left out when the video names none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<serde_json::Value>,
}

/// The body of `POST /internal/ingest/v1/uploaded`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UploadedRequest {
    /// `projects.lock_key`.
    pub project_key: i64,
    /// The provenance tag for every photo.
    pub source: String,
    /// The tag of the call, recorded as the ingest run id.
    pub run_id: Option<String>,
    /// The photos kept, in rising send-index order.
    pub photos: Vec<UploadedPhoto>,
    /// The stages this run skips (a curation upload's form field `stages`); left out when the
    /// form had none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stages: Option<serde_json::Value>,
    /// The core routes' form fields; left out of a curation upload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<CoreOptions>,
}

/// What Python's 503 carries, as far as the route relays it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct UnavailableBody {
    /// What to tell the client.
    #[serde(default)]
    pub detail: Option<serde_json::Value>,
    /// The stable machine code.
    #[serde(default)]
    pub code: Option<String>,
}
