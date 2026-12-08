//! `POST /internal/photo-path/v1/capture`: the capture document of a file (`INTERFACE.md`
//! section 3.2), read through the front's ExifTool pool. The location policy is not applied
//! here; Python applies it to the document.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_local_file::Root;
use op_media::capture::{
    CaptureMetadata, capture_document, read_capture_file, read_capture_file_with_sidecar,
};
use op_media::exiftool::ExifToolError;
use op_storage::keys::StorageKey;
use serde::Serialize;
use serde_json::Value;

use crate::errors::ApiError;
use crate::photo_path::fingerprint::{Keys, file_of};
use crate::photo_path::items::{Call, PoolReads, pool_failure, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults};
use crate::state::AppState;

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/capture", post(handler))
}

#[derive(Serialize)]
struct Captured {
    key: String,
    capture: Value,
}

async fn handler(
    State(state): State<AppState>,
    Json(body): Json<Keys>,
) -> Result<Json<ItemResults>, ApiError> {
    let state = &state;
    let reads = PoolReads::for_call(state);
    let reads = &reads;
    run_items(state, Call::new("capture"), &body.keys, |key| {
        capture_of(state, reads, key)
    })
    .await
}

async fn capture_of(
    state: &AppState,
    reads: &PoolReads,
    key: StorageKey,
) -> Result<Captured, ItemError> {
    let path = file_of(state, key.clone()).await?;
    let read = if key.root() == Root::Source {
        reads
            .read(read_capture_file_with_sidecar(&state.exiftool, &path))
            .await
    } else {
        reads.read(read_capture_file(&state.exiftool, &path)).await
    };
    Ok(Captured {
        key: key.to_string(),
        capture: document_of(read)?,
    })
}

/// The document of one read. A file ExifTool cannot read is already a document with its status
/// set; only a missing file and a pool that did not read at all are item errors.
fn document_of(read: Result<Option<CaptureMetadata>, ExifToolError>) -> Result<Value, ItemError> {
    match read {
        Ok(Some(meta)) => Ok(capture_document(&meta)),
        Ok(None) => Err(ItemError::new(ErrorKind::NotFound, "no such file")),
        Err(error) => Err(pool_failure(&error, "capture read")),
    }
}

#[cfg(test)]
mod tests {
    use op_media::capture::{ExifStatus, unknown_capture};
    use op_media::exiftool::Busy;

    use super::*;

    fn detail(read: Result<Option<CaptureMetadata>, ExifToolError>) -> (ErrorKind, String) {
        let e = document_of(read).unwrap_err();
        (e.kind, e.detail)
    }

    #[test]
    fn a_read_is_a_document_and_a_missing_file_is_not_found() {
        let doc = document_of(Ok(Some(unknown_capture()))).unwrap();
        assert_eq!(doc["exif_status"], "unknown");
        assert_eq!(doc["parser"], Value::Null);
        assert_eq!(
            detail(Ok(None)),
            (ErrorKind::NotFound, "no such file".to_owned())
        );
        assert_eq!(unknown_capture().exif_status, ExifStatus::Unknown);
    }

    #[test]
    fn load_is_busy_and_every_other_failure_is_unavailable() {
        for busy in [Busy::QueueFull, Busy::WaitedTooLong] {
            assert_eq!(
                detail(Err(ExifToolError::Busy(busy))),
                (ErrorKind::Failed, "busy".to_owned())
            );
        }
        for outage in [
            ExifToolError::Timeout,
            ExifToolError::Failed,
            ExifToolError::EmptyOutput,
            ExifToolError::BadOutput,
            ExifToolError::InvalidPath,
            ExifToolError::Closed,
        ] {
            assert_eq!(
                detail(Err(outage)),
                (ErrorKind::Failed, "unavailable".to_owned())
            );
        }
    }
}
