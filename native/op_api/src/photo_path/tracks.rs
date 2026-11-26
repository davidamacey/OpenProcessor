//! `POST /internal/photo-path/v1/tracks`: the stream facts and the embedded GPS track of a video
//! (`INTERFACE.md` section 14), read through the tracks pool, never the capture pool. One key
//! per call: a track read is long. The location policy is not applied here; Python applies it.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_media::exiftool::ExifToolError;
use op_media::tracks::{TracksError, read_tracks, tracks_document};
use op_storage::keys::StorageKey;
use serde::Serialize;
use serde_json::Value;

use crate::errors::ApiError;
use crate::metrics::CallOutcome;
use crate::photo_path::fingerprint::{Keys, file_of};
use crate::photo_path::items::{Call, on_blocking, pool_failure, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

/// The most keys one call takes; one more is a 422.
pub const TRACKS_MAX_ITEMS: usize = 1;

const NAME: &str = "tracks";

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/tracks", post(handler))
}

#[derive(Serialize)]
struct Tracked {
    key: String,
    tracks: Value,
}

async fn handler(
    State(state): State<AppState>,
    Json(body): Json<Keys>,
) -> Result<Json<ItemResults>, ApiError> {
    if body.keys.len() > TRACKS_MAX_ITEMS {
        state.metrics.photo_path_call(NAME, CallOutcome::Rejected);
        return Err(body_field_refusal(
            "keys",
            None,
            format!(
                "at most {TRACKS_MAX_ITEMS} key per call, got {}",
                body.keys.len()
            ),
            "too_long",
        ));
    }
    let state = &state;
    run_items(state, Call::new(NAME), &body.keys, |key| {
        tracks_of(state, key)
    })
    .await
}

async fn tracks_of(state: &AppState, key: StorageKey) -> Result<Tracked, ItemError> {
    let path = file_of(state, key.clone()).await?;
    let probe = path.to_path_buf();
    let size = on_blocking(move || std::fs::metadata(&probe).map(|m| m.len()))
        .await?
        .map_err(|e| {
            ItemError::new(ErrorKind::NotReadable, format!("cannot stat the file: {e}"))
        })?;
    let bound = state.tracks.bound(size);
    let read = read_tracks(&state.tracks_pool, &path, bound)
        .await
        .map_err(item_error)?;
    Ok(Tracked {
        key: key.to_string(),
        tracks: tracks_document(&read),
    })
}

fn item_error(error: TracksError) -> ItemError {
    match error {
        TracksError::TooManySegments { .. } => {
            ItemError::new(ErrorKind::TooLarge, error.to_string())
        }
        TracksError::ExifTool(ExifToolError::Timeout) => {
            ItemError::new(ErrorKind::Failed, "timeout")
        }
        TracksError::ExifTool(error) => pool_failure(&error, "tracks read"),
    }
}

#[cfg(test)]
mod tests {
    use op_media::exiftool::Busy;

    use super::*;

    fn pair(error: TracksError) -> (ErrorKind, String) {
        let e = item_error(error);
        (e.kind, e.detail)
    }

    #[test]
    fn a_long_track_is_too_large_a_timeout_is_named_and_load_is_busy() {
        assert_eq!(
            pair(TracksError::TooManySegments { segments: 51 }).0,
            ErrorKind::TooLarge
        );
        assert_eq!(
            pair(ExifToolError::Timeout.into()),
            (ErrorKind::Failed, "timeout".to_owned())
        );
        assert_eq!(
            pair(ExifToolError::Busy(Busy::QueueFull).into()),
            (ErrorKind::Failed, "busy".to_owned())
        );
        assert_eq!(
            pair(ExifToolError::Failed.into()),
            (ErrorKind::Failed, "unavailable".to_owned())
        );
    }
}
