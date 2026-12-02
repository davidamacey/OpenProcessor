//! `POST /internal/photo-path/v1/motion_photo`: take the video out of an Android motion photo and
//! keep it in the photo's derived folder.
//!
//! An item is `{key, image_id}`: the photo's original (`source/<root name>/<path>` or an upload) and
//! its wire id. The front reads the container directory with ExifTool, checks the range against the
//! file (`op_media::motion_photo`: the video ends the file, the image ends before it, the clip
//! begins an `ftyp` box, the length is within `max_bytes`) and only then reads those bytes and keeps
//! them as `projects/<project key>/derived/thumbs/<image id>/motion.mp4`, the folder that erasing the
//! photo removes. The original is read, never written. An answer is `{key, reason}` when no clip was
//! taken (`reason` one of the words of `code_of`) or `{key, destination, size}` when one was.

use std::collections::{BTreeMap, HashSet};

use axum::body::Bytes;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_media::motion_photo::{Refusal, TakeError, Taken, take_clip, without_location};
use op_storage::keys::{DerivedKind, ImageId, ProjectId, StorageKey};
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::photo_path::fingerprint::file_of;
use crate::photo_path::items::{
    Call, MAX_ITEMS, PoolReads, pool_failure, remove_scratch, run_items, scratch_dir,
};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

/// The name of the kept clip inside the photo's derived folder.
const CLIP_NAME: &str = "motion.mp4";

/// The reason of a clip that was not kept because ExifTool could not remove the camera's position
/// from it (`REFUSAL_NOTES` of `src/domain/motion_photo.py` serves the sentence).
const LOCATION_REMAINS: &str = "location_remains";

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/motion_photo", post(handler))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    project_key: i64,
    /// The longest clip to take, in bytes (the caller's cap).
    max_bytes: u64,
    items: Vec<Item>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    key: String,
    image_id: String,
}

#[derive(Serialize)]
struct Answer {
    key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    destination: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
}

/// The word the caller stores for a refusal (`src/domain/motion_photo.py` serves a sentence for each).
fn code_of(why: Refusal) -> &'static str {
    match why {
        Refusal::NotMotion => "not_motion",
        Refusal::FormatNotSupported => "format_not_supported",
        Refusal::BadDirectory => "bad_directory",
        Refusal::OutsideFile => "outside_file",
        Refusal::Empty => "empty",
        Refusal::TooLarge => "too_large",
        Refusal::NoFtyp => "no_ftyp",
        Refusal::ImageEnd => "image_end",
    }
}

async fn handler(
    State(state): State<AppState>,
    Json(request): Json<Request>,
) -> Result<Json<ItemResults>, ApiError> {
    if request.items.len() > MAX_ITEMS {
        return Err(body_field_refusal(
            "items",
            None,
            format!(
                "at most {MAX_ITEMS} items per call, got {}",
                request.items.len()
            ),
            "too_long",
        ));
    }
    let mut seen = HashSet::new();
    for (index, item) in request.items.iter().enumerate() {
        if !seen.insert(item.key.as_str()) {
            return Err(body_field_refusal(
                "items",
                Some(index),
                "a key is named once per call",
                "value_error",
            ));
        }
    }
    let project = ProjectId(request.project_key);
    let max_bytes = request.max_bytes;
    let keys: Vec<String> = request.items.iter().map(|i| i.key.clone()).collect();
    let by_key: BTreeMap<&str, &Item> = request.items.iter().map(|i| (i.key.as_str(), i)).collect();
    let (state, reads) = (&state, PoolReads::for_call(&state));
    let (reads, by_key) = (&reads, &by_key);
    run_items(state, Call::new("motion_photo"), &keys, |key| async move {
        let item = by_key
            .get(key.as_str())
            .ok_or_else(|| ItemError::new(ErrorKind::BadKey, "the key is not an item's key"))?;
        take_one(state, reads, project, max_bytes, &key, item).await
    })
    .await
}

async fn take_one(
    state: &AppState,
    reads: &PoolReads,
    project: ProjectId,
    max_bytes: u64,
    key: &StorageKey,
    item: &Item,
) -> Result<Answer, ItemError> {
    let image = ImageId::parse(&item.image_id).map_err(ItemError::from)?;
    let destination = StorageKey::derived(project, DerivedKind::Thumbs, &image, CLIP_NAME)
        .map_err(ItemError::from)?;
    let file = file_of(state, key.clone()).await?;
    let taken = reads
        .read(async { Ok(take_clip(&state.exiftool, &file, max_bytes).await) })
        .await
        .map_err(|e| pool_failure(&e, "motion photo read"))?;
    match taken {
        Ok(Taken::Refused(why)) => Ok(Answer {
            key: key.to_string(),
            destination: None,
            size: None,
            reason: Some(code_of(why)),
        }),
        Ok(Taken::Clip(bytes)) => {
            let Some(bytes) = kept_without_location(state, reads, &bytes).await? else {
                return Ok(Answer {
                    key: key.to_string(),
                    destination: None,
                    size: None,
                    reason: Some(LOCATION_REMAINS),
                });
            };
            let size = bytes.len();
            state
                .derived
                .put(&destination, Bytes::from(bytes))
                .await
                .map_err(|e| {
                    ItemError::new(
                        ErrorKind::Failed,
                        format!("the store refused the clip: {e}"),
                    )
                })?;
            Ok(Answer {
                key: key.to_string(),
                destination: Some(destination.to_string()),
                size: Some(size),
                reason: None,
            })
        }
        Err(TakeError::ExifTool(e)) => Err(pool_failure(&e, "motion photo read")),
        Err(TakeError::Io(e)) => {
            tracing::warn!(error = %e, "motion photo file read failed");
            Err(ItemError::new(
                ErrorKind::NotReadable,
                "the file could not be read",
            ))
        }
    }
}

/// The clip as it is kept: the camera's position removed (`op_media::motion_photo::without_location`),
/// or `None` when it cannot be removed and the clip must not be kept.
async fn kept_without_location(
    state: &AppState,
    reads: &PoolReads,
    clip: &[u8],
) -> Result<Option<Vec<u8>>, ItemError> {
    let scratch = scratch_dir().await?;
    let made = reads
        .read(async { Ok(without_location(&state.exiftool, &scratch, clip).await) })
        .await
        .map_err(|e| pool_failure(&e, "motion clip location"));
    remove_scratch(scratch).await;
    match made? {
        Ok(kept) => Ok(kept),
        Err(TakeError::ExifTool(e)) => Err(pool_failure(&e, "motion clip location")),
        Err(TakeError::Io(e)) => {
            tracing::warn!(error = %e, "motion clip scratch file failed");
            Err(ItemError::new(
                ErrorKind::Failed,
                "the clip could not be rewritten",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clip_is_kept_in_the_folder_erasing_the_photo_removes() {
        let image = ImageId::parse(&"a".repeat(32)).unwrap();
        let project = ProjectId(7);
        let kept = StorageKey::derived(project, DerivedKind::Thumbs, &image, CLIP_NAME).unwrap();
        let folder = StorageKey::derived_prefix(project, DerivedKind::Thumbs, &image);
        assert!(kept.as_str().starts_with(&format!("{}/", folder.as_str())));
    }

    #[test]
    fn every_refusal_has_a_distinct_code() {
        let all = [
            Refusal::NotMotion,
            Refusal::FormatNotSupported,
            Refusal::BadDirectory,
            Refusal::OutsideFile,
            Refusal::Empty,
            Refusal::TooLarge,
            Refusal::NoFtyp,
            Refusal::ImageEnd,
        ];
        let codes: HashSet<&str> = all.into_iter().map(code_of).collect();
        assert_eq!(codes.len(), all.len());
        assert!(!codes.contains(LOCATION_REMAINS));
    }
}
