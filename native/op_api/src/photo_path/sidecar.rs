//! `POST /internal/photo-path/v1/sidecar` (`INTERFACE.md` section 7): write one XMP sidecar per item
//! with ExifTool and keep it in the project's derived folder.
//!
//! An item is `{key, destination, tags}`: the photo's key (`source/<root name>/<relative path>`),
//! the sidecar's key in the store (`projects/<project key>/derived/sidecars/<root name>/<relative
//! path>.xmp`) and the tag values. The file is made by the capture pool's ExifTool
//! ([`op_media::sidecar::make_xmp`], never a hand-written serializer) in a scratch folder of its
//! own, then put in the store (replacing an earlier export). The original is not written, and not
//! even opened. A destination that is not under the project's sidecar folder, is not an `.xmp` file
//! or names an original is that item's error, so the call can never write beside a source file.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use axum::body::Bytes;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_local_file::Root;
use op_media::sidecar::{SidecarError, TagValues, check_tags, make_xmp};
use op_storage::keys::{ProjectId, StorageKey};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::errors::ApiError;
use crate::photo_path::fingerprint::file_of;
use crate::photo_path::items::{Call, MAX_ITEMS, PoolReads, on_blocking, pool_failure, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/sidecar", post(handler))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarRequest {
    project_key: i64,
    items: Vec<Item>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    key: String,
    destination: String,
    tags: BTreeMap<String, TagValue>,
}

/// One value of a tag, or the entries of a list tag.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TagValue {
    One(String),
    Many(Vec<String>),
}

#[derive(Serialize)]
struct Written {
    key: String,
    destination: String,
    size: usize,
}

async fn handler(
    State(state): State<AppState>,
    Json(request): Json<SidecarRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    one_item_per_key(&request.items)?;
    let project = ProjectId(request.project_key);
    let keys: Vec<String> = request.items.iter().map(|i| i.key.clone()).collect();
    let by_key: BTreeMap<&str, &Item> = request.items.iter().map(|i| (i.key.as_str(), i)).collect();
    let (state, reads) = (&state, PoolReads::for_call(&state));
    let (reads, by_key) = (&reads, &by_key);
    run_items(state, Call::new("sidecar"), &keys, |key| async move {
        let item = by_key
            .get(key.as_str())
            .ok_or_else(|| ItemError::new(ErrorKind::BadKey, "the key is not an item's key"))?;
        write_one(state, reads, project, &key, item).await
    })
    .await
}

/// A key or a destination named twice in one call would make two writers of one file (or of one
/// answer): the whole call is refused.
fn one_item_per_key(items: &[Item]) -> Result<(), ApiError> {
    if items.len() > MAX_ITEMS {
        return Err(body_field_refusal(
            "items",
            None,
            format!("at most {MAX_ITEMS} items per call, got {}", items.len()),
            "too_long",
        ));
    }
    let (mut keys, mut destinations) = (HashSet::new(), HashSet::new());
    for (index, item) in items.iter().enumerate() {
        if !keys.insert(item.key.as_str()) || !destinations.insert(item.destination.as_str()) {
            return Err(body_field_refusal(
                "items",
                Some(index),
                "a key and a destination are each named once per call",
                "value_error",
            ));
        }
    }
    Ok(())
}

/// The key of the sidecar file, when `destination` is one this project may write.
fn destination_key(project: ProjectId, destination: &str) -> Result<StorageKey, ItemError> {
    let key = StorageKey::parse(destination)
        .map_err(|e| ItemError::new(ErrorKind::BadKey, e.to_string()))?;
    let segments: Vec<&str> = key.segments().collect();
    let project_segment = project.0.to_string();
    let inside = key.root() == Root::Projects
        && segments.len() >= 4
        && segments[0] == project_segment
        && segments[1] == "derived"
        && segments[2] == "sidecars";
    if !inside {
        let original = key.root() != Root::Projects || segments.get(1) == Some(&"originals");
        let what = if original {
            "the destination names an original"
        } else {
            "the destination is not under the project's sidecar folder"
        };
        return Err(ItemError::new(ErrorKind::NotAllowed, what));
    }
    let file = segments[segments.len() - 1];
    if file.len() <= ".xmp".len() || !file.ends_with(".xmp") {
        return Err(ItemError::new(
            ErrorKind::BadKey,
            "the destination does not end in .xmp",
        ));
    }
    Ok(key)
}

fn tag_values(tags: &BTreeMap<String, TagValue>) -> TagValues {
    tags.iter()
        .map(|(tag, value)| {
            let values = match value {
                TagValue::One(one) => vec![one.clone()],
                TagValue::Many(many) => many.clone(),
            };
            (tag.clone(), values)
        })
        .collect()
}

fn sidecar_failure(error: &SidecarError) -> ItemError {
    match error {
        SidecarError::TagNotAllowed(_) => ItemError::new(ErrorKind::NotAllowed, error.to_string()),
        SidecarError::TooLarge(_) => ItemError::new(ErrorKind::TooLarge, error.to_string()),
        SidecarError::NoTags | SidecarError::BadValue(_) => {
            ItemError::new(ErrorKind::Failed, error.to_string())
        }
        SidecarError::ExifTool(e) => pool_failure(e, "sidecar write"),
        SidecarError::Io(e) => {
            tracing::warn!(error = %e, "sidecar scratch file failed");
            ItemError::new(ErrorKind::Failed, "unavailable")
        }
    }
}

async fn write_one(
    state: &AppState,
    reads: &PoolReads,
    project: ProjectId,
    key: &StorageKey,
    item: &Item,
) -> Result<Written, ItemError> {
    if key.root() != Root::Source {
        return Err(ItemError::new(
            ErrorKind::BadKey,
            "a sidecar is written for a photo of a source folder (source/<root name>/<path>)",
        ));
    }
    let destination = destination_key(project, &item.destination)?;
    let tags = tag_values(&item.tags);
    check_tags(&tags).map_err(|e| sidecar_failure(&e))?;
    file_of(state, key.clone()).await?;
    let scratch = scratch_dir().await?;
    let made = reads
        .read(async { Ok(make_xmp(&state.exiftool, &scratch, &tags).await) })
        .await
        .map_err(|e| pool_failure(&e, "sidecar write"))
        .and_then(|made| made.map_err(|e| sidecar_failure(&e)));
    remove_scratch(scratch).await;
    let bytes = made?;
    let size = bytes.len();
    state
        .derived
        .put(&destination, Bytes::from(bytes))
        .await
        .map_err(|e| {
            ItemError::new(
                ErrorKind::Failed,
                format!("the store refused the sidecar: {e}"),
            )
        })?;
    Ok(Written {
        key: key.to_string(),
        destination: destination.to_string(),
        size,
    })
}

/// An empty folder for one item's files, under the host's temporary folder.
async fn scratch_dir() -> Result<PathBuf, ItemError> {
    let dir = std::env::temp_dir().join(format!("op-sidecar-{}", Uuid::new_v4()));
    let made = dir.clone();
    on_blocking(move || std::fs::create_dir(&made))
        .await?
        .map_err(|e| ItemError::new(ErrorKind::Failed, format!("no scratch folder: {e}")))?;
    Ok(dir)
}

async fn remove_scratch(dir: PathBuf) {
    let gone = on_blocking(move || remove_all(&dir)).await;
    if let Err(error) = gone {
        tracing::warn!(detail = %error.detail, "sidecar scratch folder was not removed");
    }
}

fn remove_all(dir: &Path) {
    if let Err(error) = std::fs::remove_dir_all(dir) {
        tracing::warn!(%error, "sidecar scratch folder was not removed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROJECT: ProjectId = ProjectId(12);

    fn refused(destination: &str) -> (ErrorKind, String) {
        let e = destination_key(PROJECT, destination).unwrap_err();
        (e.kind, e.detail)
    }

    #[test]
    fn only_an_xmp_file_under_the_projects_sidecar_folder_is_a_destination() {
        let key =
            destination_key(PROJECT, "projects/12/derived/sidecars/photos/a.jpg.xmp").unwrap();
        assert_eq!(
            key.as_str(),
            "projects/12/derived/sidecars/photos/a.jpg.xmp"
        );
        for outside in [
            "projects/13/derived/sidecars/photos/a.xmp",
            "projects/12/derived/thumbs/photos/a.xmp",
            "projects/12/derived/sidecars",
            "projects/12/derived/sidecars/a.xmp/..",
        ] {
            assert_eq!(
                refused(outside).0,
                if outside.ends_with("..") {
                    ErrorKind::BadKey
                } else {
                    ErrorKind::NotAllowed
                },
                "{outside}"
            );
        }
    }

    #[test]
    fn an_original_is_never_a_destination() {
        for original in [
            "source/photos/a.xmp",
            "landing/12/a.xmp",
            "projects/12/originals/ab/abcd.xmp",
        ] {
            assert_eq!(
                refused(original),
                (
                    ErrorKind::NotAllowed,
                    "the destination names an original".to_owned()
                ),
                "{original}"
            );
        }
    }

    #[test]
    fn a_destination_that_is_not_xmp_is_a_bad_key() {
        for name in [
            "projects/12/derived/sidecars/photos/a.jpg",
            "projects/12/derived/sidecars/photos/a.XMP",
            "projects/12/derived/sidecars/photos/.xmp",
            "projects/12/derived/sidecars/photos/a.xmp.bak",
        ] {
            assert_eq!(refused(name).0, ErrorKind::BadKey, "{name}");
        }
    }
}
