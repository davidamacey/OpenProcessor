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
//!
//! The second call of this file, `POST /internal/photo-path/v1/location_copy`, makes a copy of one
//! original with its place rewritten ([`op_media::sidecar::location`]) for a zip export: `{key,
//! destination, location, allow_list}`, the destination under `projects/<project key>/derived/exports/`.
//! `location` is `coarse`, `drop` or `strip`. `coarse` and `drop` rewrite only the place unless
//! `allow_list` is set (a share's copy): then every tag is removed and only what the choice serves
//! is copied back. `strip` is always the allow-list copy of nothing but the colour profile and the
//! orientation. A copy that still holds a detail is the item's error, never sent as it was. The
//! original is read, never written; the copy is kept in the store for the caller to read and remove.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use axum::body::Bytes;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_local_file::Root;
use op_media::sidecar::location::{LocationChoice, LocationError, rewrite_copy, share_copy};
use op_media::sidecar::{SidecarError, TagValues, check_tags, make_xmp};
use op_storage::keys::{ProjectId, StorageKey};
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::photo_path::fingerprint::file_of;
use crate::photo_path::items::{
    Call, MAX_ITEMS, PoolReads, on_blocking, pool_failure, remove_scratch, run_items, scratch_dir,
};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults, body_field_refusal};
use crate::state::AppState;

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/internal/photo-path/v1/sidecar", post(handler))
        .route(
            "/internal/photo-path/v1/location_copy",
            post(location_handler),
        )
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
    let key = key_under(
        project,
        destination,
        "sidecars",
        "the project's sidecar folder",
    )
    .or_else(|first| {
        key_under(
            project,
            destination,
            "exports",
            "the project's exports folder",
        )
        .map_err(|_| first)
    })?;
    let segments: Vec<&str> = key.segments().collect();
    let file = segments[segments.len() - 1];
    if file.len() <= ".xmp".len() || !file.ends_with(".xmp") {
        return Err(ItemError::new(
            ErrorKind::BadKey,
            "the destination does not end in .xmp",
        ));
    }
    Ok(key)
}

/// Whether `key` (a destination [`destination_key`] accepted) is in the exports folder, where a zip
/// export keeps the sidecars it packs (a photo of the store as well as one of a source folder).
fn is_export_destination(key: &StorageKey) -> bool {
    key.segments().nth(2) == Some("exports")
}

/// The key `destination` names when it is a file under `projects/<project key>/derived/<folder>/`;
/// an original or another project's folder is `not_allowed`.
fn key_under(
    project: ProjectId,
    destination: &str,
    folder: &str,
    what: &str,
) -> Result<StorageKey, ItemError> {
    let key = StorageKey::parse(destination)
        .map_err(|e| ItemError::new(ErrorKind::BadKey, e.to_string()))?;
    let segments: Vec<&str> = key.segments().collect();
    let project_segment = project.0.to_string();
    let inside = key.root() == Root::Projects
        && segments.len() >= 4
        && segments[0] == project_segment
        && segments[1] == "derived"
        && segments[2] == folder;
    if !inside {
        let original = key.root() != Root::Projects || segments.get(1) == Some(&"originals");
        let what = if original {
            "the destination names an original".to_owned()
        } else {
            format!("the destination is not under {what}")
        };
        return Err(ItemError::new(ErrorKind::NotAllowed, what));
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
    let destination = destination_key(project, &item.destination)?;
    let allowed_root = key.root() == Root::Source
        || (key.root() == Root::Projects && is_export_destination(&destination));
    if !allowed_root {
        return Err(ItemError::new(
            ErrorKind::BadKey,
            "a sidecar is written for a photo of a source folder (source/<root name>/<path>)",
        ));
    }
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LocationRequest {
    project_key: i64,
    items: Vec<LocationItem>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LocationItem {
    key: String,
    destination: String,
    location: String,
    /// A share's copy: the allow-list form of `coarse` and `drop` (`strip` is always one).
    #[serde(default)]
    allow_list: bool,
}

/// The largest copy this call keeps: the copy goes through memory into the store.
const MAX_COPY_BYTES: u64 = 256 * 1024 * 1024;

async fn location_handler(
    State(state): State<AppState>,
    Json(request): Json<LocationRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    let destinations: Vec<&str> = request
        .items
        .iter()
        .map(|i| i.destination.as_str())
        .collect();
    one_of_each("keys", request.items.iter().map(|i| i.key.as_str()))?;
    one_of_each("destinations", destinations.iter().copied())?;
    let project = ProjectId(request.project_key);
    let keys: Vec<String> = request.items.iter().map(|i| i.key.clone()).collect();
    let by_key: BTreeMap<&str, &LocationItem> =
        request.items.iter().map(|i| (i.key.as_str(), i)).collect();
    let (state, reads) = (&state, PoolReads::for_call(&state));
    let (reads, by_key) = (&reads, &by_key);
    run_items(state, Call::new("location_copy"), &keys, |key| async move {
        let item = by_key
            .get(key.as_str())
            .ok_or_else(|| ItemError::new(ErrorKind::BadKey, "the key is not an item's key"))?;
        copy_one(state, reads, project, &key, item).await
    })
    .await
}

fn one_of_each<'a>(field: &str, values: impl Iterator<Item = &'a str>) -> Result<(), ApiError> {
    let mut seen = HashSet::new();
    for (index, value) in values.enumerate() {
        if !seen.insert(value) {
            return Err(body_field_refusal(
                "items",
                Some(index),
                format!("each of the {field} is named once per call"),
                "value_error",
            ));
        }
    }
    Ok(())
}

/// The extension of the source for the scratch copy (ExifTool picks the file type from the source;
/// a plain, short extension keeps the name safe).
fn copy_extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty() && e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .map(|e| format!(".{}", e.to_ascii_lowercase()))
        .unwrap_or_default()
}

fn location_failure(error: &LocationError) -> ItemError {
    match error {
        LocationError::BadPosition => {
            ItemError::new(ErrorKind::Failed, "the file's position is not a number")
        }
        LocationError::LocationRemains(_) => ItemError::new(
            ErrorKind::Failed,
            "the copy still holds a place that could not be removed",
        ),
        LocationError::DetailsRemain(_) => ItemError::new(
            ErrorKind::Failed,
            "the copy still holds details that could not be removed",
        ),
        LocationError::ExifTool(e) => pool_failure(e, "location copy"),
    }
}

async fn copy_one(
    state: &AppState,
    reads: &PoolReads,
    project: ProjectId,
    key: &StorageKey,
    item: &LocationItem,
) -> Result<Written, ItemError> {
    if !matches!(key.root(), Root::Source | Root::Projects) {
        return Err(ItemError::new(
            ErrorKind::BadKey,
            "a copy is made of a photo of a source folder or a kept original",
        ));
    }
    let choice = LocationChoice::parse(&item.location).ok_or_else(|| {
        ItemError::new(
            ErrorKind::NotAllowed,
            "location must be coarse, drop or strip",
        )
    })?;
    let destination = key_under(
        project,
        &item.destination,
        "exports",
        "the project's exports folder",
    )?;
    let source = file_of(state, key.clone()).await?;
    let measured = source.to_path_buf();
    let length = on_blocking(move || std::fs::metadata(measured))
        .await?
        .map_err(|e| ItemError::new(ErrorKind::NotReadable, e.to_string()))?
        .len();
    if length > MAX_COPY_BYTES {
        return Err(ItemError::new(
            ErrorKind::TooLarge,
            "the file is too large to rewrite its place",
        ));
    }
    let scratch = scratch_dir().await?;
    let out = scratch.join(format!("copy{}", copy_extension(&source)));
    let made = reads
        .read(async {
            Ok(if item.allow_list {
                share_copy(&state.exiftool, &source, &out, choice).await
            } else {
                rewrite_copy(&state.exiftool, &source, &out, choice).await
            })
        })
        .await
        .map_err(|e| pool_failure(&e, "location copy"))
        .and_then(|made| made.map_err(|e| location_failure(&e)));
    let bytes = match made {
        Ok(()) => {
            let made = out.clone();
            on_blocking(move || std::fs::read(made))
                .await
                .and_then(|read| {
                    read.map_err(|e| ItemError::new(ErrorKind::NotReadable, e.to_string()))
                })
        }
        Err(e) => Err(e),
    };
    remove_scratch(scratch).await;
    let bytes = bytes?;
    let size = bytes.len();
    state
        .derived
        .put(&destination, Bytes::from(bytes))
        .await
        .map_err(|e| {
            ItemError::new(
                ErrorKind::Failed,
                format!("the store refused the copy: {e}"),
            )
        })?;
    Ok(Written {
        key: key.to_string(),
        destination: destination.to_string(),
        size,
    })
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
    fn a_zip_may_keep_its_sidecars_under_the_exports_folder_only() {
        let key = destination_key(PROJECT, "projects/12/derived/exports/work/a.xmp").unwrap();
        assert!(is_export_destination(&key));
        let kept = destination_key(PROJECT, "projects/12/derived/sidecars/p/a.xmp").unwrap();
        assert!(!is_export_destination(&kept));
        for outside in [
            "projects/13/derived/exports/work/a.xmp",
            "projects/12/derived/training/work/a.xmp",
        ] {
            assert_eq!(refused(outside).0, ErrorKind::NotAllowed, "{outside}");
        }
        assert_eq!(
            refused("projects/12/derived/exports/work/a.jpg").0,
            ErrorKind::BadKey
        );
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

    #[test]
    fn a_copy_item_may_say_it_is_an_allow_list_copy_and_says_not_by_default() {
        let item = |json: &str| serde_json::from_str::<LocationItem>(json).unwrap();
        let plain = item(r#"{"key":"k","destination":"d","location":"coarse"}"#);
        assert!(!plain.allow_list);
        let share = item(r#"{"key":"k","destination":"d","location":"drop","allow_list":true}"#);
        assert!(share.allow_list);
        assert!(
            serde_json::from_str::<LocationItem>(
                r#"{"key":"k","destination":"d","location":"drop","other":1}"#
            )
            .is_err()
        );
    }

    #[test]
    fn a_refused_strip_is_the_items_failure_and_names_no_tag() {
        let refused = location_failure(&LocationError::DetailsRemain(vec!["IFD0:Make".to_owned()]));
        assert_eq!(refused.kind, ErrorKind::Failed);
        assert_eq!(
            refused.detail,
            "the copy still holds details that could not be removed"
        );
    }

    #[test]
    fn the_three_rewrites_are_parsed_and_keep_is_not_one() {
        for ok in ["coarse", "drop", "strip"] {
            assert!(LocationChoice::parse(ok).is_some(), "{ok}");
        }
        assert!(LocationChoice::parse("keep").is_none());
    }
}
