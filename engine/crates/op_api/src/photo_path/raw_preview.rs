//! `POST /internal/photo-path/v1/raw_preview`: the JPEG a camera RAW carries inside it, kept in the
//! project's derived folder under the content of the RAW
//! (`projects/<project key>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg`, [`StorageKey::raw_preview`]).
//!
//! A lone RAW becomes a photo from this picture: Python hands the preview, not the RAW, to the
//! frame engine, and the RAW stays the original. The picture is read through the ExifTool pool
//! ([`op_media::preview::read_embedded_jpeg`]) and made once: a second call for the same content
//! finds it in the store and reads nothing. A file with a RAW name that ExifTool reads as a picture
//! format the engine decodes (a JPEG, a PNG, ...) is that picture: the answer has no `preview_key` and
//! Python hands the engine the file itself. A file that is no camera RAW by its content, or a RAW with
//! no JPEG (`no_embedded_jpeg`) or a listed one that is no JPEG of its stated size (`not_a_jpeg`), is
//! that item's error, never a guess from the suffix. Python reads the last two as the reason the RAW
//! itself goes to the engine, not as a failure.
//!
//! The answer also carries the size a full LibRaw decode of the RAW yields (`full_width`,
//! `full_height`, [`op_media::raw_size::developed_size`]): the photo is stored with that size even
//! when the preview serves, because zoom, print and export size their requests from it and must ask
//! the RAW for full-resolution pixels (plan 08 section 4.7). Python decides from it whether the
//! preview serves at all. A RAW LibRaw cannot open has no size (`null`): it can only be a photo
//! through its preview.

use std::path::PathBuf;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use object_store::ObjectStoreExt;
use op_media::preview::{Embedded, PreviewRead, read_embedded_jpeg};
use op_media::raw_size::developed_size;
use op_storage::keys::{ProjectId, StorageKey};
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::photo_path::fingerprint::{file_of, sha256_of};
use crate::photo_path::items::{Call, PoolReads, on_blocking, pool_failure, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults};
use crate::state::AppState;

/// How long one picture read may take: two ExifTool reads of a RAW of up to a few hundred megabytes.
const PICTURE_BOUND: Duration = Duration::from_secs(120);

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/raw_preview", post(handler))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviewRequest {
    project_key: i64,
    keys: Vec<String>,
}

/// The preview of one RAW: where it is, how big and whether this call made it. A file that is a
/// picture of its own has no `preview_key` (`null`): the file itself is decoded, `size` is its size.
/// `full_width` and `full_height` are the upright size of the RAW's full decode (`null` for a picture
/// of its own, and for a RAW LibRaw does not read).
#[derive(Debug, Serialize)]
#[expect(
    clippy::struct_field_names,
    reason = "`preview_key` is the wire name of the field"
)]
struct Preview {
    key: String,
    preview_key: Option<String>,
    size: u64,
    created: bool,
    full_width: Option<u32>,
    full_height: Option<u32>,
}

async fn handler(
    State(state): State<AppState>,
    Json(request): Json<PreviewRequest>,
) -> Result<Json<ItemResults>, ApiError> {
    let project = ProjectId(request.project_key);
    let (state, reads) = (&state, PoolReads::for_call(&state));
    let reads = &reads;
    run_items(state, Call::new("raw_preview"), &request.keys, |key| {
        preview_of(state, reads, project, key)
    })
    .await
}

async fn preview_of(
    state: &AppState,
    reads: &PoolReads,
    project: ProjectId,
    key: StorageKey,
) -> Result<Preview, ItemError> {
    let path = file_of(state, key.clone()).await?;
    let hashed = path.to_path_buf();
    let (file_size, sha256) = on_blocking(move || sha256_of(&hashed)).await??;
    let preview_key = StorageKey::raw_preview(project, &sha256);
    let made = |size: u64, created: bool, full: Option<(u32, u32)>| Preview {
        key: key.to_string(),
        preview_key: Some(preview_key.to_string()),
        size,
        created,
        full_width: full.map(|(w, _)| w),
        full_height: full.map(|(_, h)| h),
    };
    match state.durable.store().head(preview_key.as_path()).await {
        Ok(found) => {
            let full = full_size_of(path.to_path_buf()).await;
            return Ok(made(found.size, false, full));
        }
        Err(object_store::Error::NotFound { .. }) => {}
        Err(e) => {
            return Err(ItemError::new(
                ErrorKind::Failed,
                format!("head of {preview_key}: {e}"),
            ));
        }
    }
    let read = reads
        .read(read_embedded_jpeg(&state.exiftool, &path, PICTURE_BOUND))
        .await
        .map_err(|e| pool_failure(&e, "raw preview read"))?;
    let bytes = match read {
        PreviewRead::Jpeg { bytes, .. } => bytes,
        PreviewRead::Itself { .. } => {
            return Ok(Preview {
                key: key.to_string(),
                preview_key: None,
                size: file_size,
                created: false,
                full_width: None,
                full_height: None,
            });
        }
        PreviewRead::Refused(why) => return Err(refusal(&why)),
    };
    let size = bytes.len() as u64;
    state
        .derived
        .put(&preview_key, Bytes::from(bytes))
        .await
        .map_err(|e| {
            ItemError::new(
                ErrorKind::Failed,
                format!("the store refused the preview: {e}"),
            )
        })?;
    let full = full_size_of(path.to_path_buf()).await;
    Ok(made(size, true, full))
}

/// The upright size a full decode of the RAW at `path` yields, from its headers (a blocking read); `None`
/// when LibRaw cannot give one, which is logged and leaves the RAW with its preview only.
async fn full_size_of(path: PathBuf) -> Option<(u32, u32)> {
    let named = path.clone();
    match on_blocking(move || developed_size(&path)).await {
        Ok(Ok(size)) => Some(size),
        Ok(Err(why)) => {
            tracing::info!(path = %named.display(), %why, "raw_full_size_unavailable");
            None
        }
        Err(_) => None,
    }
}

/// The item error of a file that gave no picture.
fn refusal(why: &Embedded) -> ItemError {
    match why {
        Embedded::NotRaw { file_type } => ItemError::new(
            ErrorKind::NotARaw,
            match file_type {
                Some(t) => format!("ExifTool reads this file as {t}, not as a camera RAW"),
                None => "ExifTool finds no known file format in this file".to_owned(),
            },
        ),
        Embedded::NoJpeg { file_type } => ItemError::new(
            ErrorKind::NoEmbeddedJpeg,
            format!("this {file_type} file carries no embedded JPEG"),
        ),
        Embedded::NotAJpeg {
            file_type,
            tag,
            size,
        } => ItemError::new(
            ErrorKind::NotAJpeg,
            format!(
                "this {file_type} file lists {tag} ({size} bytes), but what ExifTool extracts is not a JPEG of that size"
            ),
        ),
        Embedded::Largest { .. } | Embedded::Picture { .. } => {
            ItemError::new(ErrorKind::Failed, "the embedded JPEG was not read")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preview_answers_the_full_size_under_the_names_python_reads() {
        let kept = serde_json::to_value(Preview {
            key: "source/a.cr2".into(),
            preview_key: Some("projects/12/derived/raw_previews/ab/x.jpg".into()),
            size: 9,
            created: true,
            full_width: Some(5792),
            full_height: Some(4352),
        })
        .unwrap();
        assert_eq!(kept["full_width"], 5792);
        assert_eq!(kept["full_height"], 4352);
        let itself = serde_json::to_value(Preview {
            key: "source/a.dng".into(),
            preview_key: None,
            size: 9,
            created: false,
            full_width: None,
            full_height: None,
        })
        .unwrap();
        assert!(itself["full_width"].is_null() && itself["full_height"].is_null());
    }

    fn refused(why: Embedded) -> (ErrorKind, String) {
        let e = refusal(&why);
        (e.kind, e.detail)
    }

    #[test]
    fn a_file_that_is_no_raw_and_a_raw_without_a_jpeg_have_their_own_kind_and_name_the_format() {
        assert_eq!(
            refused(Embedded::NotRaw {
                file_type: Some("TIFF".into())
            }),
            (
                ErrorKind::NotARaw,
                "ExifTool reads this file as TIFF, not as a camera RAW".to_owned()
            )
        );
        assert_eq!(
            refused(Embedded::NotRaw { file_type: None }).0,
            ErrorKind::NotARaw
        );
        assert_eq!(
            refused(Embedded::NoJpeg {
                file_type: "IIQ".into()
            }),
            (
                ErrorKind::NoEmbeddedJpeg,
                "this IIQ file carries no embedded JPEG".to_owned()
            )
        );
        assert_eq!(
            refused(Embedded::NotAJpeg {
                file_type: "CRW".into(),
                tag: "CanonRaw:JpgFromRaw".into(),
                size: 21262
            }),
            (
                ErrorKind::NotAJpeg,
                "this CRW file lists CanonRaw:JpgFromRaw (21262 bytes), but what ExifTool extracts is not a JPEG of that size"
                    .to_owned()
            )
        );
    }
}
