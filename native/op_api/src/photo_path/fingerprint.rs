//! `POST /internal/photo-path/v1/fingerprint`: the size and both hashes of a file
//! and the oriented width and height of its header (`INTERFACE.md` section 3.1), and [`file_of`], the one function that finds the file of a key
//! for this call and for `capture`.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_local_file::{Root, check_original};
use op_media::dimensions::read_dimensions;
use op_media::exiftool::{Busy, ExifToolError};
use op_media::imohash::hash_file;
use op_storage::durable::STORAGE_URL_KEY;
use op_storage::hash::Sha256Stream;
use op_storage::keys::StorageKey;
use op_storage::local::{LocalRoots, original_path};
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::photo_path::items::{Call, on_blocking, run_items};
use crate::photo_path::wire::{ErrorKind, ItemError, ItemResults};
use crate::state::AppState;

/// The SHA-256 is read in blocks of this many bytes.
const READ_BLOCK: usize = 1024 * 1024;

/// The body of a call that takes a list of keys.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keys {
    /// The keys, at most [`crate::photo_path::items::MAX_ITEMS`].
    pub keys: Vec<String>,
}

/// The route of this call.
pub fn routes() -> Router<AppState> {
    Router::new().route("/internal/photo-path/v1/fingerprint", post(handler))
}

#[derive(Serialize)]
struct Fingerprint {
    key: String,
    size: u64,
    imohash: String,
    sha256: String,
    width: u32,
    height: u32,
}

async fn handler(
    State(state): State<AppState>,
    Json(body): Json<Keys>,
) -> Result<Json<ItemResults>, ApiError> {
    let state = &state;
    run_items(state, Call::new("fingerprint"), &body.keys, |key| {
        fingerprint_of(state, key)
    })
    .await
}

async fn fingerprint_of(state: &AppState, key: StorageKey) -> Result<Fingerprint, ItemError> {
    let path = file_of(state, key.clone()).await?;
    let imohash = hash_file(path.clone()).await.map_err(io_error)?.to_hex();
    let hashed = path.clone();
    let (size, sha256) = on_blocking(move || sha256_of(&hashed)).await??;
    let read = read_dimensions(&state.exiftool, &path)
        .await
        .map_err(pool_failure)?;
    let dimensions = read
        .ok_or_else(|| ItemError::new(ErrorKind::NotReadable, "the file's header gives no size"))?;
    Ok(Fingerprint {
        key: key.to_string(),
        size,
        imohash,
        sha256,
        width: dimensions.width,
        height: dimensions.height,
    })
}

/// The item error of an ExifTool pool that did not read: `busy` under load, `unavailable` for
/// every other outage.
fn pool_failure(error: ExifToolError) -> ItemError {
    match error {
        ExifToolError::Busy(Busy::QueueFull | Busy::WaitedTooLong) => {
            ItemError::new(ErrorKind::Failed, "busy")
        }
        error => {
            tracing::warn!(%error, "size read failed");
            ItemError::new(ErrorKind::Failed, "unavailable")
        }
    }
}

/// The file of a landing, source or kept-original key, canonical and inside its root.
///
/// A landing or source key goes through [`LocalRoots::resolve`], an original's key through
/// [`original_path`] under the store's local directory. Any other key is `bad_key`.
///
/// # Errors
///
/// [`ErrorKind::BadKey`] for a key that is none of the three forms, [`ErrorKind::NotReadable`]
/// when an original is asked of a store with no local directory, and the item error of the
/// key error (`not_found`, `not_allowed`, `not_readable`) when the file cannot be resolved.
pub async fn file_of(state: &AppState, key: StorageKey) -> Result<PathBuf, ItemError> {
    let roots = std::sync::Arc::clone(&state.roots);
    let store = state.durable.local_root().map(Path::to_path_buf);
    on_blocking(move || resolve(&roots, store.as_deref(), &key)).await?
}

fn resolve(
    roots: &LocalRoots,
    store: Option<&Path>,
    key: &StorageKey,
) -> Result<PathBuf, ItemError> {
    if matches!(key.root(), Root::Landing | Root::Source) {
        return roots.resolve(key).map_err(ItemError::from);
    }
    check_original(key.as_str())?;
    let dir = store.ok_or_else(|| {
        ItemError::new(
            ErrorKind::NotReadable,
            format!(
                "{STORAGE_URL_KEY} names no local directory, so a kept original cannot be read"
            ),
        )
    })?;
    original_path(dir, key.as_str()).map_err(ItemError::from)
}

fn io_error(e: io::Error) -> ItemError {
    let kind = match e.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => ErrorKind::NotFound,
        _ => ErrorKind::NotReadable,
    };
    ItemError::new(kind, e.to_string())
}

/// The size from the file's metadata and the SHA-256 streamed in [`READ_BLOCK`] reads.
fn sha256_of(path: &Path) -> Result<(u64, String), ItemError> {
    let mut file = File::open(path).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() {
        return Err(ItemError::new(ErrorKind::NotReadable, "not a regular file"));
    }
    file.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let mut stream = Sha256Stream::new();
    let mut block = vec![0_u8; READ_BLOCK];
    loop {
        let n = file.read(&mut block).map_err(io_error)?;
        if n == 0 {
            break;
        }
        stream.update(&block[..n]);
    }
    if stream.len() != meta.len() {
        return Err(ItemError::new(
            ErrorKind::Failed,
            "the file changed size while it was read",
        ));
    }
    Ok((meta.len(), stream.finish().to_string()))
}
