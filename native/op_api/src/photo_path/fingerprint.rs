//! `POST /internal/photo-path/v1/fingerprint`: the size and both hashes of a file and, when the
//! body asks (`dimensions: true`), the oriented width and height of its header (`INTERFACE.md`
//! section 3.1), and [`file_of`], the one function that finds the file of a key for this call and
//! for `capture`. The header read goes through the ExifTool pool, so a caller that does not need
//! the size does not pay for it.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::{Path, PathBuf};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_local_file::{Root, check_original};
use op_media::dimensions::{Dimensions, read_dimensions};
use op_media::imohash::hash_file;
use op_storage::error::StorageError;
use op_storage::hash::Sha256Stream;
use op_storage::keys::{ContentHash, StorageKey};
use op_storage::landing::Landing;
use op_storage::local::{LocalRoots, original_path};
use op_storage::originals::materialise;
use serde::{Deserialize, Serialize};

use crate::errors::ApiError;
use crate::photo_path::items::{Call, PoolReads, on_blocking, pool_failure, run_items};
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

/// The body of a `fingerprint` call.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FingerprintBody {
    /// The keys, at most [`crate::photo_path::items::MAX_ITEMS`].
    keys: Vec<String>,
    /// Read the oriented width and height of each file's header too (default: do not).
    #[serde(default)]
    dimensions: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    height: Option<u32>,
}

async fn handler(
    State(state): State<AppState>,
    Json(body): Json<FingerprintBody>,
) -> Result<Json<ItemResults>, ApiError> {
    let state = &state;
    let reads = PoolReads::for_call(state);
    let (reads, dimensions) = (&reads, body.dimensions);
    run_items(state, Call::new("fingerprint"), &body.keys, |key| {
        fingerprint_of(state, reads, dimensions, key)
    })
    .await
}

async fn fingerprint_of(
    state: &AppState,
    reads: &PoolReads,
    dimensions: bool,
    key: StorageKey,
) -> Result<Fingerprint, ItemError> {
    let path = file_of(state, key.clone()).await?;
    let imohash = hash_file(path.to_path_buf())
        .await
        .map_err(io_error)?
        .to_hex();
    let hashed = path.to_path_buf();
    let (size, sha256) = on_blocking(move || sha256_of(&hashed)).await??;
    let size_read = if dimensions {
        Some(header_size(state, reads, &path).await?)
    } else {
        None
    };
    Ok(Fingerprint {
        key: key.to_string(),
        size,
        imohash,
        sha256: sha256.to_string(),
        width: size_read.map(|d| d.width),
        height: size_read.map(|d| d.height),
    })
}

/// The oriented size of the file's header, read through the pool when this call's turn comes.
async fn header_size(
    state: &AppState,
    reads: &PoolReads,
    path: &Path,
) -> Result<Dimensions, ItemError> {
    let read = reads
        .read(read_dimensions(&state.exiftool, path))
        .await
        .map_err(|e| pool_failure(&e, "size read"))?;
    read.ok_or_else(|| ItemError::new(ErrorKind::NotReadable, "the file's header gives no size"))
}

/// The file of a key for the length of one call. A landing, source or local-store file is the
/// file itself; a kept original on a bucket is a copy in the landing folder that is removed when
/// this value is dropped, so a call that ends, fails or is dropped by its client leaves none.
///
/// The copy is removed with two `unlink`-class calls in `Drop` (a file and its empty folder): a
/// `Drop` cannot await, and a removal handed to a task would let the call answer before the file
/// is gone.
#[derive(Debug)]
pub struct LocalFile {
    path: PathBuf,
    temporary: bool,
}

impl Deref for LocalFile {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.path
    }
}

impl Drop for LocalFile {
    fn drop(&mut self) {
        if !self.temporary {
            return;
        }
        match std::fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(error = %e, "a copy of a stored original could not be removed");
                return;
            }
        }
        if let Some(folder) = self.path.parent() {
            let _ = std::fs::remove_dir(folder);
        }
    }
}

/// The file of a landing, source or kept-original key, canonical and inside its root.
///
/// A landing or source key goes through [`LocalRoots::resolve`], an original's key through
/// [`original_path`] under the store's local directory. An original on a store with no local
/// directory (a bucket) is copied into the landing folder by [`materialise`], which checks its
/// bytes against the key. Any other key is `bad_key`.
///
/// # Errors
///
/// [`ErrorKind::BadKey`] for a key that is none of the three forms, [`ErrorKind::NotFound`] for
/// a missing file or object, [`ErrorKind::Failed`] with detail `changed...` when a stored
/// original's bytes are not the ones its key names, and the item error of the key error
/// (`not_allowed`, `not_readable`) when the file cannot be resolved.
pub async fn file_of(state: &AppState, key: StorageKey) -> Result<LocalFile, ItemError> {
    let roots = std::sync::Arc::clone(&state.roots);
    let store = state.durable.local_root().map(Path::to_path_buf);
    let resolved = {
        let key = key.clone();
        on_blocking(move || resolve(&roots, store.as_deref(), &key)).await??
    };
    if let Some(path) = resolved {
        return Ok(LocalFile {
            path,
            temporary: false,
        });
    }
    let landing = Landing::new(&state.roots);
    let copy = materialise(&state.durable, key.as_str(), &landing)
        .await
        .map_err(|e| stored_error(&e))?;
    Ok(LocalFile {
        path: copy.path().to_path_buf(),
        temporary: true,
    })
}

/// `None` when the key is a kept original on a store with no local directory.
fn resolve(
    roots: &LocalRoots,
    store: Option<&Path>,
    key: &StorageKey,
) -> Result<Option<PathBuf>, ItemError> {
    if matches!(key.root(), Root::Landing | Root::Source) {
        return roots.resolve(key).map(Some).map_err(ItemError::from);
    }
    check_original(key.as_str())?;
    store
        .map(|dir| original_path(dir, key.as_str()).map_err(ItemError::from))
        .transpose()
}

/// What a failed copy of a stored original means to the caller.
fn stored_error(error: &StorageError) -> ItemError {
    match error {
        StorageError::NotFound { .. } => ItemError::new(ErrorKind::NotFound, error.to_string()),
        StorageError::ContentMismatch { .. } | StorageError::SizeMismatch { .. } => {
            ItemError::new(ErrorKind::Failed, format!("changed: {error}"))
        }
        _ => ItemError::new(ErrorKind::Failed, error.to_string()),
    }
}

fn io_error(e: io::Error) -> ItemError {
    let kind = match e.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => ErrorKind::NotFound,
        _ => ErrorKind::NotReadable,
    };
    ItemError::new(kind, e.to_string())
}

/// The size from the file's metadata and the SHA-256 streamed in [`READ_BLOCK`] reads.
pub(crate) fn sha256_of(path: &Path) -> Result<(u64, ContentHash), ItemError> {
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
    Ok((meta.len(), stream.finish()))
}
