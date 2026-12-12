//! `POST /internal/photo-path/v1/fingerprint`: the size, the modification time and both hashes of
//! a file and, when the body asks (`dimensions: true`), the oriented width and height of its header (`INTERFACE.md`
//! section 3.1), and [`file_of`], the one function that finds the file of a key for this call and
//! for `capture`. The header read goes through the ExifTool pool, so a caller that does not need
//! the size does not pay for it.

use std::fs::{File, Metadata};
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use op_local_file::{Root, check_original, check_stored_source, check_video_still};
use op_media::dimensions::{Dimensions, read_dimensions};
use op_media::imohash::hash_file;
use op_storage::error::StorageError;
use op_storage::hash::Sha256Stream;
use op_storage::keys::{ContentHash, StorageKey};
use op_storage::landing::Landing;
use op_storage::local::{LocalRoots, original_path, stored_source_path};
use op_storage::originals::{materialise, materialise_still};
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
    /// The modification time of the file whose bytes were hashed, in nanoseconds since the Unix
    /// epoch (the `st_mtime_ns` of Python's `os.stat`). With `size` it is the file version that
    /// shows an edit saved in place.
    mtime_ns: i64,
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
    let (stamp, sha256) = on_blocking(move || stamped_sha256_of(&hashed)).await??;
    let size_read = if dimensions {
        Some(header_size(state, reads, &path).await?)
    } else {
        None
    };
    Ok(Fingerprint {
        key: key.to_string(),
        size: stamp.len,
        mtime_ns: stamp.mtime_ns,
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

/// The file of a key for the length of one call. A landing, source or local-store file (a kept
/// original, the kept still of a video frame or a rendition of a video's poster) is the file
/// itself; a kept original or a kept video still on a bucket is a copy in the landing folder that is removed when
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

/// The file of a landing, source, kept-original, kept-video-still or poster-rendition key,
/// canonical and inside its root.
///
/// A landing or source key goes through [`LocalRoots::resolve`], an original's key through
/// [`original_path`] under the store's local directory, a video still's or a poster's through
/// [`stored_source_path`] (the one key rule of [`check_stored_source`]). An original on a store
/// with no local directory (a bucket) is copied into the landing folder by [`materialise`], which
/// checks its bytes against the key; a kept still on a bucket is copied the same way by
/// [`materialise_still`] (its key does not name its bytes: the caller checks the hash written with
/// the still). A poster rendition on a bucket is `bad_key` (it is read from a local store only).
/// Any other key is `bad_key`.
///
/// # Errors
///
/// [`ErrorKind::BadKey`] for a key that is none of the five forms, [`ErrorKind::NotFound`] for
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
    let copied = if check_video_still(key.as_str()).is_ok() {
        materialise_still(&state.durable, key.as_str(), &landing).await
    } else {
        materialise(&state.durable, key.as_str(), &landing).await
    };
    let copy = copied.map_err(|e| stored_error(&e))?;
    Ok(LocalFile {
        path: copy.path().to_path_buf(),
        temporary: true,
    })
}

/// `None` when the key is a kept original or the kept still of a video frame on a store with no local directory.
fn resolve(
    roots: &LocalRoots,
    store: Option<&Path>,
    key: &StorageKey,
) -> Result<Option<PathBuf>, ItemError> {
    if matches!(key.root(), Root::Landing | Root::Source) {
        return roots.resolve(key).map(Some).map_err(ItemError::from);
    }
    check_stored_source(key.as_str())?;
    if check_original(key.as_str()).is_ok() {
        return store
            .map(|dir| original_path(dir, key.as_str()).map_err(ItemError::from))
            .transpose();
    }
    match store {
        Some(dir) => stored_source_path(dir, key.as_str())
            .map(Some)
            .map_err(ItemError::from),
        None if check_video_still(key.as_str()).is_ok() => Ok(None),
        None => Err(ItemError::new(
            ErrorKind::BadKey,
            format!("{key} is read from a local store only; this store is a bucket"),
        )),
    }
}

/// What a failed copy of a stored original means to the caller.
pub(super) fn stored_error(error: &StorageError) -> ItemError {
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

/// The size of a file and its modification time in nanoseconds since the Unix epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    len: u64,
    mtime_ns: i64,
}

impl Stamp {
    /// The stamp of an open file's metadata.
    ///
    /// [`Metadata::modified`] is the `mtime` of `stat` on Unix, with the nanosecond part the file
    /// system keeps, and `ftLastWriteTime` (100 ns steps) on Windows. A time before the epoch is
    /// negative.
    fn of(meta: &Metadata) -> Result<Self, ItemError> {
        let modified = meta.modified().map_err(io_error)?;
        Ok(Self {
            len: meta.len(),
            mtime_ns: epoch_ns(modified)?,
        })
    }
}

/// `time` in nanoseconds since the Unix epoch, negative before it.
fn epoch_ns(time: SystemTime) -> Result<i64, ItemError> {
    let out_of_range = || {
        ItemError::new(
            ErrorKind::NotReadable,
            "the modification time is out of range",
        )
    };
    match time.duration_since(UNIX_EPOCH) {
        Ok(after) => i64::try_from(after.as_nanos()).map_err(|_| out_of_range()),
        Err(before) => i64::try_from(before.duration().as_nanos())
            .ok()
            .and_then(i64::checked_neg)
            .ok_or_else(out_of_range),
    }
}

/// The size from the file's metadata and the SHA-256 streamed in [`READ_BLOCK`] reads.
pub(crate) fn sha256_of(path: &Path) -> Result<(u64, ContentHash), ItemError> {
    let (stamp, sha256) = stamped_sha256_of(path)?;
    Ok((stamp.len, sha256))
}

/// [`sha256_of`] and the file's modification time, which belongs to the bytes that were hashed:
/// the stamp is read from the open file before the read and again after it, and a file that was
/// written to meanwhile is `failed` rather than answered with a version of other bytes.
fn stamped_sha256_of(path: &Path) -> Result<(Stamp, ContentHash), ItemError> {
    let mut file = File::open(path).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() {
        return Err(ItemError::new(ErrorKind::NotReadable, "not a regular file"));
    }
    let before = Stamp::of(&meta)?;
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
    let after = Stamp::of(&file.metadata().map_err(io_error)?)?;
    if stream.len() != before.len || after != before {
        return Err(ItemError::new(
            ErrorKind::Failed,
            "the file changed while it was read",
        ));
    }
    Ok((before, stream.finish()))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn the_epoch_nanoseconds_keep_their_nanosecond_part_on_both_sides_of_the_epoch() {
        let after = UNIX_EPOCH + Duration::new(1_700_000_000, 123_456_789);
        assert_eq!(epoch_ns(after).unwrap(), 1_700_000_000_123_456_789);
        assert_eq!(epoch_ns(UNIX_EPOCH).unwrap(), 0);
        let before = UNIX_EPOCH - Duration::new(2, 500_000_000);
        assert_eq!(epoch_ns(before).unwrap(), -2_500_000_000);
    }

    #[test]
    fn a_time_beyond_the_range_of_an_i64_is_not_readable() {
        let far = UNIX_EPOCH + Duration::from_secs(10_000_000_000);
        assert_eq!(epoch_ns(far).unwrap_err().kind, ErrorKind::NotReadable);
    }
}
