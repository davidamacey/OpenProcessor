//! Reading a stored object through the store's object API: a kept original (into memory, as a
//! stream, as a size, into a landing file), one byte range of it, and the same stream and size
//! for a derived file (`Derived::stream` and `Derived::head` in the derived module).
//!
//! A local store reads a kept original from its file ([`crate::local::original_path`], chapter 1);
//! these functions are for a store that has no directory, an S3 bucket. `stream` and `size`
//! serve both kinds, because a stream is not a path.
//!
//! A range is read with `GetOptions::range`, so the store cuts the bytes (an S3 server answers
//! `206 Partial Content`, RFC 9110 section 14): <https://docs.rs/object_store/0.14.2/object_store/struct.GetOptions.html>
//! and <https://docs.rs/object_store/0.14.2/object_store/enum.GetRange.html>. The one `head` made
//! first only decides whether the range can be served: the crate's own answer to a start past the
//! end differs by store, and a caller needs one error for it.

use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};

use bytes::{Bytes, BytesMut};
use futures_util::stream::BoxStream;
use futures_util::{StreamExt, TryStreamExt};
use object_store::path::Path as StorePath;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use op_local_file::{check_original, check_video_still};
use uuid::Uuid;

use crate::durable::Durable;
use crate::error::StorageError;
use crate::keys::StorageKey;
use crate::landing::{LandedPart, Landing};

/// One byte range of an object, as an HTTP `Range` header says it (RFC 9110 section 14.1.2). It
/// holds no `object_store` type, so a caller that does not depend on that crate can build it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteRange {
    /// `bytes=start-end` (`end_inclusive` is the last byte wanted) or, with no end,
    /// `bytes=start-` (to the end of the object).
    Span {
        /// The first byte wanted.
        start: u64,
        /// The last byte wanted, or `None` for the rest of the object.
        end_inclusive: Option<u64>,
    },
    /// `bytes=-n`: the last `n` bytes.
    Suffix(u64),
}

impl ByteRange {
    /// The crate's form of this range for an object of `total` bytes, `None` when no byte of the
    /// object is in it (a start at or past the end, an end before the start, a suffix of 0, an
    /// empty object).
    fn resolve(self, total: u64) -> Option<GetRange> {
        match self {
            Self::Span {
                start,
                end_inclusive,
            } if start < total => match end_inclusive {
                None => Some(GetRange::Offset(start)),
                Some(end) if end >= start => {
                    Some(GetRange::Bounded(start..end.saturating_add(1).min(total)))
                }
                Some(_) => None,
            },
            Self::Suffix(n) if n > 0 && total > 0 => Some(GetRange::Suffix(n)),
            Self::Span { .. } | Self::Suffix(_) => None,
        }
    }
}

/// An object (or a range of it) as a stream of chunks, never held whole.
pub struct StoredStream {
    /// The size of the whole object.
    pub total: u64,
    /// The bytes of the object this stream carries (the whole object when no range was asked).
    pub served: Range<u64>,
    /// The bytes, in order.
    pub body: BoxStream<'static, Result<Bytes, StorageError>>,
}

impl fmt::Debug for StoredStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredStream")
            .field("total", &self.total)
            .field("served", &self.served)
            .finish_non_exhaustive()
    }
}

/// A stored original copied into a landing file, for a program that needs a path (ExifTool).
///
/// The file is removed by [`TempOriginal::remove`] and by nothing else: no sweep of the landing
/// zone exists yet (a later lane builds the reconcile tick, see `reconcile.rs`), so a process
/// killed between [`materialise`] and `remove` leaves its file behind.
#[derive(Debug)]
pub struct TempOriginal {
    path: PathBuf,
    size: u64,
}

impl TempOriginal {
    pub(crate) fn new(part: &LandedPart) -> Self {
        Self {
            path: part.path.clone(),
            size: part.size,
        }
    }

    /// Where the file is, inside the landing root.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Its size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Delete the file and its folder. A file that is already gone is not an error.
    ///
    /// # Errors
    ///
    /// [`StorageError::Io`] when the file exists and cannot be deleted.
    pub async fn remove(self) -> Result<(), StorageError> {
        remove_part(&self.path).await
    }
}

/// Read a stored original into memory.
///
/// `head` first: an object over `max_bytes` is refused before any byte is downloaded.
///
/// # Errors
///
/// [`StorageError::Refused`] for a key that is not an original's (or an object over `max_bytes`),
/// [`StorageError::NotFound`] when there is no such object, [`StorageError::SizeMismatch`] when
/// the body is not the size the `head` gave, [`StorageError::Store`] when the store fails.
pub async fn read(durable: &Durable, key: &str, max_bytes: u64) -> Result<Bytes, StorageError> {
    let key = original_key(key)?;
    let store = durable.store().as_ref();
    let size = head_size(store, key.as_path()).await?;
    if size > max_bytes {
        return Err(StorageError::Refused {
            key: key.to_string(),
            reason: "larger than the size allowed for a read into memory",
        });
    }
    let mut body = open_stream(store, key.as_path(), None).await?.body;
    let mut buf = BytesMut::with_capacity(usize::try_from(size).unwrap_or_default());
    while let Some(chunk) = body.try_next().await? {
        buf.extend_from_slice(&chunk);
        if buf.len() as u64 > size {
            break;
        }
    }
    if buf.len() as u64 != size {
        return Err(StorageError::SizeMismatch {
            key: key.to_string(),
            expected: size,
            found: buf.len() as u64,
        });
    }
    Ok(buf.freeze())
}

/// Stream a stored original, or one byte range of it (a browser's `Range` request).
///
/// # Errors
///
/// [`StorageError::Refused`] for a key that is not an original's, [`StorageError::NotFound`] when
/// there is no such object, [`StorageError::RangeNotSatisfiable`] when no byte of the object is
/// in `range`, [`StorageError::Store`] when the store fails (also from the stream).
pub async fn stream(
    durable: &Durable,
    key: &str,
    range: Option<ByteRange>,
) -> Result<StoredStream, StorageError> {
    let key = original_key(key)?;
    open_stream(durable.store().as_ref(), key.as_path(), range).await
}

/// The size of a stored original: one `head`.
///
/// # Errors
///
/// [`StorageError::Refused`] for a key that is not an original's, [`StorageError::NotFound`] when
/// there is no such object, [`StorageError::Store`] when the store fails.
pub async fn size(durable: &Durable, key: &str) -> Result<u64, StorageError> {
    let key = original_key(key)?;
    head_size(durable.store().as_ref(), key.as_path()).await
}

/// Copy a stored original into a landing file and check its SHA-256 against the key (an
/// original's key ends in the hash of its bytes).
///
/// # Errors
///
/// [`StorageError::Refused`] for a key that is not an original's, [`StorageError::NotFound`] when
/// there is no such object, [`StorageError::ContentMismatch`] when the bytes do not hash to the
/// key (the file is removed), [`StorageError::Io`] when the landing file cannot be written,
/// [`StorageError::Store`] when the store fails.
pub async fn materialise(
    durable: &Durable,
    key: &str,
    landing: &Landing,
) -> Result<TempOriginal, StorageError> {
    let key = original_key(key)?;
    let part = download_to_landing(durable.store().as_ref(), key.as_path(), landing).await?;
    let hash = key.as_str().rsplit('/').next().unwrap_or_default();
    if part.sha256.to_string() != hash {
        remove_part(&part.path).await?;
        return Err(StorageError::ContentMismatch {
            key: key.to_string(),
        });
    }
    Ok(TempOriginal::new(&part))
}

/// Copy the kept still of a video frame into a landing file, for a store that has no directory.
///
/// A still's key does not name its bytes (an original's key ends in their hash), so nothing is
/// checked against it here: the caller holds the SHA-256 written with the still and checks the
/// bytes it reads (`land_copy` does).
///
/// # Errors
///
/// [`StorageError::Refused`] for a key that is not the kept still of a video frame,
/// [`StorageError::NotFound`] when there is no such object, [`StorageError::SizeMismatch`] when
/// the body is not the size the store gave, [`StorageError::Io`] when the landing file cannot be
/// written, [`StorageError::Store`] when the store fails.
pub async fn materialise_still(
    durable: &Durable,
    key: &str,
    landing: &Landing,
) -> Result<TempOriginal, StorageError> {
    check_video_still(key).map_err(|_| StorageError::Refused {
        key: key.to_owned(),
        reason: "not the kept still of a video frame (projects/<id>/derived/video/<video>/stills/<time>.jpg)",
    })?;
    let key = StorageKey::parse(key).map_err(StorageError::Key)?;
    let part = download_to_landing(durable.store().as_ref(), key.as_path(), landing).await?;
    Ok(TempOriginal::new(&part))
}

fn original_key(key: &str) -> Result<StorageKey, StorageError> {
    check_original(key).map_err(|_| StorageError::Refused {
        key: key.to_owned(),
        reason: "not a kept original's key (projects/<id>/originals/<xx>/<sha256>)",
    })?;
    StorageKey::parse(key).map_err(StorageError::Key)
}

pub(crate) async fn head_size(
    store: &dyn ObjectStore,
    location: &StorePath,
) -> Result<u64, StorageError> {
    match store.head(location).await {
        Ok(meta) => Ok(meta.size),
        Err(e) => Err(store_error("head", location, e)),
    }
}

pub(crate) async fn open_stream(
    store: &dyn ObjectStore,
    location: &StorePath,
    range: Option<ByteRange>,
) -> Result<StoredStream, StorageError> {
    let mut options = GetOptions::default();
    if let Some(range) = range {
        let total = head_size(store, location).await?;
        let resolved = range
            .resolve(total)
            .ok_or_else(|| StorageError::RangeNotSatisfiable {
                key: location.to_string(),
                total,
            })?;
        options = options.with_range(Some(resolved));
    }
    let result = store
        .get_opts(location, options)
        .await
        .map_err(|e| store_error("get", location, e))?;
    let (total, served) = (result.meta.size, result.range.clone());
    let name = location.to_string();
    let body = result
        .into_stream()
        .map_err(move |source| StorageError::Store {
            op: "get",
            key: name.clone(),
            source,
        })
        .boxed();
    Ok(StoredStream {
        total,
        served,
        body,
    })
}

/// Download `location` into a fresh landing file. The size is checked against the store's; the
/// hash is the caller's to check.
pub(crate) async fn download_to_landing(
    store: &dyn ObjectStore,
    location: &StorePath,
    landing: &Landing,
) -> Result<LandedPart, StorageError> {
    let stored = open_stream(store, location, None).await?;
    let mut writer = landing.begin_part(Uuid::new_v4(), 0);
    let mut body = stored.body;
    let copied = async {
        while let Some(chunk) = body.try_next().await? {
            writer.write(&chunk).await?;
        }
        Ok(())
    }
    .await;
    if let Err(e) = copied {
        let _ = writer.discard().await;
        return Err(e);
    }
    let part = writer.finish().await?;
    if part.size != stored.total {
        remove_part(&part.path).await?;
        return Err(StorageError::SizeMismatch {
            key: location.to_string(),
            expected: stored.total,
            found: part.size,
        });
    }
    Ok(part)
}

async fn remove_part(path: &Path) -> Result<(), StorageError> {
    match tokio::fs::remove_file(path).await {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(StorageError::io("remove", path, e)),
    }
    if let Some(folder) = path.parent() {
        let _ = tokio::fs::remove_dir(folder).await;
    }
    Ok(())
}

fn store_error(
    op: &'static str,
    location: &StorePath,
    source: object_store::Error,
) -> StorageError {
    match source {
        object_store::Error::NotFound { .. } => StorageError::NotFound {
            key: location.to_string(),
        },
        source => StorageError::Store {
            op,
            key: location.to_string(),
            source,
        },
    }
}
