//! Reading a photo by key (the `read_by_key` extension of protocol version 1): the engine's
//! configured read-only roots, the check of a key against them that needs no disk, and the read
//! itself, which runs on the finish pool (`Device::host`), never on the network runtime.
//!
//! The rule that turns a key into a file is `op_local_file::resolve_under`, the one copy the
//! server's `op_storage` uses too: a key resolves only to a file inside the canonical root, and a
//! symlink that leaves the root is refused. A kept original,
//! `projects/<project>/originals/<xx>/<sha256>`, the kept still of a video frame and a poster
//! rendition (the three shapes of `op_local_file::check_stored_source`) are found with
//! `op_storage::local::stored_source_path` under the local store directory (`OP_STORAGE_URL`),
//! which applies the same containment. With an `s3://` store there is no directory: an original
//! is fetched from the bucket on the network runtime ([`KeyedRoots::read_stored`]); a still or a
//! poster is refused (they are read from a local store only). After the read the photo is the same `Bytes` a bytes
//! request carries and follows the same path (route, budget, decode); only the way the bytes
//! arrive differs.
//!
//! Memory: a keyed request holds the file once, in one buffer of exactly its size, which is what
//! a bytes request holds in its message. The claim's size is checked against the message limit
//! before the file is opened, so a photo a bytes request would be refused for is refused here
//! without a read; the in-flight cap bounds the buffers, and the finish pool's threads bound the
//! files open at once.

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use op_local_file::{
    CanonicalDirError, FileRef, KeyError, Root, canonical_dir, check_original, resolve_under,
};
use op_storage::durable::Durable;
use op_storage::error::StorageError;
use op_storage::local::stored_source_path;
use op_storage::originals;
use rustix::fs::OFlags;

use crate::pyfmt::repr_str;
use crate::wire::request::RequestError;

/// Why a file was not read: the photo status that answers it, and what happened, for the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// `missing`, `changed`, `too_large` or `unreadable` (`read_by_key` in the contract).
    pub status: &'static str,
    /// What the operating system or the claim said.
    pub detail: String,
}

fn refuse(status: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal {
        status,
        detail: detail.into(),
    }
}

/// The roots files are read from and the size no file may pass.
#[derive(Debug, Clone, Default)]
pub struct KeyedRoots {
    landing: Option<PathBuf>,
    source: Option<PathBuf>,
    store: Option<PathBuf>,
    max_bytes: u64,
}

/// `path` canonical, an existing directory; the error names the root `name`.
fn canonical_root(name: &str, path: &Path) -> Result<PathBuf, String> {
    canonical_dir(path).map_err(|e| match e {
        CanonicalDirError::Io(e) => {
            format!("the {name} root {} is not usable: {e}", path.display())
        }
        CanonicalDirError::NotADirectory => {
            format!("the {name} root {} is not a directory", path.display())
        }
    })
}

impl KeyedRoots {
    /// Both roots canonical, each an existing directory when given; `max_bytes` is the largest
    /// file read (the message limit a bytes request is held to).
    ///
    /// # Errors
    ///
    /// The text naming the root that is not a usable directory.
    pub fn new(
        landing: Option<&Path>,
        source: Option<&Path>,
        max_bytes: u64,
    ) -> Result<Self, String> {
        let root =
            |name: &str, path: Option<&Path>| path.map(|p| canonical_root(name, p)).transpose();
        Ok(Self {
            landing: root("landing", landing)?,
            source: root("source", source)?,
            store: None,
            max_bytes,
        })
    }

    /// The same roots, reading kept originals under `store` (the local directory of
    /// `OP_STORAGE_URL`; `None`: an original's key is read from the engine's bucket store, and
    /// refused as `root_not_configured` when it has none, see [`KeyedRoots::check`]).
    ///
    /// # Errors
    ///
    /// The text naming the store directory when it is not a usable directory.
    pub fn with_store_root(mut self, store: Option<&Path>) -> Result<Self, String> {
        self.store = store.map(|p| canonical_root("store", p)).transpose()?;
        Ok(self)
    }

    /// No root: every keyed request is refused.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    fn dir(&self, root: Root) -> Option<&Path> {
        match root {
            Root::Landing => self.landing.as_deref(),
            Root::Source => self.source.as_deref(),
            Root::Projects => self.store.as_deref(),
            _ => None,
        }
    }

    /// The bucket `file` is read from, when it is read from one: a kept original's key (never a
    /// video still or a poster, which a bucket store does not serve), no local
    /// store directory, and a store that has a bucket (`OP_STORAGE_URL=s3://...`). `store` is the
    /// engine's store (`None` when `OP_STORAGE_URL` is unset).
    #[must_use]
    pub fn bucket_store<'a>(
        &self,
        file: &FileRef,
        store: Option<&'a Durable>,
    ) -> Option<&'a Durable> {
        store.filter(|durable| {
            matches!(file.root(), Root::Projects)
                && check_original(file.key()).is_ok()
                && self.store.is_none()
                && durable.bucket().is_some()
        })
    }

    /// Whether this engine reads files under the key's root. Needs no disk.
    ///
    /// # Errors
    ///
    /// `root_not_configured`, naming the root and the setting that would configure it.
    pub fn check(&self, file: &FileRef, store: Option<&Durable>) -> Result<(), RequestError> {
        if self.dir(file.root()).is_some() || self.bucket_store(file, store).is_some() {
            return Ok(());
        }
        if file.root() == Root::Projects && check_original(file.key()).is_err() {
            return Err(RequestError(format!(
                "root_not_configured: {} (a kept video still or poster is read from a local store directory only: OP_STORAGE_URL must be a file:// URL)",
                repr_str(file.root().as_str()),
            )));
        }
        let setting = match file.root() {
            Root::Landing => "OP_FRAME_ENGINE_LANDING_ROOT",
            Root::Projects => "OP_STORAGE_URL",
            _ => "OP_FRAME_ENGINE_SOURCE_ROOT",
        };
        Err(RequestError(format!(
            "root_not_configured: {} (this engine reads no {} files: {setting} is not set)",
            repr_str(file.root().as_str()),
            file.root().as_str(),
        )))
    }

    /// The bytes of the file `file` names, checked against its claim. Blocking: the caller runs
    /// it on the finish pool.
    ///
    /// # Errors
    ///
    /// [`Refusal`]: `too_large` when the claimed size passes the limit (nothing is opened),
    /// `missing` when no file has the key, `changed` when the size or the sampled hash is not the
    /// claim's (a size that differs is seen before the file is read), `unreadable` for a key
    /// that resolves outside its root, a file that is no regular file and any other read error.
    pub fn read(&self, file: &FileRef) -> Result<Bytes, Refusal> {
        self.within_limit(file)?;
        let Some(dir) = self.dir(file.root()) else {
            return Err(refuse("unreadable", "no root is configured"));
        };
        let path = match file.root() {
            Root::Projects => stored_source_path(dir, file.key()),
            _ => resolve_under(dir, file.key()),
        }
        .map_err(|e| resolve_refusal(&e))?;
        read_checked(&path, file)
    }

    /// The bytes of the kept original `file` names, fetched from the bucket `durable` with one
    /// `GET` into one buffer (no disk, no cache), checked against its claim. Async: it runs on
    /// the network runtime and never on the finish pool.
    ///
    /// # Errors
    ///
    /// [`Refusal`]: `too_large` when the claimed size passes the limit (the store is not asked)
    /// or the stored object does, `missing` when there is no such object, `changed` when the
    /// object's size or sampled hash is not the claim's, `unreadable` for any store error.
    pub async fn read_stored(&self, durable: &Durable, file: &FileRef) -> Result<Bytes, Refusal> {
        self.within_limit(file)?;
        let bytes = originals::read(durable, file.key(), self.max_bytes)
            .await
            .map_err(|e| stored_refusal(&e, file.key()))?;
        file.check(&bytes)
            .map_err(|e| refuse("changed", e.to_string()))?;
        Ok(bytes)
    }

    /// `too_large` when the claimed size passes the limit, before anything is opened or asked.
    fn within_limit(&self, file: &FileRef) -> Result<(), Refusal> {
        let size = file.claim().size;
        if size > self.max_bytes {
            return Err(refuse(
                "too_large",
                format!(
                    "the claim is {size} bytes, the limit is {} bytes",
                    self.max_bytes
                ),
            ));
        }
        Ok(())
    }
}

/// The status of a stored original that could not be read. `originals::read` refuses a key that is
/// not an original's (`FileRef` has already ruled that out) and an object over the limit it was
/// given, which is the `Refused` seen here. The detail is logged, so `key` is taken out of it.
fn stored_refusal(e: &StorageError, key: &str) -> Refusal {
    let status = match e {
        StorageError::NotFound { .. } => "missing",
        StorageError::SizeMismatch { .. } => "changed",
        StorageError::Refused { .. } => "too_large",
        _ => "unreadable",
    };
    refuse(status, e.to_string().replace(key, "KEY"))
}

fn open_nonblocking(path: &Path) -> io::Result<File> {
    let flags = i32::try_from(OFlags::NONBLOCK.bits())
        .map_err(|_| io::Error::other("O_NONBLOCK does not fit an i32"))?;
    OpenOptions::new().read(true).custom_flags(flags).open(path)
}

/// The status of a key that leads to no file. The detail is logged, so it leaves the key out.
fn resolve_refusal(e: &KeyError) -> Refusal {
    match e {
        KeyError::Unresolvable { source, .. } => match source.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => {
                refuse("missing", source.to_string())
            }
            _ => refuse("unreadable", source.to_string()),
        },
        KeyError::OutsideRoot { .. } => refuse("unreadable", "the key leads outside its root"),
        _ => refuse("unreadable", "the key names no file a photo is read from"),
    }
}

fn io_refusal(e: &io::Error) -> Refusal {
    match e.kind() {
        io::ErrorKind::NotFound => refuse("missing", e.to_string()),
        _ => refuse("unreadable", e.to_string()),
    }
}

/// Opens `path` with `O_NONBLOCK`, so that opening a named pipe returns at once instead of
/// waiting for a writer (fifo(7), open(2)); the flag has no effect on a regular file. The type is
/// then checked on the open descriptor, which leaves no gap between the check and the open.
/// Compares the size of the open file with the claim before reading it, reads it
/// into one buffer (a byte more than claimed, to see a file that grew) and checks the claim.
fn read_checked(path: &Path, file: &FileRef) -> Result<Bytes, Refusal> {
    let claim = file.claim();
    let open = open_nonblocking(path).map_err(|e| io_refusal(&e))?;
    let meta = open.metadata().map_err(|e| io_refusal(&e))?;
    if !meta.is_file() {
        return Err(refuse("unreadable", "the key does not name a regular file"));
    }
    if meta.len() != claim.size {
        return Err(refuse(
            "changed",
            format!("the file has {} bytes", meta.len()),
        ));
    }
    let wanted = usize::try_from(claim.size).map_err(|_| refuse("too_large", "past usize"))?;
    let mut buffer = Vec::with_capacity(wanted.saturating_add(1));
    open.take(claim.size.saturating_add(1))
        .read_to_end(&mut buffer)
        .map_err(|e| io_refusal(&e))?;
    file.check(&buffer)
        .map_err(|e| refuse("changed", e.to_string()))?;
    Ok(Bytes::from(buffer))
}

#[cfg(test)]
mod tests;
