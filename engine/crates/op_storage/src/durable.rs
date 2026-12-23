//! The durable object store and the mover (plan 18 sections 2.2 and 4.2 step 4).
//!
//! One interface, `object_store` 0.14.2, for a local directory and for S3: the same code runs on
//! both, and the same tests run on `InMemory`, a temporary directory and (owed to the sweep) an
//! S3-compatible server. <https://docs.rs/object_store/0.14.2/object_store/>
//!
//! S3 is built from the crate's `aws-base`, `reqwest` and `ring` features, not its `aws` feature:
//! `aws` pulls `aws-lc-rs` and with it `aws-lc-sys`, whose OpenSSL licence is not on
//! `engine/deny.toml`'s allow list. TLS is rustls with the ring provider (reqwest's
//! `rustls-no-provider` feature, which verifies against the platform's root certificates), so no
//! system OpenSSL is linked. The provider is installed once per process by
//! [`op_config::install_tls_provider`], which `op_db` uses too.

use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use object_store::aws::{AmazonS3Builder, Checksum, S3ConditionalPut, S3CopyIfNotExists};
use object_store::local::LocalFileSystem;
use object_store::{
    ClientOptions, ObjectStore, ObjectStoreExt, PutMode, PutPayload, WriteMultipart,
    path::Path as StorePath,
};
use op_config::Env;
use tokio::io::AsyncReadExt;

use crate::derived::{CACHE_MAX_AGE_KEY, CACHE_MAX_BYTES_KEY, CACHE_ROOT_KEY};
use crate::error::StorageError;
use crate::keys::StorageKey;
use crate::landing::LandedPhoto;
use crate::local::LocalRoots;

/// The setting naming the durable store: `file:///absolute/dir` or `s3://bucket`.
pub const STORAGE_URL_KEY: &str = "OP_STORAGE_URL";
/// The setting naming an S3-compatible server (empty or unset: Amazon S3).
pub const S3_ENDPOINT_KEY: &str = "OP_STORAGE_S3_ENDPOINT";
/// The setting that allows plain HTTP to that server (a local test server).
pub const S3_ALLOW_HTTP_KEY: &str = "OP_STORAGE_S3_ALLOW_HTTP";
/// The setting naming the S3 region (empty or unset: `AWS_REGION`, `AWS_DEFAULT_REGION`, else
/// `us-east-1`, the crate's default).
pub const S3_REGION_KEY: &str = "OP_STORAGE_S3_REGION";
/// The setting naming a file (mode 600) whose trimmed text is the S3 access key id.
pub const S3_ACCESS_KEY_ID_FILE_KEY: &str = "OP_STORAGE_S3_ACCESS_KEY_ID_FILE";
/// The setting naming a file (mode 600) whose trimmed text is the S3 secret access key.
pub const S3_SECRET_ACCESS_KEY_FILE_KEY: &str = "OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE";

/// Every setting `Durable::from_settings` and `Derived::from_settings` read; a caller that builds
/// their `Env` from a larger one copies exactly these.
pub const SETTINGS_KEYS: &[&str] = &[
    STORAGE_URL_KEY,
    S3_ENDPOINT_KEY,
    S3_ALLOW_HTTP_KEY,
    S3_REGION_KEY,
    S3_ACCESS_KEY_ID_FILE_KEY,
    S3_SECRET_ACCESS_KEY_FILE_KEY,
    CACHE_ROOT_KEY,
    CACHE_MAX_BYTES_KEY,
    CACHE_MAX_AGE_KEY,
];

/// How long an S3 transfer may stay idle (no byte received) before it fails.
const S3_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Up to this size a photo is written with one `put_opts(PutMode::Create)`.
const SINGLE_PUT_MAX: u64 = 8 * 1024 * 1024;
/// Part size of a multipart upload (S3 wants at least 5 MiB per part but the last).
const MULTIPART_CHUNK: usize = 8 * 1024 * 1024;
/// Parts in flight per upload, so one upload holds at most `MULTIPART_CHUNK` times this in memory.
const MULTIPART_PARTS_IN_FLIGHT: usize = 4;
/// Bytes read from the landing file per read while streaming a multipart upload.
const READ_BLOCK: usize = 1024 * 1024;

/// Where the landing zone is relative to the store, which decides how a photo is moved in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// A local directory whose `landing/` folder is the landing root: the move is a link inside
    /// one store on one file system, no copy.
    LocalWithLanding,
    /// Any other store (a local directory elsewhere, S3): the photo is streamed from its file.
    Streamed,
}

/// A durable object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DurableObject {
    /// The content key of the original.
    pub key: StorageKey,
    /// Its size, as the store reports it.
    pub size: u64,
    /// `true` when this call wrote it, `false` when the same bytes were already there.
    pub created: bool,
}

/// The durable object store.
#[derive(Debug, Clone)]
pub struct Durable {
    store: Arc<dyn ObjectStore>,
    backend: Backend,
    remote: bool,
    local_root: Option<PathBuf>,
    bucket: Option<String>,
    former: Option<Former>,
}

/// The local folder that was the store before it moved into a bucket. Nothing reads or writes it;
/// what is erased from the bucket is erased there too, so the folder keeps no erased photo.
#[derive(Debug, Clone)]
struct Former {
    store: Arc<dyn ObjectStore>,
    root: PathBuf,
}

/// The folder a bucket store moved from. A local store's landing folder is inside it
/// (`<store>/landing`) and stays there after the move, so the store was the landing folder's
/// parent when that still holds `projects/`.
fn former_root(roots: &LocalRoots) -> Option<PathBuf> {
    if roots.landing.file_name()? != "landing" {
        return None;
    }
    let root = roots.landing.parent()?;
    root.join("projects").is_dir().then(|| root.to_path_buf())
}

enum Outcome {
    Created,
    AlreadyThere,
}

impl Durable {
    /// Build the store named by `OP_STORAGE_URL`: `file:///dir` (the directory must exist) or
    /// `s3://bucket`. For S3 the endpoint, plain-HTTP switch and region come from
    /// `OP_STORAGE_S3_ENDPOINT`, `OP_STORAGE_S3_ALLOW_HTTP` and `OP_STORAGE_S3_REGION`, and the
    /// credentials from the two files `OP_STORAGE_S3_ACCESS_KEY_ID_FILE` and
    /// `OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE` (the trimmed text of each). With no key files the
    /// standard `AWS_*` variables and credential chain apply (`AmazonS3Builder::from_env`), as
    /// does their region when the region setting is blank; none is logged. Uploads carry a
    /// SHA-256 checksum and `PutMode::Create` uses S3's conditional put (`If-None-Match`).
    ///
    /// # Errors
    ///
    /// [`StorageError::Setting`] for a missing or unparsable setting, [`StorageError::Config`]
    /// for a URL that is neither form, for one key file without the other, or for a key file that
    /// cannot be read (naming the setting, never the key), [`StorageError::Store`] when the store
    /// cannot be built.
    pub fn from_settings(env: &Env, roots: &LocalRoots) -> Result<Self, StorageError> {
        let url: String = env
            .require(STORAGE_URL_KEY)
            .map_err(StorageError::Setting)?;
        if let Some(root) = local_store_dir(&url)? {
            return Self::local(root, roots);
        }
        let durable = Self::s3(env, url.strip_prefix("s3://").unwrap_or_default())?;
        match former_root(roots) {
            Some(root) => durable.with_former(root),
            None => Ok(durable),
        }
    }

    /// This store, moved here from the local folder `root`: the erase calls remove from both.
    ///
    /// # Errors
    ///
    /// [`StorageError::Config`] when `root` cannot be opened as a store.
    pub fn with_former(mut self, root: PathBuf) -> Result<Self, StorageError> {
        let store = LocalFileSystem::new_with_prefix(&root).map_err(|e| config(&e.to_string()))?;
        self.former = Some(Former {
            store: Arc::new(store),
            root,
        });
        Ok(self)
    }

    /// The folder this store moved from ([`Durable::with_former`]), `None` for a store that did
    /// not move.
    #[must_use]
    pub fn former_root(&self) -> Option<&FsPath> {
        self.former.as_ref().map(|f| f.root.as_path())
    }

    pub(crate) fn former_store(&self) -> Option<&Arc<dyn ObjectStore>> {
        self.former.as_ref().map(|f| &f.store)
    }

    fn local(root: PathBuf, roots: &LocalRoots) -> Result<Self, StorageError> {
        let store = LocalFileSystem::new_with_prefix(&root)
            .map_err(|e| config(&e.to_string()))?
            .with_fsync(true);
        let backend = if root.join("landing") == roots.landing {
            Backend::LocalWithLanding
        } else {
            Backend::Streamed
        };
        let mut durable = Self::from_store(Arc::new(store), backend, false);
        durable.local_root = Some(root);
        Ok(durable)
    }

    fn s3(env: &Env, bucket: &str) -> Result<Self, StorageError> {
        if bucket.is_empty() || bucket.contains('/') {
            return Err(config("expected s3://bucket with no path"));
        }
        let builder = configure_s3(AmazonS3Builder::from_env(), env, bucket)?;
        op_config::install_tls_provider();
        let store = builder.build().map_err(|e| config(&e.to_string()))?;
        Ok(Self::from_store_named(
            Arc::new(store),
            Backend::Streamed,
            true,
            Some(bucket.to_owned()),
        ))
    }

    /// Wrap a store that is already built (tests, and callers that build their own). `remote` says
    /// whether it is a network store, which decides whether derived files get a local cache. The
    /// wrapped store has no local directory ([`Durable::local_root`] answers `None`) and no
    /// bucket name ([`Durable::bucket`] answers `None`); [`Durable::from_store_named`] gives one.
    #[must_use]
    pub fn from_store(store: Arc<dyn ObjectStore>, backend: Backend, remote: bool) -> Self {
        Self::from_store_named(store, backend, remote, None)
    }

    /// [`Durable::from_store`] for a store that knows its bucket's name: the one constructor that
    /// carries it.
    #[must_use]
    pub fn from_store_named(
        store: Arc<dyn ObjectStore>,
        backend: Backend,
        remote: bool,
        bucket: Option<String>,
    ) -> Self {
        Self {
            store,
            backend,
            remote,
            local_root: None,
            bucket,
            former: None,
        }
    }

    /// The bucket this store writes to (`s3://<bucket>`), `None` for a local store.
    #[must_use]
    pub fn bucket(&self) -> Option<&str> {
        self.bucket.as_deref()
    }

    /// The canonical directory of a store built from a `file://` URL, `None` for any other store.
    /// A kept original's file is found under it with [`crate::local::original_path`].
    #[must_use]
    pub fn local_root(&self) -> Option<&FsPath> {
        self.local_root.as_deref()
    }

    /// How a landed photo is moved into this store.
    #[must_use]
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// The store, for the derived, erase and reconcile modules.
    #[must_use]
    pub fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// Whether the store is a network store.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        self.remote
    }

    /// Whether an object exists under `key`.
    ///
    /// # Errors
    ///
    /// [`StorageError::Store`] when the store fails for a reason other than "not found".
    pub async fn exists(&self, key: &StorageKey) -> Result<bool, StorageError> {
        match self.store.head(key.as_path()).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(e) => Err(StorageError::store("head", key, e)),
        }
    }

    /// Store a landed photo under its content key `projects/<id>/originals/<xx>/<sha256>` and
    /// return only when the object exists in the store with the right size, so the record can say
    /// "stored" afterwards and never before.
    ///
    /// Nothing is ever overwritten. A photo up to 8 MiB is written with `put_opts` and
    /// `PutMode::Create`; a bigger one is streamed in 8 MiB parts with `put_multipart_opts`, after
    /// a `head` that stops the upload when the content is already there. A multipart upload cannot
    /// be create-only, so on S3 two writers of the same content may both upload: that is harmless
    /// because the key is the content hash (equal bytes), and the size check after the upload and
    /// the SHA-256 checksum S3 verifies on upload are the guards. If the content is already
    /// there, its size is checked and `created` is `false`; the caller removes its own landing
    /// file either way. Equal size is taken as equal bytes because the key is the SHA-256 the
    /// landing file was hashed with.
    ///
    /// On a local store whose `landing/` folder is the landing root ([`Backend::LocalWithLanding`])
    /// the photo is not copied: `rename_if_not_exists` hard-links it to its content key and
    /// removes the landing name, so the inode is kept. The landing file's data is `fsync`ed first
    /// (the store assumes a source object is already durable), and the store, built with
    /// `with_fsync(true)`, `fsync`s the destination's directory after the link, the directories
    /// it had to create, and the source's directory after the removal. The `fsync(2)` man page
    /// is why: "calling `fsync()` does not necessarily ensure that the entry in the directory
    /// containing the file has also reached disk. For that an explicit `fsync()` on a file
    /// descriptor for the directory is also needed" (<https://man7.org/linux/man-pages/man2/fsync.2.html>).
    ///
    /// Guaranteed when this returns `Ok` on a local store: the object's bytes and its directory
    /// entry have been handed to stable storage with `fsync`, so it survives a crash or a power
    /// loss as far as the file system and the device honour `fsync`. On S3 it is the service's
    /// own durability: the object was acknowledged and `head` reports its size.
    ///
    /// # Errors
    ///
    /// [`StorageError::SizeMismatch`] when the stored object, or the landing file, does not have
    /// `photo.size` bytes; [`StorageError::Io`] when the landing file cannot be read or synced;
    /// [`StorageError::Store`] when the store fails.
    pub async fn make_durable(&self, photo: &LandedPhoto) -> Result<DurableObject, StorageError> {
        let key = StorageKey::original(photo.project, &photo.sha256);
        let outcome = match self.backend {
            Backend::LocalWithLanding => self.link_into_store(photo, &key).await?,
            Backend::Streamed => self.put_from_file(photo, &key).await?,
        };
        let stored = self
            .store
            .head(key.as_path())
            .await
            .map_err(|e| StorageError::store("head", &key, e))?;
        if stored.size != photo.size {
            return Err(StorageError::SizeMismatch {
                key: key.to_string(),
                expected: photo.size,
                found: stored.size,
            });
        }
        Ok(DurableObject {
            key,
            size: stored.size,
            created: matches!(outcome, Outcome::Created),
        })
    }

    async fn link_into_store(
        &self,
        photo: &LandedPhoto,
        key: &StorageKey,
    ) -> Result<Outcome, StorageError> {
        sync_file(&photo.path).await?;
        match self
            .store
            .rename_if_not_exists(photo.key.as_path(), key.as_path())
            .await
        {
            Ok(()) => Ok(Outcome::Created),
            Err(object_store::Error::AlreadyExists { .. }) => Ok(Outcome::AlreadyThere),
            Err(e) => Err(StorageError::store("link", key, e)),
        }
    }

    async fn put_from_file(
        &self,
        photo: &LandedPhoto,
        key: &StorageKey,
    ) -> Result<Outcome, StorageError> {
        if photo.size <= SINGLE_PUT_MAX {
            let bytes = tokio::fs::read(&photo.path)
                .await
                .map_err(|e| StorageError::io("read", &photo.path, e))?;
            if bytes.len() as u64 != photo.size {
                return Err(StorageError::SizeMismatch {
                    key: photo.key.to_string(),
                    expected: photo.size,
                    found: bytes.len() as u64,
                });
            }
            let put = self
                .store
                .put_opts(
                    key.as_path(),
                    PutPayload::from(bytes),
                    PutMode::Create.into(),
                )
                .await;
            return match put {
                Ok(_) => Ok(Outcome::Created),
                Err(object_store::Error::AlreadyExists { .. }) => Ok(Outcome::AlreadyThere),
                Err(e) => Err(StorageError::store("put", key, e)),
            };
        }
        if self.exists(key).await? {
            return Ok(Outcome::AlreadyThere);
        }
        self.upload_multipart(&photo.path, key.as_path())
            .await
            .map_err(|e| StorageError::store("multipart put", key, e))?;
        Ok(Outcome::Created)
    }

    async fn upload_multipart(
        &self,
        path: &FsPath,
        location: &StorePath,
    ) -> Result<(), object_store::Error> {
        let generic = |e: std::io::Error| object_store::Error::Generic {
            store: "landing file",
            source: Box::new(e),
        };
        let mut file = tokio::fs::File::open(path).await.map_err(generic)?;
        let upload = self
            .store
            .put_multipart_opts(location, object_store::PutMultipartOptions::default())
            .await?;
        let mut writer = WriteMultipart::new_with_chunk_size(upload, MULTIPART_CHUNK);
        let mut block = vec![0_u8; READ_BLOCK];
        loop {
            let n = match file.read(&mut block).await {
                Ok(n) => n,
                Err(e) => {
                    let _ = writer.abort().await;
                    return Err(generic(e));
                }
            };
            if n == 0 {
                break;
            }
            writer.write(&block[..n]);
            if let Err(e) = writer.wait_for_capacity(MULTIPART_PARTS_IN_FLIGHT).await {
                let _ = writer.abort().await;
                return Err(e);
            }
        }
        writer.finish().await.map(|_| ())
    }
}

/// The canonical directory of the store `url` names: `Some` for `file:///absolute/dir` (the
/// directory must exist), `None` for `s3://bucket`. [`Durable::from_settings`] reads the URL
/// through this one parser.
///
/// # Errors
///
/// [`StorageError::Config`] (naming `OP_STORAGE_URL`) for a URL that is neither form, a
/// `file://` path that is not absolute, or a directory that cannot be used.
pub fn local_store_dir(url: &str) -> Result<Option<PathBuf>, StorageError> {
    if let Some(dir) = url.strip_prefix("file://") {
        if !dir.starts_with('/') {
            return Err(config("a file:// URL needs an absolute path"));
        }
        std::fs::canonicalize(dir)
            .map(Some)
            .map_err(|e| config(&format!("{dir} is not usable: {e}")))
    } else if url.starts_with("s3://") {
        Ok(None)
    } else {
        Err(config("expected file:///absolute/dir or s3://bucket"))
    }
}

/// The S3 builder the settings describe, on top of `builder` (the process's `AWS_*` variables in
/// production, a blank builder in tests).
fn configure_s3(
    builder: AmazonS3Builder,
    env: &Env,
    bucket: &str,
) -> Result<AmazonS3Builder, StorageError> {
    let endpoint: String = env
        .get(S3_ENDPOINT_KEY, String::new())
        .map_err(StorageError::Setting)?;
    let allow_http: bool = env
        .get(S3_ALLOW_HTTP_KEY, false)
        .map_err(StorageError::Setting)?;
    let region: String = env
        .get(S3_REGION_KEY, String::new())
        .map_err(StorageError::Setting)?;
    // `with_client_options` replaces every client option, so it comes before `with_allow_http`.
    let mut builder = builder
        .with_bucket_name(bucket)
        .with_checksum_algorithm(Checksum::SHA256)
        .with_conditional_put(S3ConditionalPut::ETagMatch)
        // A combine's copy of another project's original must never overwrite: object_store has no
        // S3 default for it, and `Multipart` (one copied part, completed with `If-None-Match`) is the
        // documented mode for Amazon S3 (object_store 0.14.2 `S3CopyIfNotExists::Multipart`).
        .with_copy_if_not_exists(S3CopyIfNotExists::Multipart)
        .with_client_options(client_options())
        .with_allow_http(allow_http);
    if !endpoint.is_empty() {
        builder = builder.with_endpoint(endpoint);
    }
    if !region.is_empty() {
        builder = builder.with_region(region);
    }
    Ok(match s3_credentials(env)? {
        Some((id, secret)) => builder
            .with_access_key_id(id)
            .with_secret_access_key(secret),
        None => builder,
    })
}

/// No whole-request timeout and a read timeout instead. The crate's default whole-request timeout
/// (30 s) includes the body, so a 256 MiB original (`OP_S3_MAX_OBJECT_MB`) would need 70 Mbit/s;
/// the read timeout is the idle time between bytes, so a stalled transfer still fails after
/// [`S3_READ_TIMEOUT`]. The connect timeout (5 s) and the retries keep their defaults.
/// <https://docs.rs/object_store/0.14.2/object_store/struct.ClientOptions.html>
fn client_options() -> ClientOptions {
    ClientOptions::new()
        .with_timeout_disabled()
        .with_read_timeout(S3_READ_TIMEOUT)
}

/// The key pair from the two secret files, `None` when neither names a key (both settings unset,
/// blank, or naming empty files): the standard `AWS_*` chain then applies (an instance role).
fn s3_credentials(env: &Env) -> Result<Option<(String, String)>, StorageError> {
    let id = read_secret_file(env, S3_ACCESS_KEY_ID_FILE_KEY)?;
    let secret = read_secret_file(env, S3_SECRET_ACCESS_KEY_FILE_KEY)?;
    match (id, secret) {
        (Some(id), Some(secret)) => Ok(Some((id, secret))),
        (None, None) => Ok(None),
        (Some(_), None) => Err(half_a_key_pair(
            S3_SECRET_ACCESS_KEY_FILE_KEY,
            S3_ACCESS_KEY_ID_FILE_KEY,
        )),
        (None, Some(_)) => Err(half_a_key_pair(
            S3_ACCESS_KEY_ID_FILE_KEY,
            S3_SECRET_ACCESS_KEY_FILE_KEY,
        )),
    }
}

fn half_a_key_pair(missing: &'static str, given: &str) -> StorageError {
    config_for(
        missing,
        &format!("names no key, but {given} does: set both files or neither"),
    )
}

/// The trimmed text of the file `key` names, `None` when the setting is unset or blank or the
/// file is empty. Never logged; an error names the setting and the kind of failure, not the text.
fn read_secret_file(env: &Env, key: &'static str) -> Result<Option<String>, StorageError> {
    let path: String = env.get(key, String::new()).map_err(StorageError::Setting)?;
    if path.is_empty() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| config_for(key, &format!("cannot be read ({})", e.kind())))?;
    let text = text.trim();
    Ok((!text.is_empty()).then(|| text.to_owned()))
}

async fn sync_file(path: &FsPath) -> Result<(), StorageError> {
    let file = tokio::fs::File::open(path)
        .await
        .map_err(|e| StorageError::io("open", path, e))?;
    file.sync_all()
        .await
        .map_err(|e| StorageError::io("fsync", path, e))
}

fn config(reason: &str) -> StorageError {
    config_for(STORAGE_URL_KEY, reason)
}

fn config_for(key: &'static str, reason: &str) -> StorageError {
    StorageError::Config {
        key,
        reason: reason.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use object_store::ClientConfigKey;
    use object_store::aws::AmazonS3ConfigKey;
    use tempfile::TempDir;

    use super::*;

    const ID: &str = "AKIATESTKEYID";
    const SECRET: &str = "s3cr3t-value-never-shown";

    fn secret_file(dir: &TempDir, name: &str, text: &str) -> String {
        let path = dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        path.display().to_string()
    }

    fn build(pairs: &[(&str, &str)]) -> Result<AmazonS3Builder, StorageError> {
        let env = Env::from_pairs(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned())),
        );
        configure_s3(AmazonS3Builder::new(), &env, "photos")
    }

    fn credentials(b: &AmazonS3Builder) -> (Option<String>, Option<String>) {
        (
            b.get_config_value(&AmazonS3ConfigKey::AccessKeyId),
            b.get_config_value(&AmazonS3ConfigKey::SecretAccessKey),
        )
    }

    #[test]
    fn a_bucket_copies_without_overwriting_through_a_conditional_multipart_completion() {
        let b = build(&[]).unwrap();
        assert_eq!(
            b.get_config_value(&AmazonS3ConfigKey::CopyIfNotExists),
            Some(S3CopyIfNotExists::Multipart.to_string())
        );
    }

    #[test]
    fn two_key_files_give_the_builder_its_keys_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        let id = secret_file(&dir, "id", &format!("{ID}\n"));
        let secret = secret_file(&dir, "secret", &format!("  {SECRET}\r\n"));
        let b = build(&[
            (S3_ACCESS_KEY_ID_FILE_KEY, &id),
            (S3_SECRET_ACCESS_KEY_FILE_KEY, &secret),
        ])
        .unwrap();
        assert_eq!(
            credentials(&b),
            (Some(ID.to_owned()), Some(SECRET.to_owned()))
        );
    }

    #[test]
    fn no_key_files_keep_the_standard_chain_whether_unset_blank_or_empty() {
        assert_eq!(credentials(&build(&[]).unwrap()), (None, None));
        let blank = build(&[
            (S3_ACCESS_KEY_ID_FILE_KEY, ""),
            (S3_SECRET_ACCESS_KEY_FILE_KEY, ""),
        ]);
        assert_eq!(credentials(&blank.unwrap()), (None, None));
        let dir = tempfile::tempdir().unwrap();
        let id = secret_file(&dir, "id", "\n");
        let secret = secret_file(&dir, "secret", "");
        let b = build(&[
            (S3_ACCESS_KEY_ID_FILE_KEY, &id),
            (S3_SECRET_ACCESS_KEY_FILE_KEY, &secret),
        ])
        .unwrap();
        assert_eq!(credentials(&b), (None, None));
    }

    #[test]
    fn one_key_without_the_other_is_refused_naming_the_setting_never_the_value() {
        let dir = tempfile::tempdir().unwrap();
        let id = secret_file(&dir, "id", ID);
        let empty = secret_file(&dir, "empty", "");
        for pairs in [
            vec![
                (S3_ACCESS_KEY_ID_FILE_KEY, id.as_str()),
                (S3_SECRET_ACCESS_KEY_FILE_KEY, empty.as_str()),
            ],
            vec![(S3_ACCESS_KEY_ID_FILE_KEY, id.as_str())],
        ] {
            let err = build(&pairs).unwrap_err().to_string();
            assert!(err.contains(S3_SECRET_ACCESS_KEY_FILE_KEY), "{err}");
            assert!(!err.contains(ID), "{err}");
        }
        let err = build(&[(S3_SECRET_ACCESS_KEY_FILE_KEY, &id)])
            .unwrap_err()
            .to_string();
        assert!(err.contains(S3_ACCESS_KEY_ID_FILE_KEY), "{err}");
    }

    #[test]
    fn an_unreadable_key_file_is_refused_naming_the_setting() {
        let dir = tempfile::tempdir().unwrap();
        let secret = secret_file(&dir, "secret", SECRET);
        let missing = dir.path().join("absent").display().to_string();
        let err = build(&[
            (S3_ACCESS_KEY_ID_FILE_KEY, &missing),
            (S3_SECRET_ACCESS_KEY_FILE_KEY, &secret),
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains(S3_ACCESS_KEY_ID_FILE_KEY), "{err}");
        assert!(!err.contains(SECRET), "{err}");
    }

    #[test]
    fn the_region_comes_from_its_setting_and_a_blank_one_keeps_the_default() {
        let region = |v: &str| {
            build(&[(S3_REGION_KEY, v)])
                .unwrap()
                .get_config_value(&AmazonS3ConfigKey::Region)
        };
        assert_eq!(region("eu-west-3").as_deref(), Some("eu-west-3"));
        assert_eq!(region(""), None);
    }

    #[test]
    fn the_client_has_no_whole_request_timeout_but_a_read_timeout() {
        let b = build(&[(S3_ALLOW_HTTP_KEY, "true")]).unwrap();
        let get = |k| b.get_config_value(&AmazonS3ConfigKey::Client(k));
        assert_eq!(get(ClientConfigKey::Timeout), None);
        assert!(
            get(ClientConfigKey::ReadTimeout).is_some_and(|v| v.contains("30")),
            "{:?}",
            get(ClientConfigKey::ReadTimeout)
        );
        assert_eq!(get(ClientConfigKey::AllowHttp).as_deref(), Some("true"));
    }
}
