//! The phone core's foreign-function layer: the UniFFI interface Swift (and, in chapter 17,
//! Kotlin) calls. The logic is in `op_phone_core`; this crate only turns it into objects, records
//! and errors a shell can use, and holds no unsafe code of its own.
//!
//! Documentation read for it (UniFFI 0.33.0):
//! * proc-macro objects, constructors and records: <https://mozilla.github.io/uniffi-rs/latest/proc_macro/index.html>;
//! * async functions become Swift `async` and Kotlin `suspend`, and "there's no builtin way to
//!   cancel a future", so every long call takes a [`CancelToken`]:
//!   <https://mozilla.github.io/uniffi-rs/latest/futures.html>;
//! * errors as enums: <https://mozilla.github.io/uniffi-rs/latest/proc_macro/errors.html>;
//! * Swift output, the xcframework's modulemap and `uniffi-bindgen-swift`:
//!   <https://mozilla.github.io/uniffi-rs/latest/swift/uniffi-bindgen-swift.html>.
//!
//! The objects: [`Core`] opens everything and hands out [`SyncEngine`], [`Browse`], [`Backup`], [`Hints`],
//! [`Titles`] and [`Cache`];
//! [`Directory`] makes the calls that come before a library is chosen or after a device is
//! forgotten; [`CancelToken`] stops a call.
#![forbid(unsafe_code)]
#![expect(
    clippy::missing_errors_doc,
    reason = "every exported call fails with the one `PhoneError`, documented on the type; a section per binding would repeat it 25 times in the doc comment a shell's IDE shows"
)]

#[cfg(target_os = "android")]
mod android;
mod browse;
mod browse_records;
mod error;
mod hints;
mod records;

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use op_phone_core::backup::Backup as CoreBackup;
use op_phone_core::cache::{Cache as CoreCache, DEFAULT_ORIGINALS_CAP, Variant};
use op_phone_core::changes::Changes;
use op_phone_core::client::http::HttpTransport;
use op_phone_core::client::library::PhotoCalls;
use op_phone_core::client::{ApiClient, CancelToken as CoreCancel, Credential, Transport};
use op_phone_core::engine::SyncEngine as CoreEngine;
use op_phone_core::hints::Hints as CoreHints;
use op_phone_core::store::assets::AssetKey;
use op_phone_core::store::{Reader, Store, photos};
use op_phone_core::stub::StubTransport;
use op_phone_core::titles::Titles as CoreTitles;
use op_phone_core::wire::{APP_KINDS, DeviceReport, DeviceTokenRequest, PhoneConfig};

pub use browse::{Browse, decode_thumbhash};
pub use browse_records::{
    Album, AlbumPage, AlbumRef, HttpHeader, MediaKind, MediaPart, MediaRequest, MonthCount,
    ObjectCount, OriginalFile, Photo, PhotoFile, PhotoHdr, PhotoHint, PhotoInfo, PhotoMedia,
    PhotoPage, PhotoPerson, Placeholder, StoreChange, StoreObserver, TransferListener,
};
pub use error::PhoneError;
pub use hints::{
    HintFlush, HintKind, HintPayload, HintReading, Hints, LabelScore, TextLine, TitleDraft,
    TitleDraftRefusal, TitleDraftResult, TitleFacts, TitleRequest, Titles,
};
pub use records::{
    AssetDescription, AuthMethod, AuthStatus, BackupStatus, CheckSummary, CoreConfig,
    DescribeSummary, DeviceInfo, DevicePlatform, DeviceStatus, FileHashes, Library, ListSummary,
    LocalResource, PictureKind, ResourceKind, ServerConfig, SettingValue, StubScenario,
    SyncSummary, UploadPlan, UploadResult, UploadRole, VerifySummary,
};

uniffi::setup_scaffolding!();

/// The default picture cache cap until the server's is known: 2 GB.
const DEFAULT_CACHE_CAP: u64 = 2_000_000_000;

/// A handle that stops the calls it was given to. Make one per run; `cancel()` ends the waits of
/// every call that holds it, and a cancelled token stays cancelled.
#[derive(uniffi::Object)]
pub struct CancelToken {
    inner: CoreCancel,
}

#[uniffi::export]
impl CancelToken {
    /// A token that is not cancelled.
    #[uniffi::constructor]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: CoreCancel::new(),
        })
    }

    /// Stop the calls that hold this token.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Whether `cancel()` was called.
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

/// What the objects of one open core share.
struct Shared {
    store: Arc<Mutex<Store>>,
    /// The read-only connection every browse read uses, so a read never waits for the sync engine.
    reader: Arc<Mutex<Reader>>,
    changes: Arc<Changes>,
    /// A photo's detail and the favourite act.
    photos: PhotoCalls,
    client: ApiClient,
    cache: Arc<CoreCache>,
    /// Originals and members the person opened, in a cache of their own with a 1 GB cap.
    originals: Arc<CoreCache>,
    config: Mutex<Option<PhoneConfig>>,
}

impl Shared {
    fn config_held(&self) -> MutexGuard<'_, Option<PhoneConfig>> {
        self.config
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The server's configuration, asked for once and remembered.
    async fn config(&self, cancel: &CoreCancel) -> Result<PhoneConfig, PhoneError> {
        if let Some(held) = self.config_held().clone() {
            return Ok(held);
        }
        let fresh = self.client.config(cancel).await?;
        *self.config_held() = Some(fresh.clone());
        Ok(fresh)
    }
}

/// The core of one device: its store, its server and its picture cache.
#[derive(uniffi::Object)]
pub struct Core {
    shared: Arc<Shared>,
}

fn open_shared(
    data_dir: &str,
    cache_dir: &str,
    cache_cap: Option<u64>,
    client: ApiClient,
) -> Result<Arc<Core>, PhoneError> {
    std::fs::create_dir_all(data_dir).map_err(|e| records::failed(e.to_string()))?;
    let file = Path::new(data_dir).join("phone.sqlite");
    let store = Store::open(&file)?;
    let reader = Store::open_reader(&file)?;
    let cache = Arc::new(CoreCache::open(
        &Path::new(cache_dir).join("pictures"),
        cache_cap.unwrap_or(DEFAULT_CACHE_CAP),
    )?);
    let originals = Arc::new(CoreCache::open_for(
        &Path::new(cache_dir).join("originals"),
        DEFAULT_ORIGINALS_CAP,
        &Variant::ORIGINALS,
    )?);
    let store = Arc::new(Mutex::new(store));
    let reader = Arc::new(Mutex::new(reader));
    let changes = Changes::new();
    let photos = PhotoCalls::new(
        client.clone(),
        Arc::clone(&store),
        Arc::clone(&reader),
        Arc::clone(&changes),
        Arc::clone(&originals),
    );
    Ok(Arc::new(Core {
        shared: Arc::new(Shared {
            store,
            reader,
            changes,
            photos,
            client,
            cache,
            originals,
            config: Mutex::new(None),
        }),
    }))
}

#[uniffi::export(async_runtime = "tokio")]
impl Core {
    /// Open the core against a server.
    #[uniffi::constructor]
    pub fn open(config: CoreConfig) -> Result<Arc<Self>, PhoneError> {
        let transport = HttpTransport::new(&config.server_url).map_err(|e| records::failed(e.0))?;
        let client = ApiClient::new(
            Transport::Http(transport),
            &config.library,
            &config.device_id,
            Credential::new(config.credential),
        );
        open_shared(
            &config.data_dir,
            &config.cache_dir,
            config.cache_cap_bytes,
            client,
        )
    }

    /// Open the core against the stub server, which answers with the contract's examples: the
    /// screens and their tests run with it (`scenario` picks full, empty, refusing or offline).
    #[uniffi::constructor]
    pub fn open_stub(
        data_dir: String,
        cache_dir: String,
        device_id: String,
        scenario: StubScenario,
    ) -> Result<Arc<Self>, PhoneError> {
        let client = ApiClient::new(
            Transport::Stub(Arc::new(StubTransport::new(scenario.into()))),
            "stub",
            &device_id,
            Credential::new(None),
        );
        open_shared(&data_dir, &cache_dir, None, client)
    }

    /// Hold the device key's secret (after the device connect; `None` signs out). The core never
    /// writes it anywhere: the keychain is the shell's.
    pub fn set_credential(&self, secret: Option<String>) {
        self.shared.client.credential().set(secret);
    }

    /// The sync engine.
    pub fn sync_engine(&self) -> Arc<SyncEngine> {
        Arc::new(SyncEngine {
            shared: Arc::clone(&self.shared),
            engine: CoreEngine::new(
                Arc::clone(&self.shared.store),
                self.shared.client.clone(),
                vec![
                    Arc::clone(&self.shared.cache),
                    Arc::clone(&self.shared.originals),
                ],
                Arc::clone(&self.shared.changes),
                APP_KINDS.iter().map(|k| (*k).to_owned()).collect(),
            ),
        })
    }

    /// The library copy as pages, and the change signal.
    pub fn browse(&self) -> Arc<Browse> {
        Browse::new(Arc::clone(&self.shared))
    }

    /// The backup run.
    pub fn backup(&self) -> Arc<Backup> {
        Arc::new(Backup {
            shared: Arc::clone(&self.shared),
            inner: CoreBackup::new(Arc::clone(&self.shared.store), self.shared.client.clone()),
        })
    }

    /// The readings the phone made of its photos, waiting to be sent.
    pub fn hints(&self) -> Arc<Hints> {
        Arc::new(Hints {
            inner: CoreHints::new(Arc::clone(&self.shared.store), self.shared.client.clone()),
        })
    }

    /// The title drafts.
    pub fn titles(&self) -> Arc<Titles> {
        Arc::new(Titles {
            inner: CoreTitles::new(self.shared.client.clone()),
        })
    }

    /// The picture cache.
    pub fn cache(&self) -> Arc<Cache> {
        Arc::new(Cache {
            shared: Arc::clone(&self.shared),
        })
    }

    /// Photos in the phone's copy of the library.
    pub fn photo_count(&self) -> Result<u64, PhoneError> {
        let store = self
            .shared
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(photos::count(store.conn())?)
    }

    /// What the server says about itself (upload address, limits, the served refusal sentences).
    pub async fn server_config(
        &self,
        cancel: Arc<CancelToken>,
    ) -> Result<ServerConfig, PhoneError> {
        Ok(self.shared.config(&cancel.inner).await?.into())
    }

    /// Trade the one-time code of the connect redirect and its verifier for the device key's
    /// secret (RFC 8252 with PKCE, RFC 7636). The shell keeps the secret in the keychain and
    /// passes it back with `set_credential`.
    pub async fn exchange_code(
        &self,
        code: String,
        code_verifier: String,
        cancel: Arc<CancelToken>,
    ) -> Result<String, PhoneError> {
        let key = self
            .shared
            .client
            .exchange_code(
                &DeviceTokenRequest {
                    code,
                    code_verifier,
                },
                &cancel.inner,
            )
            .await?;
        Ok(key.secret)
    }
}

/// The calls of a server that need no library: the sign-in methods, the libraries a person may
/// pick, and forgetting a device. Open one with the server's address alone, before a library is
/// chosen and before any store exists.
#[derive(uniffi::Object)]
pub struct Directory {
    client: ApiClient,
}

#[uniffi::export(async_runtime = "tokio")]
impl Directory {
    /// A directory of the server at `server_url`; `credential` is the device key's secret when
    /// there is one (the libraries and the forgetting need it, the sign-in status does not).
    #[uniffi::constructor]
    pub fn open(server_url: String, credential: Option<String>) -> Result<Arc<Self>, PhoneError> {
        let transport = HttpTransport::new(&server_url).map_err(|e| records::failed(e.0))?;
        Ok(Arc::new(Self {
            client: ApiClient::new(
                Transport::Http(transport),
                "",
                "",
                Credential::new(credential),
            ),
        }))
    }

    /// A directory over the stub server (`scenario` picks full, empty, refusing or offline).
    #[uniffi::constructor]
    pub fn open_stub(scenario: StubScenario) -> Arc<Self> {
        Arc::new(Self {
            client: ApiClient::new(
                Transport::Stub(Arc::new(StubTransport::new(scenario.into()))),
                "",
                "",
                Credential::new(None),
            ),
        })
    }

    /// Hold the device key's secret (`None` signs out); the keychain is the shell's.
    pub fn set_credential(&self, secret: Option<String>) {
        self.client.credential().set(secret);
    }

    /// Whether the server is set up and which sign-in methods it offers.
    pub async fn auth_status(&self, cancel: Arc<CancelToken>) -> Result<AuthStatus, PhoneError> {
        Ok(self.client.auth_status(&cancel.inner).await?.into())
    }

    /// The libraries the person may back up into: owned, writable and openable.
    pub async fn list_libraries(
        &self,
        cancel: Arc<CancelToken>,
    ) -> Result<Vec<Library>, PhoneError> {
        Ok(self
            .client
            .list_libraries(&cancel.inner)
            .await?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Forget this device in `library`: the server drops its row and checkpoints and revokes its
    /// key. Answers the device's last state.
    pub async fn forget_device(
        &self,
        library: String,
        device_id: String,
        cancel: Arc<CancelToken>,
    ) -> Result<DeviceStatus, PhoneError> {
        Ok(self
            .client
            .forget_device(&library, &device_id, &cancel.inner)
            .await?
            .into())
    }
}

/// The sync engine: the feed into the store.
#[derive(uniffi::Object)]
pub struct SyncEngine {
    shared: Arc<Shared>,
    engine: CoreEngine,
}

#[uniffi::export(async_runtime = "tokio")]
impl SyncEngine {
    /// Read the feed to its end, storing and acknowledging page by page; a cut stream resumes
    /// from the last acknowledged line.
    pub async fn sync(&self, cancel: Arc<CancelToken>) -> Result<SyncSummary, PhoneError> {
        Ok(self.engine.sync(&cancel.inner).await?.into())
    }

    /// Forget the synced library and the server's checkpoints for this device; the next `sync`
    /// reads everything again.
    pub async fn reset(&self, cancel: Arc<CancelToken>) -> Result<(), PhoneError> {
        Ok(self.engine.reset(&cancel.inner).await?)
    }

    /// The feed kinds this app asks for, in order.
    pub fn kinds(&self) -> Vec<String> {
        let _ = &self.shared;
        APP_KINDS.iter().map(|k| (*k).to_owned()).collect()
    }
}

/// The backup run: hash, check, upload, verify, describe, report.
#[derive(uniffi::Object)]
pub struct Backup {
    shared: Arc<Shared>,
    inner: CoreBackup,
}

fn key_of(local_ref: String, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref,
        kind: kind.into(),
    }
}

#[uniffi::export(async_runtime = "tokio")]
impl Backup {
    /// Take the list of resources from PhotoKit; new or changed ones wait to be exported.
    pub fn list(&self, resources: Vec<LocalResource>) -> Result<ListSummary, PhoneError> {
        let listed: Vec<_> = resources.into_iter().map(Into::into).collect();
        Ok(self.inner.list(&listed)?.into())
    }

    /// Resources the shell must export to a file so the core can read them, oldest first.
    pub fn to_export(&self, limit: u32) -> Result<Vec<LocalResource>, PhoneError> {
        Ok(self
            .inner
            .to_hash(limit as usize)?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Read an exported file once (SHA-256 and imohash in one pass) and record what it is.
    pub async fn hash(
        &self,
        local_ref: String,
        kind: ResourceKind,
        file_path: String,
    ) -> Result<FileHashes, PhoneError> {
        let hashes = self
            .inner
            .hash(&key_of(local_ref, kind), Path::new(&file_path))
            .await?;
        Ok(FileHashes {
            image_id: hashes.image_id,
            sha256: hashes.sha256,
            size: hashes.size,
        })
    }

    /// Ask the library which hashed resources it holds; absent ones are queued for upload.
    pub async fn check(&self, cancel: Arc<CancelToken>) -> Result<CheckSummary, PhoneError> {
        let config = self.shared.config(&cancel.inner).await?;
        Ok(self.inner.check(&config, &cancel.inner).await?.into())
    }

    /// The uploads that may start at `now` (seconds since the epoch): originals first.
    pub fn due_uploads(&self, now: i64, limit: u32) -> Result<Vec<UploadPlan>, PhoneError> {
        Ok(self
            .inner
            .due(now, limit as usize)?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// The shell's own upload session started sending this resource.
    pub fn upload_started(&self, local_ref: String, kind: ResourceKind) -> Result<(), PhoneError> {
        Ok(self.inner.started(&key_of(local_ref, kind))?)
    }

    /// The server accepted the file; `server_image_id` is `OP-Image-Id` of its answer.
    pub fn upload_finished(
        &self,
        local_ref: String,
        kind: ResourceKind,
        server_image_id: String,
    ) -> Result<(), PhoneError> {
        Ok(self
            .inner
            .uploaded(&key_of(local_ref, kind), &server_image_id)?)
    }

    /// An attempt failed; returns the time (seconds since the epoch) it may start again.
    pub fn upload_failed(
        &self,
        local_ref: String,
        kind: ResourceKind,
        now: i64,
        error: String,
    ) -> Result<i64, PhoneError> {
        Ok(self.inner.failed(&key_of(local_ref, kind), now, &error)?)
    }

    /// Upload one due resource from `file_path` over tus 1.0, from the offset the server holds
    /// (the fallback when the platform has no resumable session); the outcome is recorded.
    pub async fn tus_upload(
        &self,
        local_ref: String,
        kind: ResourceKind,
        file_path: String,
        now: i64,
        cancel: Arc<CancelToken>,
    ) -> Result<UploadResult, PhoneError> {
        let config = self.shared.config(&cancel.inner).await?;
        Ok(self
            .inner
            .tus_upload(
                &config,
                &key_of(local_ref, kind),
                Path::new(&file_path),
                now,
                None,
                &cancel.inner,
            )
            .await?
            .into())
    }

    /// Prove the stored copies byte for byte; only `kept` ones may be offered for deletion.
    pub async fn verify(&self, cancel: Arc<CancelToken>) -> Result<VerifySummary, PhoneError> {
        let config = self.shared.config(&cancel.inner).await?;
        Ok(self.inner.verify(&config, &cancel.inner).await?.into())
    }

    /// Send what PhotoKit knows of photos now on the server (the server keeps what the person
    /// changed there).
    pub async fn describe(
        &self,
        descriptions: Vec<AssetDescription>,
        cancel: Arc<CancelToken>,
    ) -> Result<DescribeSummary, PhoneError> {
        let descriptions: Vec<_> = descriptions.into_iter().map(Into::into).collect();
        Ok(self
            .inner
            .describe(&descriptions, &cancel.inner)
            .await?
            .into())
    }

    /// The local counts of this device's backup.
    pub fn status(&self) -> Result<BackupStatus, PhoneError> {
        let counts = self.inner.counts()?;
        Ok(BackupStatus {
            backed_up: counts.backed_up,
            waiting: counts.waiting,
            failed: counts.failed,
        })
    }

    /// Report this device to the server after a run; the counts come from the store.
    pub async fn report_device(
        &self,
        info: DeviceInfo,
        cancel: Arc<CancelToken>,
    ) -> Result<DeviceStatus, PhoneError> {
        let report = DeviceReport {
            name: info.name,
            platform: info.platform.into(),
            os_version: info.os_version,
            app_version: info.app_version,
            backed_up: 0,
            waiting: 0,
            failed: 0,
            last_backup_at: info.last_backup_at,
            last_error: info.last_error,
            settings: info
                .settings
                .into_iter()
                .map(|(k, v)| (k, v.into()))
                .collect(),
        };
        Ok(self.inner.report(report, &cancel.inner).await?.into())
    }
}

/// The picture cache.
#[derive(uniffi::Object)]
pub struct Cache {
    shared: Arc<Shared>,
}

#[uniffi::export(async_runtime = "tokio")]
impl Cache {
    /// The file of a photo's picture: cached, or fetched, stored and returned. A photo the server
    /// withholds is a `Refused` error with the served sentence.
    pub async fn picture(
        &self,
        image_id: String,
        kind: PictureKind,
        cancel: Arc<CancelToken>,
    ) -> Result<String, PhoneError> {
        let variant = match kind {
            PictureKind::Thumbnail => Variant::Thumbnail,
            PictureKind::Preview => Variant::Preview,
        };
        let path = self
            .shared
            .client
            .picture(&self.shared.cache, variant, &image_id, &cancel.inner)
            .await?;
        Ok(path.to_string_lossy().into_owned())
    }

    /// Bytes the cache holds.
    pub fn used_bytes(&self) -> u64 {
        self.shared.cache.used_bytes()
    }

    /// The cap in bytes.
    pub fn cap_bytes(&self) -> u64 {
        self.shared.cache.cap()
    }

    /// Change the cap (the person's setting); the cache evicts down to it.
    pub fn set_cap_bytes(&self, cap: u64) -> Result<(), PhoneError> {
        Ok(self.shared.cache.set_cap(cap)?)
    }

    /// Remove every cached picture, original and half download.
    pub fn clear(&self) -> Result<(), PhoneError> {
        self.shared.cache.clear()?;
        Ok(self.shared.originals.clear()?)
    }
}
