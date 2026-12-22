//! The backup object: hash, check, upload, verify, describe, report. The rules are the core's
//! (`op_phone_core::backup`); this module turns its calls into the interface a shell uses.

use std::path::Path;
use std::sync::Arc;

use op_phone_core::backup::Backup as CoreBackup;
use op_phone_core::store::assets::AssetKey;
use op_phone_core::upload_answer::RawAnswer;
use op_phone_core::wire::DeviceReport;

use crate::device_records::{DeviceInfo, DeviceStatus};
use crate::hints::UploadedPage;
use crate::records::{
    AssetDescription, BackupStatus, CheckSummary, DeletedPage, DeletionVerdict, DescribeSummary,
    FailurePage, FileHashes, HeldPage, ListSummary, LocalResource, ResourceKind, ServerReply,
    UploadAnswer, UploadKey, UploadPlan, UploadRequest, UploadResult, VerifySummary, WaitingPage,
    WaitingTotals,
};
use crate::{CancelToken, PhoneError, Shared};

/// The backup run: hash, check, upload, verify, describe, report.
#[derive(uniffi::Object)]
pub struct Backup {
    shared: Arc<Shared>,
    inner: CoreBackup,
}

impl Backup {
    pub(crate) fn new(shared: Arc<Shared>, inner: CoreBackup) -> Arc<Self> {
        Arc::new(Self { shared, inner })
    }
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

    /// Resources the shell must export to a file so the core can read them, oldest first, at `now`
    /// (seconds since the epoch): one whose last export failed waits out its back-off.
    pub fn to_export(&self, now: i64, limit: u32) -> Result<Vec<LocalResource>, PhoneError> {
        Ok(self
            .inner
            .to_hash(now, limit as usize)?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// The shell could not export this resource (an iCloud download, a write, a stream that cannot
    /// be opened): `code` names why, `sentence` is the shell's own words for it (`None` to show
    /// its words for the code). Returns the time it may be asked again, in seconds since the epoch.
    pub fn export_failed(
        &self,
        local_ref: String,
        kind: ResourceKind,
        now: i64,
        code: String,
        sentence: Option<String>,
    ) -> Result<i64, PhoneError> {
        Ok(self
            .inner
            .export_failed(&key_of(local_ref, kind), now, &code, sentence.as_deref())?)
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

    /// After a launch: uploads the core holds as in flight that the shell's session no longer has
    /// (a force-quit makes the system cancel its tasks and tells nobody) go back to the queue, due
    /// at once and not counted as failures. `live` are the resources the session still sends.
    /// Returns how many.
    pub fn reset_stale_uploads(&self, live: Vec<UploadKey>) -> Result<u64, PhoneError> {
        let live: Vec<AssetKey> = live.into_iter().map(Into::into).collect();
        Ok(self.inner.reset_stale_uploads(&live)?)
    }

    /// The person narrowed what is backed up: `in_scope_refs` is every asset of the new scope. What
    /// waits for upload outside it is dropped with its queued upload; a file a session is sending
    /// finishes, and what the server holds stays. Returns how many resources were dropped.
    pub fn drop_outside_scope(&self, in_scope_refs: Vec<String>) -> Result<u64, PhoneError> {
        Ok(self.inner.drop_outside_scope(&in_scope_refs)?)
    }

    /// The creation request of the shell's own upload session for one resource in the queue: `POST`
    /// to the served upload address, with the upload's fields as headers and the bearer. The
    /// session adds its own protocol headers. `Failed` for a resource that is not in the queue.
    pub async fn upload_request(
        &self,
        local_ref: String,
        kind: ResourceKind,
        cancel: Arc<CancelToken>,
    ) -> Result<UploadRequest, PhoneError> {
        let config = self.shared.config(&cancel.inner).await?;
        Ok(self
            .inner
            .upload_request(&config, &key_of(local_ref, kind))?
            .into())
    }

    /// The shell's session finished: hand over the SHA-256 of the file it sent (`UploadRequest.sha256`)
    /// and the server's reply as it came, and the core decides: `Accepted` (the resource is uploaded
    /// under the server's id), `Refused` (the served code and sentence and when to try again; a
    /// `digest_mismatch` sends the resource back to be exported again), `Retry`, or `Outdated` (the
    /// resource holds another file by now: nothing is recorded).
    pub fn upload_answered(
        &self,
        local_ref: String,
        kind: ResourceKind,
        sha256: String,
        reply: ServerReply,
        now: i64,
    ) -> Result<UploadAnswer, PhoneError> {
        let refusals = self
            .shared
            .config_held()
            .as_ref()
            .map_or_default(|config| config.refusals.clone());
        let headers: Vec<(String, String)> = reply
            .headers
            .into_iter()
            .map(|header| (header.name, header.value))
            .collect();
        let answer = RawAnswer {
            status: reply.status,
            headers: &headers,
            body: &reply.body,
        };
        Ok(self
            .inner
            .upload_answered(&refusals, &key_of(local_ref, kind), &sha256, &answer, now)?
            .into())
    }

    /// An attempt failed without an answer of the server (the connection broke); returns the time (seconds since the epoch) it may start again.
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

    /// These assets were deleted from the phone (the shell saw it in its change log or in a
    /// listing of the library). Those the server does not hold are forgotten with their queued
    /// uploads; those it holds are marked, and shown by `deleted_on_phone`. Returns how many
    /// resources were marked.
    pub fn phone_deleted(&self, local_refs: Vec<String>, now_ms: i64) -> Result<u64, PhoneError> {
        Ok(self.inner.phone_deleted(&local_refs, now_ms)?)
    }

    /// `all_local_refs` is every asset of the phone's whole photo library: each asset the core
    /// knows that is not in it was deleted from the phone. Call it only with full access to the
    /// library (under limited access an unseen asset is not a deleted one). Android needs it
    /// because `MediaStore` generations never list deletions. Returns how many resources were
    /// marked.
    pub fn reconcile_present(
        &self,
        all_local_refs: Vec<String>,
        now_ms: i64,
    ) -> Result<u64, PhoneError> {
        Ok(self.inner.reconcile_present(&all_local_refs, now_ms)?)
    }

    /// The originals deleted from the phone that the server holds, oldest deletion first; `after`
    /// is the `next` of the page before, and `limit` is held between 1 and 500.
    pub fn deleted_on_phone(
        &self,
        after: Option<String>,
        limit: u32,
    ) -> Result<DeletedPage, PhoneError> {
        Ok(self.inner.deleted_on_phone(after.as_deref(), limit)?.into())
    }

    /// The backed-up photos still on the phone that no reading has covered yet, oldest first, a
    /// page at a time (`after` is the `next` of the page before; `limit` is held between 1 and
    /// 500). The on-device reader reads each one and then calls `mark_hinted`.
    pub fn uploaded_assets(
        &self,
        after: Option<String>,
        limit: u32,
    ) -> Result<UploadedPage, PhoneError> {
        Ok(self.inner.uploaded_assets(after.as_deref(), limit)?.into())
    }

    /// The reader read these assets: the list does not return them again. Returns how many were
    /// marked. A changed file is a new photo and is listed again.
    pub fn mark_hinted(&self, local_refs: Vec<String>, now_ms: i64) -> Result<u64, PhoneError> {
        Ok(self.inner.mark_hinted(&local_refs, now_ms)?)
    }

    /// The asset of the phone that is this photo of the library, `None` when the phone does not
    /// hold it. The viewer shows the person's own copy of an HDR photo before the stored original.
    pub fn local_ref_for_image(&self, image_id: String) -> Result<Option<String>, PhoneError> {
        Ok(self.inner.local_ref_for_image(&image_id)?)
    }

    /// The assets the shell is about to remove from the phone itself, to free space; call it before the
    /// system is asked. Until each is forgotten or settled, the core never takes it for a photo the person
    /// deleted, also when the app is killed in between.
    pub fn start_freeing(&self, local_refs: Vec<String>) -> Result<(), PhoneError> {
        Ok(self.inner.start_freeing(&local_refs)?)
    }

    /// The assets of [`Self::start_freeing`] whose end the core has not heard of. The shell looks which of
    /// them the phone still lists and answers with [`Self::settle_freeing`], before it removes others and
    /// when it is done.
    pub fn freeing(&self) -> Result<Vec<String>, PhoneError> {
        Ok(self.inner.freeing()?)
    }

    /// The assets of [`Self::freeing`] that are still on the phone; the others are gone by the app's own
    /// hand and are forgotten.
    pub fn settle_freeing(&self, still_here: Vec<String>) -> Result<(), PhoneError> {
        Ok(self.inner.settle_freeing(&still_here)?)
    }

    /// Forget these assets after the shell acted on them (it removed the server's copy, or the
    /// person chose to keep it). Returns how many resources.
    pub fn forget(&self, local_refs: Vec<String>) -> Result<u64, PhoneError> {
        Ok(self.inner.forget(&local_refs)?)
    }

    /// The assets the server holds byte for byte that were created before `created_before_ms`
    /// (milliseconds since the epoch), oldest first: the candidates of freeing up space. Offer none
    /// of them before `verify_for_deletion` proves it; `after` is the `next` of the page before
    /// (made for the same cutoff) and `limit` is held between 1 and 500.
    pub fn free_up_candidates(
        &self,
        created_before_ms: i64,
        after: Option<String>,
        limit: u32,
    ) -> Result<HeldPage, PhoneError> {
        Ok(self
            .inner
            .free_up_candidates(created_before_ms, after.as_deref(), limit)?
            .into())
    }

    /// Prove right now, for up to 500 assets (one batch of the list), that the server holds every
    /// resource of each byte for byte; the answer's `offered` are the only assets that may be
    /// deleted from the phone. `current` is every resource of these assets as the photo library lists
    /// them right now: an asset edited since it was hashed (another date or size, a resource the core
    /// does not know) or not listed any more is not offered. A resource the server holds with other
    /// bytes, or lost, is queued for upload again; one it declined keeps its state; its asset is not
    /// offered.
    pub async fn verify_for_deletion(
        &self,
        local_refs: Vec<String>,
        current: Vec<LocalResource>,
        cancel: Arc<CancelToken>,
    ) -> Result<DeletionVerdict, PhoneError> {
        let current: Vec<_> = current.into_iter().map(Into::into).collect();
        let config = self.shared.config(&cancel.inner).await?;
        Ok(self
            .inner
            .verify_for_deletion(&config, &local_refs, &current, &cancel.inner)
            .await?
            .into())
    }

    /// The assets the server erased or trashed that are still on the phone, oldest first, a page at
    /// a time (`after` is the `next` of the page before; `limit` is held between 1 and 500). The
    /// shell asks before it deletes them here, then calls `phone_deleted` with the ones it deleted.
    pub fn deleted_on_server(
        &self,
        after: Option<String>,
        limit: u32,
    ) -> Result<HeldPage, PhoneError> {
        Ok(self
            .inner
            .deleted_on_server(after.as_deref(), limit)?
            .into())
    }

    /// The person keeps these server-deleted assets and wants them backed up again. Returns how
    /// many resources went back to the queue.
    pub fn back_up_again(&self, local_refs: Vec<String>) -> Result<u64, PhoneError> {
        Ok(self.inner.back_up_again(&local_refs)?)
    }

    /// Move the originals of these assets, which the phone deleted (see `deleted_on_phone`), to the
    /// server's trash. The server must change exactly the photos named (else an error and nothing
    /// is forgotten). Answers the photos' ids, to pass to `restore_on_server` to undo; the assets
    /// are forgotten.
    pub async fn trash_deleted(
        &self,
        local_refs: Vec<String>,
        cancel: Arc<CancelToken>,
    ) -> Result<Vec<String>, PhoneError> {
        Ok(self
            .inner
            .trash_deleted(&local_refs, &cancel.inner)
            .await?
            .image_ids)
    }

    /// Undo `trash_deleted`: move these photos out of the server's trash. Returns how many.
    pub async fn restore_on_server(
        &self,
        image_ids: Vec<String>,
        cancel: Arc<CancelToken>,
    ) -> Result<u32, PhoneError> {
        Ok(self
            .inner
            .restore_on_server(&image_ids, &cancel.inner)
            .await?)
    }

    /// The resources that failed to export or upload and why, by asset reference; `after` is the
    /// `next` of the page before and `limit` is held between 1 and 500.
    pub fn failures(&self, after: Option<String>, limit: u32) -> Result<FailurePage, PhoneError> {
        Ok(self.inner.failures(after.as_deref(), limit)?.into())
    }

    /// How many resources are left to back up and how many bytes of them are known, from the local
    /// queue alone (the same offline).
    pub fn waiting_totals(&self) -> Result<WaitingTotals, PhoneError> {
        Ok(self.inner.waiting_totals()?.into())
    }

    /// The resources left to back up, by asset reference; `after` is the `next` of the page before
    /// and `limit` is held between 1 and 500.
    pub fn waiting(&self, after: Option<String>, limit: u32) -> Result<WaitingPage, PhoneError> {
        Ok(self.inner.waiting(after.as_deref(), limit)?.into())
    }

    /// The local counts of this device's backup (`failed` counts the uploads that failed and the
    /// resources the shell could not export).
    pub fn status(&self) -> Result<BackupStatus, PhoneError> {
        let counts = self.inner.counts()?;
        Ok(BackupStatus {
            backed_up: counts.backed_up,
            on_server: counts.on_server,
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
            in_flight: info.in_flight,
            pass_total: info.pass_total,
            pass_state: info.pass_state.map_or_default(Into::into),
            pass_started_at: info.pass_started_at,
        };
        Ok(self.inner.report(report, &cancel.inner).await?.into())
    }
}
