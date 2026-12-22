//! The backup run: hash, check, upload, verify, describe, report (`INTERFACE.md` section 8).
//!
//! The planner ([`crate::planner`]) decides from the store; this module is the loop that carries
//! its batches to the server and applies the answers. Nothing here deletes anything: only a
//! resource the server verified is `verified`, and the shell offers deletion for those alone.

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::cancel::Cancelled;
use crate::client::tus::{OnProgress, UploadFailure, UploadJob, UploadOutcome, upload_fields};
use crate::client::{ApiClient, CancelToken, ClientError};
use crate::content_key::{FileHashes, hash_file};
use crate::import_batches::batches;
use crate::planner::{
    apply_check, apply_verify, check_batch, drop_outside_scope, list_assets, needs_hashing,
    plan_uploads, record_changed_under, record_failure, record_failure_after, record_hashes,
    record_started, record_uploaded, record_waiting, reset_stale_in_flight, verify_batch,
};
use crate::store::assets::{
    self, AssetKey, AssetRow, AssetState, DeletedAsset, LocalAsset, ResourceKind, SyncSummary,
    UploadRole,
};
use crate::store::browse::Page;
use crate::store::counts::{BackupCounts, backup_counts};
use crate::store::failures::{Failure, failures};
use crate::store::uploads::{BACKOFF_BASE_SECS, BACKOFF_CAP_SECS, DueUpload};
use crate::store::waiting::{WaitingItem, WaitingTotals, waiting, waiting_totals};
use crate::store::{Store, StoreError};
use crate::upload_answer::{
    ORIGINAL_UNKNOWN, PROCESSING_BACKLOG, RawAnswer, Verdict, parse, refusal_words,
};
use crate::wire::{
    CheckItem, DeviceReport, ImportBatchRequest, ImportBatchResult, ImportItem, PhoneConfig,
    PhoneDevice, VerifyResult,
};

/// Why a backup step failed.
#[derive(Debug, thiserror::Error)]
pub enum BackupError {
    /// A call failed.
    #[error(transparent)]
    Client(#[from] ClientError),
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// A file could not be read.
    #[error("the file cannot be read: {0}")]
    Io(#[from] std::io::Error),
    /// The upload asked about is not in the plan.
    #[error("no such upload is due")]
    NotDue,
    /// The server trashed or restored another number of photos than the phone named, so nothing
    /// was recorded; the server's trash holds what it changed.
    #[error("the server changed {changed} of the {asked} photos named")]
    ServerCount {
        /// The photos named.
        asked: usize,
        /// The photos the server changed.
        changed: u32,
    },
}

impl From<Cancelled> for BackupError {
    fn from(_: Cancelled) -> Self {
        Self::Client(ClientError::Cancelled)
    }
}

/// What the shell's own upload session has to send for one resource: the creation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadRequest {
    /// The upload service's address (the served `upload_base_url`).
    pub url: String,
    /// The HTTP method.
    pub method: &'static str,
    /// The headers: the upload's fields (the names of the tus metadata) and the bearer.
    pub headers: Vec<(String, String)>,
    /// The SHA-256 of the file the request is for: the answer is handed back with it.
    pub sha256: String,
}

/// What the core made of a finished upload's answer, and when it may be tried again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UploadAnswer {
    /// The server took the file; it is `uploaded` under this id.
    Accepted {
        /// The id the server filed it under.
        image_id: String,
        /// What the server did: `accepted`, `duplicate` or `member`.
        result: String,
    },
    /// The server refused the file.
    Refused {
        /// The served error code.
        code: String,
        /// The served sentence, when there is one.
        sentence: Option<String>,
        /// Seconds since the epoch at which it may be tried again (now, for a `digest_mismatch`,
        /// which sends the resource back to be exported again).
        retry_at: i64,
    },
    /// The server failed; try again later.
    Retry {
        /// Seconds since the epoch at which it may be tried again.
        retry_at: i64,
    },
    /// The resource no longer holds the file that was sent (the photo was edited or deleted meanwhile):
    /// nothing was recorded, and what it is now is read and sent as usual.
    Outdated,
}

/// The code and sentence an upload failure is recorded under.
fn failure_words(
    error: &ClientError,
    refusals: &std::collections::BTreeMap<String, String>,
) -> (String, Option<String>) {
    match error {
        ClientError::Refused { code, message, .. } => refusal_words(code, message, refusals),
        ClientError::Offline(_) => ("offline".to_owned(), Some(error.to_string())),
        other => ("server".to_owned(), Some(other.to_string())),
    }
}

/// What a check pass found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CheckSummary {
    /// Resources asked about.
    pub asked: u64,
    /// The library says it holds them (a plan, never a proof).
    pub present: u64,
    /// The library lacks them: queued for upload.
    pub absent: u64,
}

/// What a verify pass found.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VerifySummary {
    /// Resources asked about.
    pub asked: u64,
    /// Verified byte for byte: the only ones that may be deleted from the phone.
    pub kept: u64,
    /// Queued for upload again (`different` or `missing`).
    pub requeued: u64,
    /// The server declined the file on purpose; the state is kept.
    pub not_stored: u64,
    /// The server holds the bytes safely and has not finished with them: nothing is sent again or
    /// deleted, and the shell asks again after [`Self::recheck_after_s`].
    pub processing: u64,
    /// Seconds to wait before verifying again: the longest wait any answer asked for; `None` when
    /// nothing is processing.
    pub recheck_after_s: Option<u32>,
    /// Why the server is held up, from the last `processing` answer that said so.
    pub processing_reason: Option<String>,
}

/// The shell's description of a photo that is now on the server.
#[derive(Debug, Clone, PartialEq)]
pub struct Description {
    /// The asset's local reference (the one its resources were listed under).
    pub local_ref: String,
    /// The wall clock of the photo, ISO date-time, no zone.
    pub taken_local: Option<String>,
    /// The UTC offset of `taken_local` in minutes.
    pub offset_minutes: Option<i32>,
    /// The instant in UTC with `Z`.
    pub taken_utc: Option<String>,
    /// Latitude.
    pub latitude: Option<f64>,
    /// Longitude.
    pub longitude: Option<f64>,
    /// Altitude in metres.
    pub altitude_m: Option<f64>,
    /// Favourite.
    pub favourite: Option<bool>,
    /// Names of the albums on the phone.
    pub albums: Vec<String>,
    /// The caption.
    pub caption: Option<String>,
}

/// What the descriptions did, summed over their batches.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DescribeSummary {
    /// Photos written.
    pub written: u32,
    /// Photos already up to date.
    pub unchanged: u32,
    /// Photos where the person's change on the server stands.
    pub kept_person_change: u32,
    /// Photos refused.
    pub refused: u32,
    /// The local references of the photos whose description was not sent because their original is
    /// not proved on the server yet (uploaded and still processing, or not uploaded): the shell
    /// keeps them for the next pass.
    pub skipped: Vec<String>,
    /// The served sentences of the refusals.
    pub refusals: Vec<String>,
}

/// The backup run of one device.
#[derive(Debug, Clone)]
pub struct Backup {
    pub(crate) store: Arc<Mutex<Store>>,
    pub(crate) client: ApiClient,
}

impl Backup {
    /// A runner over the shared store.
    #[must_use]
    pub fn new(store: Arc<Mutex<Store>>, client: ApiClient) -> Self {
        Self { store, client }
    }

    pub(crate) fn store(&self) -> MutexGuard<'_, Store> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Take the shell's list of resources.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn list(&self, listed: &[LocalAsset]) -> Result<SyncSummary, BackupError> {
        Ok(list_assets(&mut self.store(), listed)?)
    }

    /// Resources the shell must export at `now` so the core can read them.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn to_hash(&self, now: i64, limit: usize) -> Result<Vec<AssetRow>, BackupError> {
        Ok(needs_hashing(&self.store(), now, limit)?)
    }

    /// The shell could not export this resource: records the failure and returns when it may be
    /// asked again (the back-off of the upload queue).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`], also for a resource that is not waiting for export.
    pub fn export_failed(
        &self,
        key: &AssetKey,
        now: i64,
        code: &str,
        sentence: Option<&str>,
    ) -> Result<i64, BackupError> {
        Ok(self
            .store()
            .write(|tx| assets::export_failed(tx, key, now, code, sentence))?)
    }

    /// Read an exported file once (SHA-256 and imohash in one pass, off the async threads) and
    /// record what it is.
    ///
    /// # Errors
    ///
    /// [`BackupError::Io`] when the file cannot be read or changed while it was read.
    pub async fn hash(&self, key: &AssetKey, file: &Path) -> Result<FileHashes, BackupError> {
        let path = file.to_owned();
        let hashes = tokio::task::spawn_blocking(move || hash_file(&path))
            .await
            .map_err(|e| std::io::Error::other(e.to_string()))??;
        record_hashes(&mut self.store(), key, &hashes)?;
        Ok(hashes)
    }

    /// Ask the library about every hashed resource, in calls of the served size, and apply the
    /// answers: `absent` queues the upload.
    ///
    /// # Errors
    ///
    /// [`BackupError`].
    pub async fn check(
        &self,
        config: &PhoneConfig,
        cancel: &CancelToken,
    ) -> Result<CheckSummary, BackupError> {
        let mut summary = CheckSummary::default();
        let mut seen: HashSet<String> = HashSet::new();
        loop {
            let limit = config.check_max_items as usize;
            let batch: Vec<CheckItem> = check_batch(&self.store())?
                .into_iter()
                .filter(|item| !seen.contains(&item.item_ref))
                .take(limit)
                .collect();
            if batch.is_empty() {
                // A server that leaves an item unanswered does not make this pass ask for ever.
                return Ok(summary);
            }
            seen.extend(batch.iter().map(|item| item.item_ref.clone()));
            let results = self.client.check(&batch, limit, cancel).await?;
            apply_check(&mut self.store(), &batch, &results)?;
            for result in &results {
                summary.asked += 1;
                match result.state {
                    crate::wire::BackupPresence::Present => summary.present += 1,
                    crate::wire::BackupPresence::Absent => summary.absent += 1,
                }
            }
        }
    }

    /// The uploads that may start at `now` (seconds since the epoch).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn due(&self, now: i64, limit: usize) -> Result<Vec<DueUpload>, BackupError> {
        Ok(plan_uploads(&self.store(), now, limit)?)
    }

    /// The shell's own session started sending this resource.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn started(&self, key: &AssetKey) -> Result<(), BackupError> {
        Ok(record_started(&mut self.store(), key)?)
    }

    /// Uploads the store holds as in flight that the shell's session no longer has (the app was
    /// force-quit and the system cancelled them) go back to the queue, due at once, without a
    /// failure. `live` are the resources the session still sends. Returns how many.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn reset_stale_uploads(&self, live: &[AssetKey]) -> Result<u64, BackupError> {
        Ok(reset_stale_in_flight(&mut self.store(), live)?)
    }

    /// The person narrowed what is backed up: `in_scope_refs` is every asset of the new scope. What
    /// waits for upload outside it is dropped with its queued upload (a file being sent finishes;
    /// what the server holds stays). Returns how many resources.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn drop_outside_scope(&self, in_scope_refs: &[String]) -> Result<u64, BackupError> {
        Ok(drop_outside_scope(&mut self.store(), in_scope_refs)?)
    }

    /// The server accepted the file whose SHA-256 is `sha256`; `server_image_id` is `OP-Image-Id` of its
    /// answer. Returns whether it was recorded (see [`record_uploaded`]).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn uploaded(
        &self,
        key: &AssetKey,
        sha256: &str,
        server_image_id: &str,
    ) -> Result<bool, BackupError> {
        Ok(record_uploaded(
            &mut self.store(),
            key,
            sha256,
            server_image_id,
        )?)
    }

    /// An attempt failed without an answer of the server (the connection broke); returns the time
    /// it may start again. `error` is the transport's text, kept for diagnosis, never shown.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn failed(&self, key: &AssetKey, now: i64, error: &str) -> Result<i64, BackupError> {
        Ok(record_failure(
            &mut self.store(),
            key,
            now,
            "offline",
            Some(error),
        )?)
    }

    /// The creation request of the shell's own upload session for one due resource. The method is
    /// `POST`, the address the served `upload_base_url`, the headers the upload's fields (the names
    /// of the tus metadata, one builder) and the bearer. The draft's own headers are not here: the
    /// platform's session adds them. The timing of the back-off is the shell's to ask
    /// ([`Backup::due`]); this answers for any resource waiting in the queue.
    ///
    /// # Errors
    ///
    /// [`BackupError::NotDue`] when the resource is not in the queue, or the sign-in problem when
    /// nobody holds a key.
    pub fn upload_request(
        &self,
        config: &PhoneConfig,
        key: &AssetKey,
    ) -> Result<UploadRequest, BackupError> {
        let due = self
            .due(i64::MAX, usize::MAX >> 1)?
            .into_iter()
            .find(|due| due.key == *key)
            .ok_or(BackupError::NotDue)?;
        let mut headers = upload_fields(
            self.client.library(),
            self.client.device_id(),
            due.role,
            &due.sha256,
            &key.local_ref,
            due.of_image_id.as_deref(),
            due.original_name.as_deref(),
        );
        match self.client.credential().get() {
            Some(secret) => headers.push(("Authorization".to_owned(), format!("Bearer {secret}"))),
            None if matches!(self.client.transport(), crate::client::Transport::Http(_)) => {
                return Err(ClientError::Protocol(
                    "nobody is signed in, so there is no key to send".into(),
                )
                .into());
            }
            None => {}
        }
        Ok(UploadRequest {
            url: config.upload_base_url.clone(),
            method: "POST",
            headers,
            sha256: due.sha256,
        })
    }

    /// The shell's session finished sending the file whose SHA-256 is `sha256`: read the answer and record
    /// what it means, unless the resource holds another file by now (`Outdated`). A `2xx` is
    /// `uploaded` (under `OP-Image-Id`, else the id the core computed); a `4xx` is recorded with its
    /// code and sentence (the answer's, else the served `refusals`) and the back-off, except
    /// `digest_mismatch`, which sends the resource back to `new` (the file changed under it: export
    /// and hash it again); anything else is recorded as `server` and tried again later.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn upload_answered(
        &self,
        refusals: &std::collections::BTreeMap<String, String>,
        key: &AssetKey,
        sha256: &str,
        answer: &RawAnswer<'_>,
        now: i64,
    ) -> Result<UploadAnswer, BackupError> {
        if !assets::holds(self.store().conn(), key, sha256)? {
            return Ok(UploadAnswer::Outdated);
        }
        match parse(answer, refusals) {
            Verdict::Accepted { image_id, result } => {
                let image_id = match image_id {
                    Some(id) => id,
                    None => crate::store::assets::get(self.store().conn(), key)?
                        .and_then(|row| row.image_id)
                        .ok_or(BackupError::NotDue)?,
                };
                if !self.uploaded(key, sha256, &image_id)? {
                    return Ok(UploadAnswer::Outdated);
                }
                Ok(UploadAnswer::Accepted { image_id, result })
            }
            Verdict::Refused { code, sentence } if code == "digest_mismatch" => {
                record_changed_under(&mut self.store(), key, &code, sentence.as_deref())?;
                Ok(UploadAnswer::Refused {
                    code,
                    sentence,
                    retry_at: now,
                })
            }
            Verdict::Refused { code, sentence } => {
                let retry_at = self.record_refusal(key, now, &code, sentence.as_deref())?;
                Ok(UploadAnswer::Refused {
                    code,
                    sentence,
                    retry_at,
                })
            }
            Verdict::Retry {
                code,
                sentence,
                retry_after,
            } => {
                let retry_at =
                    self.record_retry(key, now, &code, sentence.as_deref(), retry_after)?;
                Ok(UploadAnswer::Retry { retry_at })
            }
        }
    }

    /// Upload one due resource over tus 1.0, from the offset the server holds, and record the
    /// outcome: success moves it to `uploaded`, an answer of the server is recorded as
    /// [`Self::upload_answered`] records it, a lost connection goes to the back-off, a cancel
    /// changes nothing (the next call continues).
    ///
    /// # Errors
    ///
    /// [`BackupError`].
    pub async fn tus_upload(
        &self,
        config: &PhoneConfig,
        key: &AssetKey,
        file: &Path,
        now: i64,
        on_progress: Option<OnProgress>,
        cancel: &CancelToken,
    ) -> Result<UploadOutcome, BackupError> {
        let due = self
            .due(now, usize::MAX >> 1)?
            .into_iter()
            .find(|due| due.key == *key)
            .ok_or(BackupError::NotDue)?;
        self.started(key)?;
        let job = UploadJob {
            file: file.to_owned(),
            role: due.role,
            sha256: due.sha256.clone(),
            image_id: due.image_id,
            of_image_id: due.of_image_id,
            local_ref: key.local_ref.clone(),
            original_name: due.original_name,
        };
        match self
            .client
            .tus_send(&config.upload_base_url, &job, on_progress, cancel)
            .await
        {
            Ok(outcome) => {
                self.uploaded(key, &due.sha256, &outcome.image_id)?;
                Ok(outcome)
            }
            Err(UploadFailure::Answered(answer)) => {
                let raw = RawAnswer {
                    status: answer.status,
                    headers: &answer.headers,
                    body: &answer.body,
                };
                self.upload_answered(&config.refusals, key, &due.sha256, &raw, now)?;
                Err(ClientError::from(UploadFailure::Answered(answer)).into())
            }
            Err(UploadFailure::Client(ClientError::Cancelled)) => {
                // Leave it queued so the next run continues from the server's offset.
                self.requeue_now(key)?;
                Err(ClientError::Cancelled.into())
            }
            Err(UploadFailure::Client(error)) => {
                let (code, sentence) = failure_words(&error, &config.refusals);
                self.record_refusal(key, now, &code, sentence.as_deref())?;
                Err(error.into())
            }
        }
    }

    /// A refusal of the server's hook: a failure with the back-off, except a member refused because
    /// the server does not know its original yet, which waits without a failure. Returns when it
    /// may start again.
    fn record_refusal(
        &self,
        key: &AssetKey,
        now: i64,
        code: &str,
        sentence: Option<&str>,
    ) -> Result<i64, BackupError> {
        let mut store = self.store();
        if code == ORIGINAL_UNKNOWN && key.kind.role() != UploadRole::Original {
            return Ok(record_waiting(&mut store, key, now, BACKOFF_BASE_SECS)?);
        }
        Ok(record_failure(&mut store, key, now, code, sentence)?)
    }

    /// The server failed or asked the phone to wait (`Retry-After`). A failure waits the back-off, or
    /// the longer `Retry-After`; a `processing_backlog` is the server saying it is still working on
    /// earlier photos, so the upload waits as long as it asked, without a failure. Returns when it
    /// may start again.
    fn record_retry(
        &self,
        key: &AssetKey,
        now: i64,
        code: &str,
        sentence: Option<&str>,
        retry_after: Option<u64>,
    ) -> Result<i64, BackupError> {
        let mut store = self.store();
        if code == PROCESSING_BACKLOG {
            let asked =
                retry_after.map_or(BACKOFF_BASE_SECS, |s| i64::try_from(s).unwrap_or(i64::MAX));
            return Ok(record_waiting(
                &mut store,
                key,
                now,
                asked.min(BACKOFF_CAP_SECS),
            )?);
        }
        Ok(record_failure_after(
            &mut store,
            key,
            now,
            code,
            sentence,
            retry_after,
        )?)
    }

    fn requeue_now(&self, key: &AssetKey) -> Result<(), BackupError> {
        self.store().write(|tx| {
            crate::store::uploads::set_state(tx, key, crate::store::uploads::UploadState::Queued)
        })?;
        Ok(())
    }

    /// Prove the stored copies of every resource the library holds, in calls of the served size,
    /// and apply the verdicts.
    ///
    /// # Errors
    ///
    /// [`BackupError`].
    pub async fn verify(
        &self,
        config: &PhoneConfig,
        cancel: &CancelToken,
    ) -> Result<VerifySummary, BackupError> {
        let mut summary = VerifySummary::default();
        let mut seen: HashSet<String> = HashSet::new();
        loop {
            let limit = config.verify_max_items as usize;
            let batch: Vec<_> = verify_batch(&self.store())?
                .into_iter()
                .filter(|item| !seen.contains(&item.item_ref))
                .take(limit)
                .collect();
            if batch.is_empty() {
                return Ok(summary);
            }
            seen.extend(batch.iter().map(|item| item.item_ref.clone()));
            let answer = self.client.verify(&batch, limit, cancel).await?;
            apply_verify(&mut self.store(), &batch, &answer.items)?;
            summary.recheck_after_s = summary.recheck_after_s.max(answer.recheck_after_s);
            for result in &answer.items {
                summary.asked += 1;
                match result.result {
                    VerifyResult::Kept => summary.kept += 1,
                    VerifyResult::Different | VerifyResult::Missing => summary.requeued += 1,
                    VerifyResult::NotStored => summary.not_stored += 1,
                    VerifyResult::Processing => {
                        summary.processing += 1;
                        if result.reason.is_some() {
                            summary.processing_reason.clone_from(&result.reason);
                        }
                    }
                }
            }
        }
    }

    /// Send what PhotoKit knows of photos now on the server (`POST .../imports/phone/batch`), in
    /// batches of at most [`MAX_IMPORT_ITEMS`](crate::wire::MAX_IMPORT_ITEMS), each opening with the album
    /// records its photos name ([`batches`]). The photo is named by the image id its original was
    /// stored under. Only an original the library proved (`verified`) or already held (`present`) is
    /// described: the server refuses a description of a photo that is not in the library, and one
    /// it accepted but is still processing is not yet. Any other is skipped and named in the summary.
    ///
    /// # Errors
    ///
    /// [`BackupError`].
    pub async fn describe(
        &self,
        descriptions: &[Description],
        cancel: &CancelToken,
    ) -> Result<DescribeSummary, BackupError> {
        let mut summary = DescribeSummary::default();
        let mut items = Vec::new();
        for description in descriptions {
            match self.original_image_id(&description.local_ref)? {
                Some(image_id) => items.push(self.import_item(description, image_id)),
                None => summary.skipped.push(description.local_ref.clone()),
            }
        }
        for batch in batches(items) {
            let request = ImportBatchRequest { items: batch };
            let result: ImportBatchResult = self.client.import_batch(&request, cancel).await?;
            summary.written += result.written;
            summary.unchanged += result.unchanged;
            summary.kept_person_change += result.kept_person_change;
            summary.refused += result.refused;
            summary.refusals.extend(result.refusals);
        }
        Ok(summary)
    }

    fn original_image_id(&self, local_ref: &str) -> Result<Option<String>, BackupError> {
        let store = self.store();
        for kind in [ResourceKind::Photo, ResourceKind::Video] {
            let key = AssetKey {
                local_ref: local_ref.to_owned(),
                kind,
            };
            if let Some(row) = crate::store::assets::get(store.conn(), &key)? {
                return Ok(row
                    .image_id
                    .filter(|_| matches!(row.state, AssetState::Verified | AssetState::Present)));
            }
        }
        Ok(None)
    }

    fn import_item(&self, d: &Description, image_id: String) -> ImportItem {
        ImportItem {
            subject_kind: "photo".into(),
            source_ref: format!("{}/{}", self.client.device_id(), d.local_ref),
            image_id: Some(image_id),
            title: None,
            taken_local: d.taken_local.clone(),
            offset_minutes: d.offset_minutes,
            taken_utc: d.taken_utc.clone(),
            albums: (!d.albums.is_empty()).then(|| d.albums.clone()),
            favourite: d.favourite,
            archived: None,
            description: d.caption.clone(),
            latitude: d.latitude,
            longitude: d.longitude,
            altitude_m: d.altitude_m,
            place_is_estimate: false,
        }
    }

    /// The phone says these assets were deleted from it; returns how many resources the server holds
    /// that are now marked (the others are forgotten, with their queued uploads).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn phone_deleted(&self, local_refs: &[String], now_ms: i64) -> Result<u64, BackupError> {
        Ok(self
            .store()
            .write(|tx| assets::phone_deleted(tx, local_refs, now_ms))?)
    }

    /// `all_local_refs` is every asset of the phone's whole photo library: the assets the store
    /// knows that are not in it were deleted from the phone. Only valid with full access to the
    /// library. Returns how many resources were marked.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn reconcile_present(
        &self,
        all_local_refs: &[String],
        now_ms: i64,
    ) -> Result<u64, BackupError> {
        Ok(self
            .store()
            .write(|tx| assets::reconcile_present(tx, all_local_refs, now_ms))?)
    }

    /// The originals deleted from the phone that the server holds, a page at a time.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn deleted_on_phone(
        &self,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Page<DeletedAsset>, BackupError> {
        Ok(assets::deleted_on_phone(self.store().conn(), after, limit)?)
    }

    /// The assets the shell is about to remove from the phone itself, to free space; call it before the
    /// system is asked. An asset on the list that is found gone is forgotten, not marked as deleted by the
    /// person, so an app that is killed before it calls [`Self::forget`] never has the library's copy
    /// offered for the trash.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn start_freeing(&self, local_refs: &[String]) -> Result<(), BackupError> {
        Ok(self
            .store()
            .write(|tx| assets::start_freeing(tx, local_refs))?)
    }

    /// The assets the shell set out to remove whose end the core has not heard of: from the deletion under
    /// way, or from one the app was killed in.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn freeing(&self) -> Result<Vec<String>, BackupError> {
        Ok(assets::freeing(self.store().conn())?)
    }

    /// `still_here` is every asset of [`Self::freeing`] that the phone still lists: the others are
    /// forgotten and the list is empty again.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn settle_freeing(&self, still_here: &[String]) -> Result<(), BackupError> {
        Ok(self
            .store()
            .write(|tx| assets::settle_freeing(tx, still_here))?)
    }

    /// Forget assets the shell has acted on; returns how many resources.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn forget(&self, local_refs: &[String]) -> Result<u64, BackupError> {
        Ok(self.store().write(|tx| assets::forget(tx, local_refs))?)
    }

    /// The resources that failed to export or upload, by reference, a page at a time.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn failures(&self, after: Option<&str>, limit: u32) -> Result<Page<Failure>, BackupError> {
        Ok(failures(self.store().conn(), after, limit)?)
    }

    /// How many resources are left to back up and their size, from the local queue alone (no
    /// server, so it reads the same offline).
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn waiting_totals(&self) -> Result<WaitingTotals, BackupError> {
        Ok(waiting_totals(self.store().conn())?)
    }

    /// The resources left to back up, by reference, a page at a time.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn waiting(
        &self,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Page<WaitingItem>, BackupError> {
        Ok(waiting(self.store().conn(), after, limit)?)
    }

    /// The counts of a device report.
    ///
    /// # Errors
    ///
    /// [`BackupError::Store`].
    pub fn counts(&self) -> Result<BackupCounts, BackupError> {
        Ok(backup_counts(self.store().conn())?)
    }

    /// Report the device after a run: `report` carries what the shell knows (name, versions,
    /// settings, last error, time); the counts come from the store.
    ///
    /// # Errors
    ///
    /// [`BackupError`].
    pub async fn report(
        &self,
        mut report: DeviceReport,
        cancel: &CancelToken,
    ) -> Result<PhoneDevice, BackupError> {
        let counts = self.counts()?;
        report.backed_up = u32::try_from(counts.backed_up).unwrap_or(u32::MAX);
        report.waiting = u32::try_from(counts.waiting).unwrap_or(u32::MAX);
        report.failed = u32::try_from(counts.failed).unwrap_or(u32::MAX);
        Ok(self.client.put_device(&report, cancel).await?)
    }
}
