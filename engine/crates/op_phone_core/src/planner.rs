//! The upload planner: what to hash, what to ask the library, what to upload next and what is
//! verified (`INTERFACE.md` section 8).
//!
//! Everything it knows is in the store, so a restart resumes where it was. The order of a run:
//!
//! 1. [`list_assets`]: the shell lists its resources; new or changed ones become `new`.
//! 2. [`needs_hashing`] then [`record_hashes`]: the shell exports each to a file once and the core
//!    hashes it (`content_key::hash_file`); a resource whose `(local_ref, kind, modified, size)` is
//!    known is never read again.
//! 3. [`check_batch`] then [`apply_check`]: `present` is a plan, only a verified item may allow a
//!    deletion; `absent` queues the upload.
//! 4. [`plan_uploads`]: originals before members, newest capture first; a member waits until the server
//!    accepted its original (its 201); a failed attempt waits out a capped back-off ([`record_failure`]).
//! 5. [`verify_batch`] then [`apply_verify`]: `kept` is `verified`; `different` and `missing` queue
//!    the upload again through the normal path (the server's collision rule keeps both files);
//!    `not_stored` keeps the state and records the served reason; `processing` (the server holds the
//!    bytes and has not finished with them) keeps the state too, so it is neither sent again nor
//!    offered for deletion, and is asked about again later.

use std::collections::HashMap;

use crate::content_key::FileHashes;
use crate::store::assets::{
    self, AssetKey, AssetRow, AssetState, LocalAsset, ResourceKind, SyncSummary,
};
use crate::store::uploads::{self, DueUpload, UploadState};
use crate::store::{Store, StoreError};
use crate::wire::{
    BackupPresence, CheckItem, CheckResult, VerifyItem, VerifyOutcome, VerifyResult,
};

/// The most items one `backup/check` call may carry.
pub const CHECK_LIMIT: usize = 1000;
/// The most items one `backup/verify` call may carry.
pub const VERIFY_LIMIT: usize = 500;

/// The reference sent to the server for a resource: `"<kind>:<local_ref>"`.
#[must_use]
pub fn item_ref(key: &AssetKey) -> String {
    format!("{}:{}", key.kind.as_str(), key.local_ref)
}

/// The resource an item reference names.
#[must_use]
pub fn parse_item_ref(text: &str) -> Option<AssetKey> {
    let (kind, local_ref) = text.split_once(':')?;
    Some(AssetKey {
        local_ref: local_ref.to_owned(),
        kind: ResourceKind::parse(kind)?,
    })
}

/// Take the shell's list of resources.
///
/// # Errors
///
/// A store error.
pub fn list_assets(store: &mut Store, listed: &[LocalAsset]) -> Result<SyncSummary, StoreError> {
    store.write(|tx| assets::sync(tx, listed))
}

/// Resources the shell must export at `now` so the core can hash them, newest capture first; one whose
/// last export failed waits out its back-off.
///
/// # Errors
///
/// A store error.
pub fn needs_hashing(store: &Store, now: i64, limit: usize) -> Result<Vec<AssetRow>, StoreError> {
    assets::to_export(store.conn(), now, limit)
}

/// Record what the core computed for an exported file.
///
/// # Errors
///
/// A store error.
pub fn record_hashes(
    store: &mut Store,
    key: &AssetKey,
    hashes: &FileHashes,
) -> Result<(), StoreError> {
    store.write(|tx| assets::record_hashes(tx, key, hashes))
}

/// Up to [`CHECK_LIMIT`] hashed resources to ask the library about.
///
/// # Errors
///
/// A store error.
pub fn check_batch(store: &Store) -> Result<Vec<CheckItem>, StoreError> {
    let rows = assets::in_state(store.conn(), AssetState::Hashed, CHECK_LIMIT)?;
    Ok(rows
        .into_iter()
        .filter_map(|row| {
            Some(CheckItem {
                item_ref: item_ref(&row.key),
                image_id: row.image_id?,
            })
        })
        .collect())
}

/// Apply the library's answer to `sent`: `present` is remembered (never planned for upload), `absent`
/// queues the upload. A result for a resource that changed since (no longer `hashed`, or hashed again
/// to another id) is ignored.
///
/// # Errors
///
/// A store error.
pub fn apply_check(
    store: &mut Store,
    sent: &[CheckItem],
    results: &[CheckResult],
) -> Result<(), StoreError> {
    let asked: HashMap<&str, &str> = sent
        .iter()
        .map(|item| (item.item_ref.as_str(), item.image_id.as_str()))
        .collect();
    store.write(|tx| {
        for result in results {
            let Some(key) = parse_item_ref(&result.item_ref) else {
                continue;
            };
            let Some(row) = assets::get(tx, &key)? else {
                continue;
            };
            if row.state != AssetState::Hashed
                || !matches(row.image_id.as_deref(), &asked, &result.item_ref)
            {
                continue;
            }
            match result.state {
                BackupPresence::Present => assets::set_state(tx, &key, AssetState::Present, None)?,
                BackupPresence::Absent => {
                    assets::set_state(tx, &key, AssetState::Absent, None)?;
                    uploads::enqueue(tx, &key)?;
                }
            }
        }
        Ok(())
    })
}

/// The uploads to start at `now` (seconds since the epoch), at most `limit`: originals first,
/// newest capture first, members only once the server holds their original.
///
/// # Errors
///
/// A store error.
pub fn plan_uploads(store: &Store, now: i64, limit: usize) -> Result<Vec<DueUpload>, StoreError> {
    uploads::due(store.conn(), now, limit)
}

/// The shell's session started sending this resource.
///
/// # Errors
///
/// A store error.
pub fn record_started(store: &mut Store, key: &AssetKey) -> Result<(), StoreError> {
    store.write(|tx| uploads::set_state(tx, key, UploadState::InFlight))
}

/// The session no longer holds some uploads the store calls in flight (the app was force-quit and
/// the system cancelled them): they go back to the queue without a failure. `live` are the
/// resources the session still sends. Returns how many.
///
/// # Errors
///
/// A store error.
pub fn reset_stale_in_flight(store: &mut Store, live: &[AssetKey]) -> Result<u64, StoreError> {
    let live: Vec<String> = live.iter().map(item_ref).collect();
    store.write(|tx| uploads::reset_stale_in_flight(tx, &live))
}

/// The person narrowed the scope: drop what waits for upload outside it (see
/// [`assets::drop_outside_scope`]). `in_scope_refs` is every asset reference of the new scope.
///
/// # Errors
///
/// A store error.
pub fn drop_outside_scope(store: &mut Store, in_scope_refs: &[String]) -> Result<u64, StoreError> {
    store.write(|tx| assets::drop_outside_scope(tx, in_scope_refs))
}

/// The server accepted the file whose SHA-256 is `sha256`. `server_image_id` is the `OP-Image-Id` of its
/// answer; when the server filed it under another id (a collision), that id is what verify is asked about.
/// Returns whether it was recorded: a resource that was listed as changed while its old file was on the
/// way no longer holds that hash, keeps its state and is read, checked and sent again.
///
/// # Errors
///
/// A store error.
pub fn record_uploaded(
    store: &mut Store,
    key: &AssetKey,
    sha256: &str,
    server_image_id: &str,
) -> Result<bool, StoreError> {
    store.write(|tx| {
        let recorded = tx.execute(
            "UPDATE local_assets SET image_id = ?3, state = 'uploaded', last_error = NULL
             WHERE local_ref = ?1 AND resource_kind = ?2 AND sha256 = ?4",
            rusqlite::params![key.local_ref, key.kind.as_str(), server_image_id, sha256],
        )?;
        if recorded == 0 {
            return Ok(false);
        }
        uploads::set_state(tx, key, UploadState::Done)?;
        // Its failures are over: a done upload is not in the failure list.
        tx.execute(
            "UPDATE uploads SET attempts = 0, last_code = NULL, last_error = NULL
             WHERE local_ref = ?1 AND resource_kind = ?2",
            rusqlite::params![key.local_ref, key.kind.as_str()],
        )?;
        Ok(true)
    })
}

/// An attempt failed: it waits out the back-off. `code` names why (`offline`, `server` or the
/// server's refusal code) and `error` is its sentence or text. Returns when it may start again.
///
/// # Errors
///
/// A store error.
pub fn record_failure(
    store: &mut Store,
    key: &AssetKey,
    now: i64,
    code: &str,
    error: Option<&str>,
) -> Result<i64, StoreError> {
    record_failure_after(store, key, now, code, error, None)
}

/// The upload waits `wait_secs` and is asked again, with no attempt counted: the server did not
/// fail, it asked the phone to wait (its still is not known yet, or it is processing earlier photos).
/// Returns when it is due.
///
/// # Errors
///
/// A store error.
pub fn record_waiting(
    store: &mut Store,
    key: &AssetKey,
    now: i64,
    wait_secs: i64,
) -> Result<i64, StoreError> {
    let due = now.saturating_add(wait_secs);
    store.write(|tx| uploads::defer(tx, key, due))?;
    Ok(due)
}

/// [`record_failure`] for an answer that carried a `Retry-After` of `retry_after` seconds.
///
/// # Errors
///
/// A store error.
pub fn record_failure_after(
    store: &mut Store,
    key: &AssetKey,
    now: i64,
    code: &str,
    error: Option<&str>,
    retry_after: Option<u64>,
) -> Result<i64, StoreError> {
    store.write(|tx| {
        assets::set_state(tx, key, AssetState::Absent, error)?;
        uploads::record_failure_after(tx, key, now, code, error, retry_after)
    })
}

/// The server found the file other than the core said (`digest_mismatch`): the file changed after
/// it was hashed, so the resource goes back to `new` to be exported and hashed again, and its
/// queued upload is dropped.
///
/// # Errors
///
/// A store error.
pub fn record_changed_under(
    store: &mut Store,
    key: &AssetKey,
    code: &str,
    sentence: Option<&str>,
) -> Result<(), StoreError> {
    store.write(|tx| {
        tx.execute(
            "DELETE FROM uploads WHERE local_ref = ?1 AND resource_kind = ?2",
            rusqlite::params![key.local_ref, key.kind.as_str()],
        )?;
        tx.execute(
            "UPDATE local_assets SET state = 'new', image_id = NULL, imohash = NULL, sha256 = NULL,
                                     last_code = ?3, last_error = ?4, export_attempts = 0,
                                     export_due_at = 0
             WHERE local_ref = ?1 AND resource_kind = ?2",
            rusqlite::params![key.local_ref, key.kind.as_str(), code, sentence],
        )?;
        Ok(())
    })
}

/// Up to [`VERIFY_LIMIT`] resources the library holds (`present` or uploaded) to verify byte for
/// byte, with the SHA-256 the core computed.
///
/// # Errors
///
/// A store error.
pub fn verify_batch(store: &Store) -> Result<Vec<VerifyItem>, StoreError> {
    let mut rows = assets::in_state(store.conn(), AssetState::Uploaded, VERIFY_LIMIT)?;
    let room = VERIFY_LIMIT - rows.len();
    rows.extend(assets::in_state(store.conn(), AssetState::Present, room)?);
    Ok(rows
        .into_iter()
        .filter_map(|row| {
            Some(VerifyItem {
                item_ref: item_ref(&row.key),
                image_id: row.image_id?,
                sha256: row.sha256?,
            })
        })
        .collect())
}

/// Apply the library's verdicts on `sent` (the backup practice the coordinator decided on 1 December 2026):
/// `kept` is `verified`; `different` (other bytes under the id) and `missing` (the server lost its
/// copy) queue the upload again through the normal path; `not_stored` (the server declined the file
/// on purpose) leaves the resource where it is with the reason recorded, so it is neither
/// uploaded in a loop nor offered for deletion; `processing` (the server holds the bytes safely and
/// has not finished with them) does the same and replaces the resource's note with the served
/// reason, or with none when the work is moving. A verdict says something of the file that was asked
/// about only: it is ignored for a resource that holds other bytes by now (edited meanwhile), and for one
/// the person erased on the server meanwhile, which must not go up again.
///
/// # Errors
///
/// A store error.
pub fn apply_verify(
    store: &mut Store,
    sent: &[VerifyItem],
    results: &[VerifyOutcome],
) -> Result<(), StoreError> {
    let asked: HashMap<&str, &str> = sent
        .iter()
        .map(|item| (item.item_ref.as_str(), item.sha256.as_str()))
        .collect();
    store.write(|tx| {
        for result in results {
            let Some(key) = parse_item_ref(&result.item_ref) else {
                continue;
            };
            let Some(row) = assets::get(tx, &key)? else {
                continue;
            };
            if row.state == AssetState::ServerDeleted
                || !matches(row.sha256.as_deref(), &asked, &result.item_ref)
            {
                continue;
            }
            match result.result {
                VerifyResult::Kept => assets::set_state(tx, &key, AssetState::Verified, None)?,
                VerifyResult::Different => {
                    requeue(tx, &key, "the library holds other bytes")?;
                }
                VerifyResult::Missing => {
                    requeue(tx, &key, "the library lost its copy")?;
                }
                VerifyResult::NotStored => {
                    let reason = result
                        .reason
                        .as_deref()
                        .unwrap_or("the library has not stored its file");
                    assets::set_state(tx, &key, row.state, Some(reason))?;
                }
                VerifyResult::Processing => {
                    assets::set_state(tx, &key, row.state, result.reason.as_deref())?;
                }
            }
        }
        Ok(())
    })
}

/// Whether the row still holds what `item_ref` was asked with; an item nobody asked about never does.
fn matches(held: Option<&str>, asked: &HashMap<&str, &str>, item_ref: &str) -> bool {
    held.is_some() && held == asked.get(item_ref).copied()
}

fn requeue(conn: &rusqlite::Connection, key: &AssetKey, reason: &str) -> Result<(), StoreError> {
    assets::set_state(conn, key, AssetState::Absent, Some(reason))?;
    uploads::enqueue(conn, key)
}
