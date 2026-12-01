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
//! 4. [`plan_uploads`]: originals before members, oldest first; a member waits for its original's
//!    image id; a failed attempt waits out a capped back-off ([`record_failure`]).
//! 5. [`verify_batch`] then [`apply_verify`]: `kept` is `verified`; `different` queues the upload
//!    again through the normal path (the server's collision rule keeps both files).

use crate::content_key::FileHashes;
use crate::store::assets::{
    self, AssetKey, AssetRow, AssetState, LocalAsset, ResourceKind, SyncSummary,
};
use crate::store::uploads::{self, DueUpload, UploadState};
use crate::store::{Store, StoreError};
use crate::wire::{
    BackupCheckItem, BackupCheckResult, Presence, VerifyItem, VerifyResult, VerifyState,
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

/// Resources the shell must export so the core can hash them, oldest first.
///
/// # Errors
///
/// A store error.
pub fn needs_hashing(store: &Store, limit: usize) -> Result<Vec<AssetRow>, StoreError> {
    assets::in_state(store.conn(), AssetState::New, limit)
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
pub fn check_batch(store: &Store) -> Result<Vec<BackupCheckItem>, StoreError> {
    let rows = assets::in_state(store.conn(), AssetState::Hashed, CHECK_LIMIT)?;
    Ok(rows
        .into_iter()
        .filter_map(|row| {
            Some(BackupCheckItem {
                item_ref: item_ref(&row.key),
                image_id: row.image_id?,
            })
        })
        .collect())
}

/// Apply the library's answer: `present` is remembered (never planned for upload), `absent` queues
/// the upload. A result for a resource that changed since (no longer `hashed`) is ignored.
///
/// # Errors
///
/// A store error.
pub fn apply_check(store: &mut Store, results: &[BackupCheckResult]) -> Result<(), StoreError> {
    store.write(|tx| {
        for result in results {
            let Some(key) = parse_item_ref(&result.item_ref) else {
                continue;
            };
            let Some(row) = assets::get(tx, &key)? else {
                continue;
            };
            if row.state != AssetState::Hashed {
                continue;
            }
            match result.state {
                Presence::Present => assets::set_state(tx, &key, AssetState::Present, None)?,
                Presence::Absent => {
                    assets::set_state(tx, &key, AssetState::Absent, None)?;
                    uploads::enqueue(tx, &key)?;
                }
            }
        }
        Ok(())
    })
}

/// The uploads to start at `now` (seconds since the epoch), at most `limit`: originals first,
/// oldest first, members only once their original's image id is known.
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

/// The server accepted the file. `server_image_id` is the `OP-Image-Id` of its answer; when the
/// server filed it under another id (a collision), that id is what verify is asked about.
///
/// # Errors
///
/// A store error.
pub fn record_uploaded(
    store: &mut Store,
    key: &AssetKey,
    server_image_id: &str,
) -> Result<(), StoreError> {
    store.write(|tx| {
        uploads::set_state(tx, key, UploadState::Done)?;
        tx.execute(
            "UPDATE local_assets SET image_id = ?3, state = 'uploaded', last_error = NULL
             WHERE local_ref = ?1 AND resource_kind = ?2",
            rusqlite::params![key.local_ref, key.kind.as_str(), server_image_id],
        )?;
        Ok(())
    })
}

/// An attempt failed: it waits out the back-off. Returns when it may start again.
///
/// # Errors
///
/// A store error.
pub fn record_failure(
    store: &mut Store,
    key: &AssetKey,
    now: i64,
    error: &str,
) -> Result<i64, StoreError> {
    store.write(|tx| {
        assets::set_state(tx, key, AssetState::Absent, Some(error))?;
        uploads::record_failure(tx, key, now, error)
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

/// Apply the library's verdicts. `kept` is `verified`; `different` queues the upload again;
/// `missing` and `not_stored` leave the resource where it is with the reason recorded, so it is
/// never offered for deletion.
///
/// # Errors
///
/// A store error.
pub fn apply_verify(store: &mut Store, results: &[VerifyResult]) -> Result<(), StoreError> {
    store.write(|tx| {
        for result in results {
            let Some(key) = parse_item_ref(&result.item_ref) else {
                continue;
            };
            match result.state {
                VerifyState::Kept => assets::set_state(tx, &key, AssetState::Verified, None)?,
                VerifyState::Different => {
                    assets::set_state(
                        tx,
                        &key,
                        AssetState::Absent,
                        Some("the library holds other bytes"),
                    )?;
                    uploads::enqueue(tx, &key)?;
                }
                VerifyState::Missing => {
                    keep_state(tx, &key, "the library does not hold it")?;
                }
                VerifyState::NotStored => {
                    keep_state(tx, &key, "the library has not stored its file")?;
                }
            }
        }
        Ok(())
    })
}

fn keep_state(conn: &rusqlite::Connection, key: &AssetKey, reason: &str) -> Result<(), StoreError> {
    if let Some(row) = assets::get(conn, key)? {
        assets::set_state(conn, key, row.state, Some(reason))?;
    }
    Ok(())
}
