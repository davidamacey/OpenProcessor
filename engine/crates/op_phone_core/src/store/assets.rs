//! The local resources the shell exported and the core hashed.
//!
//! A resource is known by `(local_ref, resource_kind, modified_ms, size)`: while those are
//! unchanged its hashes are never computed again, so a full re-scan after an expired PhotoKit
//! change token reads nothing it already knows (`INTERFACE.md` section 8, item 1).

use std::rc::Rc;

use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, params};

use super::StoreError;
use super::browse::{Keyed, Page, SEP, decode, invalid, read_page};
use super::uploads::backoff_secs;
use crate::content_key::FileHashes;

/// Which PhotoKit resource of an asset a file holds (`PHAssetResourceType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceKind {
    /// `.photo`: the original still.
    Photo,
    /// `.video`: the original video.
    Video,
    /// `.pairedVideo`: the clip of a Live Photo.
    PairedVideo,
    /// `.fullSizePhoto`: the rendered edit of a photo.
    FullSizePhoto,
    /// `.fullSizeVideo`: the rendered edit of a video.
    FullSizeVideo,
    /// `.adjustmentData`: the edit recipe.
    AdjustmentData,
    /// `.alternatePhoto`: the RAW of a RAW+JPEG pair.
    AlternatePhoto,
}

/// What an upload is to the photo it belongs to (`OP-Role`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadRole {
    /// A photo of its own.
    Original,
    /// The rendered edit of an original.
    Edited,
    /// The edit recipe of an original.
    Recipe,
    /// The clip of a Live Photo.
    Motion,
}

impl UploadRole {
    /// The word sent in `OP-Role`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Edited => "edited",
            Self::Recipe => "recipe",
            Self::Motion => "motion",
        }
    }
}

impl ResourceKind {
    /// The word stored.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Video => "video",
            Self::PairedVideo => "paired_video",
            Self::FullSizePhoto => "full_size_photo",
            Self::FullSizeVideo => "full_size_video",
            Self::AdjustmentData => "adjustment_data",
            Self::AlternatePhoto => "alternate_photo",
        }
    }

    /// The kind written by [`ResourceKind::as_str`].
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "photo" => Self::Photo,
            "video" => Self::Video,
            "paired_video" => Self::PairedVideo,
            "full_size_photo" => Self::FullSizePhoto,
            "full_size_video" => Self::FullSizeVideo,
            "adjustment_data" => Self::AdjustmentData,
            "alternate_photo" => Self::AlternatePhoto,
            _ => return None,
        })
    }

    /// The role this resource has as an upload. An `alternatePhoto` (the RAW of a RAW+JPEG pair)
    /// is a photo of its own on the server, so it is an original.
    #[must_use]
    pub fn role(self) -> UploadRole {
        match self {
            Self::Photo | Self::Video | Self::AlternatePhoto => UploadRole::Original,
            Self::PairedVideo => UploadRole::Motion,
            Self::FullSizePhoto | Self::FullSizeVideo => UploadRole::Edited,
            Self::AdjustmentData => UploadRole::Recipe,
        }
    }
}

/// Where a resource is on its way to being backed up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetState {
    /// Listed by the shell; not hashed yet (or changed since).
    New,
    /// Hashed; the library has not been asked.
    Hashed,
    /// The library says it holds the id (a plan, not a proof).
    Present,
    /// The library does not hold it: to be uploaded.
    Absent,
    /// Uploaded; not verified yet.
    Uploaded,
    /// Verified byte for byte.
    Verified,
    /// The person erased it on the server: never uploaded again unless asked.
    ServerDeleted,
}

impl AssetState {
    /// The word stored.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Hashed => "hashed",
            Self::Present => "present",
            Self::Absent => "absent",
            Self::Uploaded => "uploaded",
            Self::Verified => "verified",
            Self::ServerDeleted => "server_deleted",
        }
    }

    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "new" => Self::New,
            "hashed" => Self::Hashed,
            "present" => Self::Present,
            "absent" => Self::Absent,
            "uploaded" => Self::Uploaded,
            "verified" => Self::Verified,
            "server_deleted" => Self::ServerDeleted,
            _ => return None,
        })
    }
}

/// One resource of one asset. `local_ref` is whatever stable opaque string the shell uses (it may
/// be the SHA-256 of the PhotoKit identifier, which is what `OP-Local-Ref` carries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetKey {
    /// The shell's reference for the asset.
    pub local_ref: String,
    /// Which of the asset's resources.
    pub kind: ResourceKind,
}

/// What the shell lists for one resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAsset {
    /// Which resource.
    pub key: AssetKey,
    /// Its modification date, in milliseconds since the epoch.
    pub modified_ms: i64,
    /// Its size in bytes when the platform says: PhotoKit gives none before iOS 27, so a resource is
    /// then known by its modification date alone, and the size the hash read is recorded.
    pub size: Option<u64>,
    /// The asset's creation date, in milliseconds since the epoch (the upload order).
    pub created_ms: i64,
    /// The name the platform gives the resource (`IMG_1234.HEIC`), sent with its upload.
    pub original_name: Option<String>,
}

/// A stored resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetRow {
    /// Which resource.
    pub key: AssetKey,
    /// Its modification date, in milliseconds.
    pub modified_ms: i64,
    /// Its size in bytes, once the platform or a hash gave it.
    pub size: Option<u64>,
    /// The asset's creation date, in milliseconds.
    pub created_ms: i64,
    /// The id the core derived, once hashed.
    pub image_id: Option<String>,
    /// The imohash in hex, once hashed.
    pub imohash: Option<String>,
    /// The SHA-256 in hex, once hashed.
    pub sha256: Option<String>,
    /// Where it is.
    pub state: AssetState,
    /// The last error recorded for it.
    pub last_error: Option<String>,
    /// How many times the shell could not export this resource.
    pub export_attempts: u32,
    /// Seconds since the epoch before which the shell is not asked to export it again.
    pub export_due_at: i64,
    /// The code of the last failure of this resource, export or upload.
    pub last_code: Option<String>,
    /// When the asset was found deleted from the phone (milliseconds since the epoch), while the
    /// server still holds it; `None` for an asset on the phone.
    pub local_deleted_ms: Option<i64>,
    /// The name the platform gave the resource, as last listed.
    pub original_name: Option<String>,
}

/// What [`sync`] found in the shell's list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SyncSummary {
    /// Resources not seen before.
    pub added: usize,
    /// Resources whose modification date or size changed (their hashes were dropped).
    pub changed: usize,
    /// Resources already known as they are.
    pub unchanged: usize,
}

pub(super) const COLUMNS: &str =
    "local_ref, resource_kind, modified_ms, size, created_ms, image_id, imohash,
                       sha256, state, last_error, local_deleted_ms, export_attempts, export_due_at,
                       last_code, original_name";

/// The kind and state words of a row, as the types they stand for.
fn parse_words(kind: String, state: String) -> Result<(ResourceKind, AssetState), StoreError> {
    let kind = ResourceKind::parse(&kind).ok_or(StoreError::Unknown {
        what: "resource kind",
        value: kind,
    })?;
    let state = AssetState::parse(&state).ok_or(StoreError::Unknown {
        what: "asset state",
        value: state,
    })?;
    Ok((kind, state))
}

pub(super) fn from_row(row: &Row<'_>) -> rusqlite::Result<Result<AssetRow, StoreError>> {
    let size: Option<i64> = row.get(3)?;
    let (kind, state) = match parse_words(row.get(1)?, row.get(8)?) {
        Ok(words) => words,
        Err(error) => return Ok(Err(error)),
    };
    Ok(Ok(AssetRow {
        key: AssetKey {
            local_ref: row.get(0)?,
            kind,
        },
        modified_ms: row.get(2)?,
        size: size.map(|bytes| u64::try_from(bytes).unwrap_or(0)),
        created_ms: row.get(4)?,
        image_id: row.get(5)?,
        imohash: row.get(6)?,
        sha256: row.get(7)?,
        state,
        last_error: row.get(9)?,
        local_deleted_ms: row.get(10)?,
        export_attempts: row.get(11)?,
        export_due_at: row.get(12)?,
        last_code: row.get(13)?,
        original_name: row.get(14)?,
    }))
}

/// Take the shell's list of resources: new ones are stored as `new`, a changed one drops its
/// hashes and its queued upload and becomes `new` again (so does one that lost its hash), an unchanged
/// one is left alone. An asset the person erased on the server (`server_deleted`) is left as it is.
///
/// # Errors
///
/// A SQLite error.
pub fn sync(conn: &Connection, listed: &[LocalAsset]) -> Result<SyncSummary, StoreError> {
    let mut summary = SyncSummary::default();
    let came_back: Rc<Vec<Value>> = Rc::new(
        listed
            .iter()
            .map(|asset| Value::from(asset.key.local_ref.clone()))
            .collect(),
    );
    // A photo listed again is on the phone (it came back from Recently Deleted): one statement for
    // the whole list.
    conn.execute(
        "UPDATE local_assets SET local_deleted_ms = NULL
         WHERE local_ref IN rarray(?1) AND local_deleted_ms IS NOT NULL",
        [came_back],
    )?;
    for asset in listed {
        let size = asset
            .size
            .map(|bytes| i64::try_from(bytes).unwrap_or(i64::MAX));
        match get(conn, &asset.key)? {
            None => {
                conn.execute(
                    "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, size,
                                               created_ms, original_name, state)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'new')",
                    params![
                        asset.key.local_ref,
                        asset.key.kind.as_str(),
                        asset.modified_ms,
                        size,
                        asset.created_ms,
                        asset.original_name
                    ],
                )?;
                summary.added += 1;
            }
            Some(row) if row.state == AssetState::ServerDeleted => summary.unchanged += 1,
            Some(row) if unchanged(&row, asset) && !lost_its_hash(&row) => {
                if row.size.is_none() && size.is_some() {
                    conn.execute(
                        "UPDATE local_assets SET size = ?3 WHERE local_ref = ?1 AND resource_kind = ?2",
                        params![asset.key.local_ref, asset.key.kind.as_str(), size],
                    )?;
                }
                // A resource listed before the name was carried gets it without being read again.
                if asset.original_name.is_some() && row.original_name != asset.original_name {
                    conn.execute(
                        "UPDATE local_assets SET original_name = ?3
                         WHERE local_ref = ?1 AND resource_kind = ?2",
                        params![
                            asset.key.local_ref,
                            asset.key.kind.as_str(),
                            asset.original_name
                        ],
                    )?;
                }
                summary.unchanged += 1;
            }
            Some(_) => {
                conn.execute(
                    "DELETE FROM uploads WHERE local_ref = ?1 AND resource_kind = ?2",
                    params![asset.key.local_ref, asset.key.kind.as_str()],
                )?;
                conn.execute(
                    "UPDATE local_assets SET modified_ms = ?3, size = ?4, created_ms = ?5,
                         original_name = ?6, image_id = NULL, imohash = NULL, sha256 = NULL, state = 'new',
                         last_error = NULL, last_code = NULL, export_attempts = 0,
                         export_due_at = 0, hinted_ms = NULL
                     WHERE local_ref = ?1 AND resource_kind = ?2",
                    params![
                        asset.key.local_ref,
                        asset.key.kind.as_str(),
                        asset.modified_ms,
                        size,
                        asset.created_ms,
                        asset.original_name
                    ],
                )?;
                summary.changed += 1;
            }
        }
    }
    Ok(summary)
}

/// Whether a row went past `new` without the hash of what it holds. Nothing can verify it, so what it says
/// about the server is not believed (the update to version 12 leaves such a row alone while its photo is
/// deleted from the phone).
fn lost_its_hash(row: &AssetRow) -> bool {
    row.sha256.is_none() && row.state != AssetState::New
}

/// Whether the phone still lists the resource as the row knows it. An unknown size on either side is no
/// evidence of a change, so the modification date alone decides then.
#[must_use]
pub fn unchanged(row: &AssetRow, asset: &LocalAsset) -> bool {
    row.modified_ms == asset.modified_ms
        && match (row.size, asset.size) {
            (Some(stored), Some(listed)) => stored == listed,
            _ => true,
        }
}

/// Whether the resource still holds the file with this SHA-256.
///
/// # Errors
///
/// A SQLite error.
pub fn holds(conn: &Connection, key: &AssetKey, sha256: &str) -> Result<bool, StoreError> {
    Ok(get(conn, key)?.is_some_and(|row| row.sha256.as_deref() == Some(sha256)))
}

/// One resource.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn get(conn: &Connection, key: &AssetKey) -> Result<Option<AssetRow>, StoreError> {
    conn.query_row(
        &format!("SELECT {COLUMNS} FROM local_assets WHERE local_ref = ?1 AND resource_kind = ?2"),
        params![key.local_ref, key.kind.as_str()],
        from_row,
    )
    .optional()?
    .transpose()
}

/// Up to `limit` resources in `state`, oldest asset first.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn in_state(
    conn: &Connection,
    state: AssetState,
    limit: usize,
) -> Result<Vec<AssetRow>, StoreError> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {COLUMNS} FROM local_assets WHERE state = ?1
         ORDER BY created_ms, local_ref, resource_kind LIMIT ?2"
    ))?;
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows = stmt.query_map(params![state.as_str(), limit], from_row)?;
    rows.map(|row| row?).collect()
}

/// The resources the shell is asked to export at `now` (`?1`, seconds since the epoch; `?2` the
/// limit): `new`, still on the phone, and past the back-off of their last failed export.
pub const TO_EXPORT_SQL: &str = concat!(
    "SELECT ",
    "local_ref, resource_kind, modified_ms, size, created_ms, image_id, imohash,
            sha256, state, last_error, local_deleted_ms, export_attempts, export_due_at, last_code,
            original_name",
    " FROM local_assets
      WHERE state = 'new' AND local_deleted_ms IS NULL AND export_due_at <= ?1
      ORDER BY created_ms DESC, local_ref DESC, resource_kind DESC LIMIT ?2"
);

/// Up to `limit` resources to export at `now`, newest capture first (the order the uploads go in). A resource whose last export
/// failed waits out its back-off ([`export_failed`]).
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn to_export(conn: &Connection, now: i64, limit: usize) -> Result<Vec<AssetRow>, StoreError> {
    let mut stmt = conn.prepare(TO_EXPORT_SQL)?;
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows = stmt.query_map(params![now, limit], from_row)?;
    rows.map(|row| row?).collect()
}

/// The shell could not export this resource (an iCloud download, a write, an unreadable stream):
/// one more failed attempt, due again after the one back-off of the upload queue, with the code
/// and the shell's own sentence (it may be none: the shell then shows its words for the code).
/// Returns the time it may be tried again.
///
/// # Errors
///
/// [`StoreError::Invalid`] when the resource is not waiting for export; a SQLite error.
pub fn export_failed(
    conn: &Connection,
    key: &AssetKey,
    now: i64,
    code: &str,
    sentence: Option<&str>,
) -> Result<i64, StoreError> {
    let attempts: u32 = conn
        .query_row(
            "SELECT export_attempts FROM local_assets
             WHERE local_ref = ?1 AND resource_kind = ?2 AND state = 'new'",
            params![key.local_ref, key.kind.as_str()],
            |row| row.get(0),
        )
        .optional()?
        .ok_or_else(|| StoreError::Invalid {
            what: "resource waiting for export",
            value: format!("{}:{}", key.kind.as_str(), key.local_ref),
        })?;
    let attempts = attempts.saturating_add(1);
    let due = now.saturating_add(backoff_secs(attempts));
    conn.execute(
        "UPDATE local_assets SET export_attempts = ?3, export_due_at = ?4, last_code = ?5,
                                 last_error = ?6
         WHERE local_ref = ?1 AND resource_kind = ?2",
        params![
            key.local_ref,
            key.kind.as_str(),
            attempts,
            due,
            code,
            sentence
        ],
    )?;
    Ok(due)
}

/// Record what the core computed for a resource: `new` becomes `hashed`, the size the hash read is
/// kept (the platform may not have said it) and the export failures are forgotten.
///
/// # Errors
///
/// A SQLite error.
pub fn record_hashes(
    conn: &Connection,
    key: &AssetKey,
    hashes: &FileHashes,
) -> Result<(), StoreError> {
    conn.execute(
        "UPDATE local_assets SET image_id = ?3, imohash = ?4, sha256 = ?5, size = ?6,
                                 state = 'hashed', last_error = NULL, last_code = NULL,
                                 export_attempts = 0, export_due_at = 0
         WHERE local_ref = ?1 AND resource_kind = ?2 AND state = 'new'",
        params![
            key.local_ref,
            key.kind.as_str(),
            hashes.image_id,
            hashes.imohash,
            hashes.sha256,
            i64::try_from(hashes.size).unwrap_or(i64::MAX)
        ],
    )?;
    Ok(())
}

/// Move a resource to `state`, keeping its hashes; `error` is stored beside it.
///
/// # Errors
///
/// A SQLite error.
pub fn set_state(
    conn: &Connection,
    key: &AssetKey,
    state: AssetState,
    error: Option<&str>,
) -> Result<(), StoreError> {
    conn.execute(
        "UPDATE local_assets SET state = ?3, last_error = ?4
         WHERE local_ref = ?1 AND resource_kind = ?2",
        params![key.local_ref, key.kind.as_str(), state.as_str(), error],
    )?;
    Ok(())
}

/// The server no longer has the photo with this id: every resource of the asset that holds it is
/// marked `server_deleted` and its queued upload removed. Returns how many resources.
///
/// # Errors
///
/// A SQLite error.
pub fn mark_server_deleted(conn: &Connection, image_id: &str) -> Result<usize, StoreError> {
    conn.execute(
        "DELETE FROM uploads WHERE local_ref IN
             (SELECT local_ref FROM local_assets WHERE image_id = ?1)",
        [image_id],
    )?;
    Ok(conn.execute(
        "UPDATE local_assets SET state = 'server_deleted'
         WHERE local_ref IN (SELECT local_ref FROM local_assets WHERE image_id = ?1)",
        [image_id],
    )?)
}

/// Offer erased assets again (the person asked): their resources go back to `hashed`, to be
/// checked and uploaded like any other (`new` when never hashed). One statement for the list.
/// Returns how many resources.
///
/// # Errors
///
/// A SQLite error.
pub fn requeue_server_deleted(conn: &Connection, local_refs: &[String]) -> Result<u64, StoreError> {
    if local_refs.is_empty() {
        return Ok(0);
    }
    Ok(conn.execute(
        "UPDATE local_assets SET state = iif(sha256 IS NULL, 'new', 'hashed'),
                                 image_id = iif(sha256 IS NULL, NULL, image_id)
         WHERE local_ref IN rarray(?1) AND state = 'server_deleted'",
        [ref_list(local_refs)],
    )? as u64)
}

macro_rules! not_held {
    () => {
        "('new', 'hashed', 'absent', 'server_deleted')"
    };
}
macro_rules! held {
    () => {
        "('present', 'uploaded', 'verified')"
    };
}

/// Forget the listed assets the server does not hold (`?1` the refs); their queued uploads go with
/// them (`ON DELETE CASCADE`).
pub const FORGET_DELETED_SQL: &str = concat!(
    "DELETE FROM local_assets WHERE local_ref IN rarray(?1) AND state IN ",
    not_held!()
);
/// Mark the listed assets the server holds as deleted on the phone (`?1` the refs, `?2` the time).
pub const MARK_DELETED_SQL: &str = concat!(
    "UPDATE local_assets SET local_deleted_ms = ?2
     WHERE local_ref IN rarray(?1) AND local_deleted_ms IS NULL AND state IN ",
    held!()
);
/// [`FORGET_DELETED_SQL`] for every asset the phone no longer lists.
pub const FORGET_MISSING_SQL: &str = concat!(
    "DELETE FROM local_assets WHERE local_ref NOT IN rarray(?1) AND state IN ",
    not_held!()
);
/// [`MARK_DELETED_SQL`] for every asset the phone no longer lists.
pub const MARK_MISSING_SQL: &str = concat!(
    "UPDATE local_assets SET local_deleted_ms = ?2
     WHERE local_ref NOT IN rarray(?1) AND local_deleted_ms IS NULL AND state IN ",
    held!()
);
/// Forget the assets outside the chosen scope that the server does not hold and no session is
/// sending (`?1` the refs of every asset in the scope); their queued uploads go with them. A held
/// asset (`present`, `uploaded`, `verified`) stays, and so does an erased one, whose state is the
/// person's answer.
pub const DROP_OUTSIDE_SCOPE_SQL: &str = "DELETE FROM local_assets
     WHERE local_ref NOT IN rarray(?1) AND state IN ('new', 'hashed', 'absent')
       AND local_ref NOT IN (SELECT local_ref FROM uploads WHERE state = 'in_flight')";
/// Forget the listed assets whatever their state (`?1` the refs).
pub const FORGET_SQL: &str = "DELETE FROM local_assets WHERE local_ref IN rarray(?1)";

/// Drop the deletion marks of other references that hold the same photo as a live one about to be
/// forgotten (`?1` the refs forgotten). The shell removed that copy from the phone itself (free up
/// space), so the library keeps the photo: an earlier mark must not offer it for the library's trash.
pub const FORGET_OTHER_MARKS_SQL: &str = "DELETE FROM local_assets
     WHERE local_deleted_ms IS NOT NULL AND image_id IN
         (SELECT image_id FROM local_assets
          WHERE local_ref IN rarray(?1) AND local_deleted_ms IS NULL AND image_id IS NOT NULL)";

pub(super) fn ref_list(local_refs: &[String]) -> Rc<Vec<Value>> {
    Rc::new(
        local_refs
            .iter()
            .map(|local_ref| Value::from(local_ref.clone()))
            .collect(),
    )
}

/// The assets the app was removing itself among the listed ones (`?1` the refs).
pub const FREED_DELETED_SQL: &str = "SELECT local_ref FROM freeing WHERE local_ref IN rarray(?1)";
/// [`FREED_DELETED_SQL`] for the assets the phone no longer lists.
pub const FREED_MISSING_SQL: &str =
    "SELECT local_ref FROM freeing WHERE local_ref NOT IN rarray(?1)";

/// Forget the assets the app was removing itself that are gone, before the rest is taken for what the
/// person deleted; `which` names them.
fn forget_freed(conn: &Connection, which: &str, list: &Rc<Vec<Value>>) -> Result<(), StoreError> {
    let freed: Vec<String> = conn
        .prepare(which)?
        .query_map([list], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    forget(conn, &freed)?;
    Ok(())
}

/// The phone says these assets were deleted from it. Resources the server does not hold (`new`,
/// `hashed`, `absent`, `server_deleted`) are forgotten at once with their queued uploads, since
/// nothing is left to sync; those it holds keep their state and image id and get the time as
/// `local_deleted_ms` (a mark is set once). An asset the app was removing itself ([`start_freeing`]) is
/// forgotten whatever its state: the person did not delete it. Returns how many resources were marked.
///
/// # Errors
///
/// A SQLite error.
pub fn phone_deleted(
    conn: &Connection,
    local_refs: &[String],
    now_ms: i64,
) -> Result<u64, StoreError> {
    if local_refs.is_empty() {
        return Ok(0);
    }
    let list = ref_list(local_refs);
    forget_freed(conn, FREED_DELETED_SQL, &list)?;
    conn.execute(FORGET_DELETED_SQL, params![&list])?;
    Ok(conn.execute(MARK_DELETED_SQL, params![&list, now_ms])? as u64)
}

/// `all_local_refs` is every asset of the phone's photo library: each asset of the store that is not
/// in it was deleted from the phone, and is treated as [`phone_deleted`] does. Valid only when the
/// phone shows the whole library (under limited access an unseen asset is not a deleted one).
/// Returns how many resources were marked.
///
/// # Errors
///
/// A SQLite error.
pub fn reconcile_present(
    conn: &Connection,
    all_local_refs: &[String],
    now_ms: i64,
) -> Result<u64, StoreError> {
    let list = ref_list(all_local_refs);
    forget_freed(conn, FREED_MISSING_SQL, &list)?;
    conn.execute(FORGET_MISSING_SQL, params![&list])?;
    Ok(conn.execute(MARK_MISSING_SQL, params![&list, now_ms])? as u64)
}

/// The person narrowed what is backed up: `in_scope_refs` is every asset of the new scope. An asset
/// outside it that is waiting for the server (`new`, `hashed`, `absent`, so possibly queued for
/// upload) is dropped with its queued upload, unless a session is sending it; widening the scope
/// lists it again. Returns how many resources.
///
/// # Errors
///
/// A SQLite error.
pub fn drop_outside_scope(conn: &Connection, in_scope_refs: &[String]) -> Result<u64, StoreError> {
    Ok(conn.execute(DROP_OUTSIDE_SCOPE_SQL, params![ref_list(in_scope_refs)])? as u64)
}

/// The shell is about to remove these assets from the phone itself: they join the list ([`freeing`])
/// before the system is asked, see [`phone_deleted`]. They leave it when they are forgotten or by
/// [`settle_freeing`].
///
/// # Errors
///
/// A SQLite error.
pub fn start_freeing(conn: &Connection, local_refs: &[String]) -> Result<(), StoreError> {
    conn.execute(
        "INSERT OR IGNORE INTO freeing (local_ref) SELECT value FROM rarray(?1)",
        [ref_list(local_refs)],
    )?;
    Ok(())
}

/// The assets the shell set out to remove whose end the core has not heard of.
///
/// # Errors
///
/// A SQLite error.
pub fn freeing(conn: &Connection) -> Result<Vec<String>, StoreError> {
    let mut found = conn.prepare("SELECT local_ref FROM freeing ORDER BY local_ref")?;
    let refs = found.query_map([], |row| row.get(0))?;
    Ok(refs.collect::<Result<_, _>>()?)
}

/// The shell looked which assets of [`freeing`] are still on the phone: the others are gone by its own
/// hand and are forgotten, and the list is empty again.
///
/// # Errors
///
/// A SQLite error.
pub fn settle_freeing(conn: &Connection, still_here: &[String]) -> Result<(), StoreError> {
    forget_freed(conn, FREED_MISSING_SQL, &ref_list(still_here))?;
    conn.execute("DELETE FROM freeing", [])?;
    Ok(())
}

/// Forget assets that left the phone and need no more care (the shell acted on them), with the
/// older deletion marks of the same photos ([`FORGET_OTHER_MARKS_SQL`]): two statements for the
/// whole list. Returns how many resources of `local_refs`.
///
/// # Errors
///
/// A SQLite error.
pub fn forget(conn: &Connection, local_refs: &[String]) -> Result<u64, StoreError> {
    if local_refs.is_empty() {
        return Ok(0);
    }
    let list = ref_list(local_refs);
    conn.execute(
        "DELETE FROM freeing WHERE local_ref IN rarray(?1)",
        params![&list],
    )?;
    conn.execute(FORGET_OTHER_MARKS_SQL, params![&list])?;
    Ok(conn.execute(FORGET_SQL, params![&list])? as u64)
}

/// An original the phone no longer has and the server holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeletedAsset {
    /// The asset's reference.
    pub local_ref: String,
    /// Which resource of the asset (always an original).
    pub kind: ResourceKind,
    /// The id the server holds it under.
    pub image_id: String,
    /// When the phone was found to have deleted it (milliseconds since the epoch).
    pub deleted_at_ms: i64,
    /// Whether the server's copy was verified byte for byte.
    pub verified: bool,
}

/// True for a row of `local_assets` whose image id no row still on the phone holds: an identical
/// copy, or the same file under a new id, keeps the photo on the phone.
macro_rules! no_live_copy {
    () => {
        "NOT EXISTS (SELECT 1 FROM local_assets live WHERE live.image_id = local_assets.image_id
                     AND live.local_deleted_ms IS NULL)"
    };
}
pub(super) use no_live_copy;

macro_rules! deleted_on_phone_select {
    () => {
        concat!(
            "SELECT local_ref, resource_kind, image_id, local_deleted_ms, state = 'verified'
             FROM local_assets
             WHERE local_deleted_ms IS NOT NULL
               AND resource_kind IN ('photo', 'video', 'alternate_photo')
               AND state IN ('present', 'uploaded', 'verified')
               AND ",
            no_live_copy!()
        )
    };
}

/// The first page of [`deleted_on_phone`] (`?1` limit).
pub const DELETED_ON_PHONE_FIRST_SQL: &str = concat!(
    deleted_on_phone_select!(),
    " ORDER BY local_deleted_ms, local_ref, resource_kind LIMIT ?1"
);
/// A later page of [`deleted_on_phone`] (`?1`, `?2`, `?3` the last row's time, ref and kind, `?4`
/// limit).
pub const DELETED_ON_PHONE_AFTER_SQL: &str = concat!(
    deleted_on_phone_select!(),
    " AND (local_deleted_ms, local_ref, resource_kind) > (?1, ?2, ?3)
      ORDER BY local_deleted_ms, local_ref, resource_kind LIMIT ?4"
);

fn deleted_kind(asset: &DeletedAsset) -> &str {
    asset.kind.as_str()
}

fn deleted_row(row: &Row<'_>) -> rusqlite::Result<Keyed<DeletedAsset>> {
    let (local_ref, kind, image_id, at): (String, String, Option<String>, i64) =
        (row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?);
    let verified: bool = row.get(4)?;
    let Some(kind) = ResourceKind::parse(&kind) else {
        return Ok(Err(StoreError::Unknown {
            what: "resource kind",
            value: kind,
        }));
    };
    let Some(image_id) = image_id else {
        return Ok(Err(StoreError::Unknown {
            what: "image id of a held resource",
            value: local_ref,
        }));
    };
    let key = format!("{at}{SEP}{local_ref}");
    Ok(Ok((
        DeletedAsset {
            local_ref,
            kind,
            image_id,
            deleted_at_ms: at,
            verified,
        },
        key,
    )))
}

/// The originals deleted from the phone that the server holds and the phone holds under no other
/// reference, oldest deletion first, keyset-paged
/// (`after` is the `next` of the page before; the limit is held between 1 and 500).
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn deleted_on_phone(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<DeletedAsset>, StoreError> {
    let read = "deleted_on_phone";
    let Some(cursor) = after else {
        return read_page(
            conn,
            DELETED_ON_PHONE_FIRST_SQL,
            &[],
            limit,
            read,
            deleted_row,
            deleted_kind,
        );
    };
    let (key, kind) = decode(read, cursor)?;
    let bad = || invalid("cursor", cursor);
    let (at, local_ref) = key.split_once(SEP).ok_or_else(bad)?;
    let at: i64 = at.parse().map_err(|_| bad())?;
    read_page(
        conn,
        DELETED_ON_PHONE_AFTER_SQL,
        &[&at, &local_ref, &kind],
        limit,
        read,
        deleted_row,
        deleted_kind,
    )
}

/// The statement behind [`of_refs`] (`?1` the references).
pub const OF_REFS_SQL: &str = concat!(
    "SELECT ",
    "local_ref, resource_kind, modified_ms, size, created_ms, image_id, imohash,
            sha256, state, last_error, local_deleted_ms, export_attempts, export_due_at, last_code,
            original_name",
    " FROM local_assets WHERE local_ref IN rarray(?1) AND local_deleted_ms IS NULL
      ORDER BY local_ref, resource_kind"
);

/// Every resource of the listed assets that is still on the phone, by reference and kind: one
/// statement for the whole list.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn of_refs(conn: &Connection, local_refs: &[String]) -> Result<Vec<AssetRow>, StoreError> {
    if local_refs.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(OF_REFS_SQL)?;
    let rows = stmt.query_map(params![ref_list(local_refs)], from_row)?;
    rows.map(|row| row?).collect()
}
