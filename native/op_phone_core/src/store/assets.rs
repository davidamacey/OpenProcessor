//! The local resources the shell exported and the core hashed.
//!
//! A resource is known by `(local_ref, resource_kind, modified_ms, size)`: while those are
//! unchanged its hashes are never computed again, so a full re-scan after an expired PhotoKit
//! change token reads nothing it already knows (`INTERFACE.md` section 8, item 1).

use std::rc::Rc;

use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, params};

use super::StoreError;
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

const COLUMNS: &str = "local_ref, resource_kind, modified_ms, size, created_ms, image_id, imohash,
                       sha256, state, last_error";

fn from_row(row: &Row<'_>) -> rusqlite::Result<Result<AssetRow, StoreError>> {
    let kind: String = row.get(1)?;
    let state: String = row.get(8)?;
    let size: Option<i64> = row.get(3)?;
    let Some(kind) = ResourceKind::parse(&kind) else {
        return Ok(Err(StoreError::Unknown {
            what: "resource kind",
            value: kind,
        }));
    };
    let Some(state) = AssetState::parse(&state) else {
        return Ok(Err(StoreError::Unknown {
            what: "asset state",
            value: state,
        }));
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
    }))
}

/// Take the shell's list of resources: new ones are stored as `new`, a changed one drops its
/// hashes and its queued upload and becomes `new` again, an unchanged one is left alone. An
/// asset the person erased on the server (`server_deleted`) is left as it is.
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
                                               created_ms, state)
                     VALUES (?1, ?2, ?3, ?4, ?5, 'new')",
                    params![
                        asset.key.local_ref,
                        asset.key.kind.as_str(),
                        asset.modified_ms,
                        size,
                        asset.created_ms
                    ],
                )?;
                summary.added += 1;
            }
            Some(row) if row.state == AssetState::ServerDeleted => summary.unchanged += 1,
            Some(row) if row.modified_ms == asset.modified_ms && same_size(&row, asset) => {
                if row.size.is_none() && size.is_some() {
                    conn.execute(
                        "UPDATE local_assets SET size = ?3 WHERE local_ref = ?1 AND resource_kind = ?2",
                        params![asset.key.local_ref, asset.key.kind.as_str(), size],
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
                         image_id = NULL, imohash = NULL, sha256 = NULL, state = 'new',
                         last_error = NULL, last_code = NULL, export_attempts = 0,
                         export_due_at = 0
                     WHERE local_ref = ?1 AND resource_kind = ?2",
                    params![
                        asset.key.local_ref,
                        asset.key.kind.as_str(),
                        asset.modified_ms,
                        size,
                        asset.created_ms
                    ],
                )?;
                summary.changed += 1;
            }
        }
    }
    Ok(summary)
}

/// Whether the listed size says the stored file changed: an unknown size on either side is no
/// evidence, so the modification date alone decides.
fn same_size(row: &AssetRow, asset: &LocalAsset) -> bool {
    match (row.size, asset.size) {
        (Some(stored), Some(listed)) => stored == listed,
        _ => true,
    }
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

/// Record what the core computed for a resource: `new` becomes `hashed`, and the size the hash
/// read is kept (the platform may not have said it).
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
                                 state = 'hashed', last_error = NULL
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

/// Offer an erased asset again (the person asked): its resources go back to `hashed`, to be
/// checked and uploaded like any other.
///
/// # Errors
///
/// A SQLite error.
pub fn requeue_server_deleted(conn: &Connection, local_ref: &str) -> Result<usize, StoreError> {
    Ok(conn.execute(
        "UPDATE local_assets SET state = CASE WHEN image_id IS NULL THEN 'new' ELSE 'hashed' END
         WHERE local_ref = ?1 AND state = 'server_deleted'",
        [local_ref],
    )?)
}

/// Forget assets that left the phone (the shell says they are gone).
///
/// # Errors
///
/// A SQLite error.
pub fn forget(conn: &Connection, local_refs: &[String]) -> Result<usize, StoreError> {
    let mut gone = 0;
    for local_ref in local_refs {
        gone += conn.execute("DELETE FROM local_assets WHERE local_ref = ?1", [local_ref])?;
    }
    Ok(gone)
}
