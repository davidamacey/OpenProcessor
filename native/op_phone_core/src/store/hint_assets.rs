//! The photos the on-device reader has not read yet: backed-up assets still on the phone, oldest
//! first, and the mark that says an asset was read.
//!
//! The reader (the shell's Vision or ML Kit calls) reads each photo once. An asset qualifies when its
//! original still (`photo`) is on the server (`present`, `uploaded` or `verified`), the phone has not deleted it
//! and no reading has been recorded for it. The list is keyset-paged over the partial index
//! `local_assets_unhinted`, whose key is also the order, so a page costs the rows it holds. A changed
//! file is a new photo to the server (a new image id), so the file's change clears its mark
//! (`assets::upsert`).

use rusqlite::{Connection, Row, params};

use super::StoreError;
use super::assets::ref_list;
use super::browse::{Keyed, Page, decode, invalid, read_page};

/// A backed-up asset the reader has not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadedAsset {
    /// The asset's reference on the phone.
    pub local_ref: String,
    /// The id the server holds its original under: the readings are sent for it.
    pub image_id: String,
}

macro_rules! unhinted_select {
    () => {
        "SELECT local_ref, image_id, created_ms FROM local_assets INDEXED BY local_assets_unhinted
         WHERE resource_kind = 'photo' AND hinted_ms IS NULL AND local_deleted_ms IS NULL
           AND image_id IS NOT NULL AND state IN ('present', 'uploaded', 'verified')"
    };
}

/// The first page of [`uploaded_assets`] (`?1` limit). `INDEXED BY` because the partial index is the
/// one made for this read (<https://www.sqlite.org/lang_indexedby.html>); a change to the terms
/// that the index cannot serve fails when the statement is prepared, not as a slow read.
pub const UNHINTED_FIRST_SQL: &str = concat!(
    unhinted_select!(),
    " ORDER BY created_ms, local_ref LIMIT ?1"
);

/// A later page (`?1` and `?2` the last row's creation time and reference, `?3` limit).
pub const UNHINTED_AFTER_SQL: &str = concat!(
    unhinted_select!(),
    " AND (created_ms, local_ref) > (?1, ?2) ORDER BY created_ms, local_ref LIMIT ?3"
);

fn asset_row(row: &Row<'_>) -> rusqlite::Result<Keyed<UploadedAsset>> {
    let created_ms: i64 = row.get(2)?;
    Ok(Ok((
        UploadedAsset {
            local_ref: row.get(0)?,
            image_id: row.get(1)?,
        },
        created_ms.to_string(),
    )))
}

fn asset_ref(asset: &UploadedAsset) -> &str {
    &asset.local_ref
}

/// The assets whose original is on the server, still on the phone and not read yet, oldest first.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn uploaded_assets(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<UploadedAsset>, StoreError> {
    let read = "unhinted";
    let Some(cursor) = after else {
        return read_page(
            conn,
            UNHINTED_FIRST_SQL,
            &[],
            limit,
            read,
            asset_row,
            asset_ref,
        );
    };
    let (key, local_ref) = decode(read, cursor)?;
    let created: i64 = key.parse().map_err(|_| invalid("cursor", cursor))?;
    read_page(
        conn,
        UNHINTED_AFTER_SQL,
        &[&created, &local_ref],
        limit,
        read,
        asset_row,
        asset_ref,
    )
}

/// Mark the originals of these assets as read (`?1` the references, `?2` the time).
pub const MARK_HINTED_SQL: &str = "UPDATE local_assets SET hinted_ms = ?2
     WHERE local_ref IN rarray(?1) AND resource_kind = 'photo' AND hinted_ms IS NULL";

/// Record that the reader read these assets; returns how many were marked. An asset is marked once:
/// a second call changes nothing.
///
/// # Errors
///
/// A SQLite error.
pub fn mark_hinted(
    conn: &Connection,
    local_refs: &[String],
    now_ms: i64,
) -> Result<u64, StoreError> {
    if local_refs.is_empty() {
        return Ok(0);
    }
    let changed = conn.execute(MARK_HINTED_SQL, params![ref_list(local_refs), now_ms])?;
    Ok(u64::try_from(changed).unwrap_or(0))
}
