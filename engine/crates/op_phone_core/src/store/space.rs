//! The reads behind freeing up space and the two delete syncs: which assets of the phone the server
//! holds byte for byte, which the server has erased, and which originals the phone deleted.
//!
//! An asset is every resource of one `local_ref`; deleting it from the phone removes all of them, so
//! an asset qualifies only when every one of its resources does. Each list is keyset-paged over the
//! `local_assets_by_state` index (`state`, `created_ms`), which also gives the order, so a page costs
//! the rows it holds. The statements are `pub const` so a test reads their plans
//! (<https://www.sqlite.org/eqp.html>).

use rusqlite::{Connection, Row, params};

use super::StoreError;
use super::assets::{no_live_copy, ref_list};
use super::browse::{Keyed, Page, decode, invalid, read_page};

/// An asset of the phone that a list names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeldAsset {
    /// The asset's reference.
    pub local_ref: String,
    /// The bytes of its resources, as far as they are known (every verified one is hashed, so known).
    pub size_bytes: u64,
    /// When the asset was created, milliseconds since the epoch.
    pub created_ms: i64,
}

/// One row per asset: the row of its first original (`photo`, `video` or `alternate_photo`), so an
/// asset with no original is never listed. `$state` is the state that row is in; `$every` is an extra
/// condition on the asset's other resources.
macro_rules! asset_select {
    ($state:literal, $every:expr) => {
        concat!(
            "SELECT a.local_ref, a.created_ms,
                    (SELECT COALESCE(SUM(s.size), 0) FROM local_assets s WHERE s.local_ref = a.local_ref)
             FROM local_assets a
             WHERE a.state = '",
            $state,
            "' AND a.local_deleted_ms IS NULL
               AND a.resource_kind = (SELECT MIN(m.resource_kind) FROM local_assets m
                    WHERE m.local_ref = a.local_ref
                      AND m.resource_kind IN ('photo', 'video', 'alternate_photo'))",
            $every
        )
    };
}

macro_rules! every_resource_verified {
    () => {
        " AND NOT EXISTS (SELECT 1 FROM local_assets o WHERE o.local_ref = a.local_ref
                          AND (o.state <> 'verified' OR o.local_deleted_ms IS NOT NULL))"
    };
}

/// The first page of [`free_up_candidates`] (`?1` the cutoff, `?2` limit).
pub const FREE_UP_FIRST_SQL: &str = concat!(
    asset_select!("verified", every_resource_verified!()),
    " AND a.created_ms < ?1 ORDER BY a.created_ms, a.local_ref LIMIT ?2"
);
/// A later page of [`free_up_candidates`] (`?1` the cutoff, `?2` and `?3` the last row's creation
/// time and reference, `?4` limit).
pub const FREE_UP_AFTER_SQL: &str = concat!(
    asset_select!("verified", every_resource_verified!()),
    " AND a.created_ms < ?1 AND (a.created_ms, a.local_ref) > (?2, ?3)
      ORDER BY a.created_ms, a.local_ref LIMIT ?4"
);

/// The first page of [`deleted_on_server`] (`?1` limit). The row is the asset's first resource: the
/// server's delete marks every resource of the asset at once.
pub const DELETED_ON_SERVER_FIRST_SQL: &str = concat!(
    asset_select!("server_deleted", ""),
    " ORDER BY a.created_ms, a.local_ref LIMIT ?1"
);
/// A later page of [`deleted_on_server`] (`?1` and `?2` the last row's creation time and reference,
/// `?3` limit).
pub const DELETED_ON_SERVER_AFTER_SQL: &str = concat!(
    asset_select!("server_deleted", ""),
    " AND (a.created_ms, a.local_ref) > (?1, ?2) ORDER BY a.created_ms, a.local_ref LIMIT ?3"
);

fn asset_row(row: &Row<'_>) -> rusqlite::Result<Keyed<HeldAsset>> {
    let local_ref: String = row.get(0)?;
    let created_ms: i64 = row.get(1)?;
    let size: i64 = row.get(2)?;
    Ok(Ok((
        HeldAsset {
            local_ref,
            size_bytes: u64::try_from(size).unwrap_or(0),
            created_ms,
        },
        created_ms.to_string(),
    )))
}

fn asset_id(asset: &HeldAsset) -> &str {
    &asset.local_ref
}

fn after_of<'a>(read: &str, cursor: &'a str) -> Result<(i64, &'a str), StoreError> {
    let (created, local_ref) = decode(read, cursor)?;
    let created: i64 = created.parse().map_err(|_| invalid("cursor", cursor))?;
    Ok((created, local_ref))
}

/// The assets whose every resource the server holds byte for byte (`verified`), still on the phone and
/// created before `created_before_ms`, oldest first. `verified` is the state the last pass left: the
/// shell proves it again right before an offer ([`Backup::verify_for_deletion`](crate::backup::Backup)).
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn free_up_candidates(
    conn: &Connection,
    created_before_ms: i64,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<HeldAsset>, StoreError> {
    let read = format!("free_up:{created_before_ms}");
    let Some(cursor) = after else {
        return read_page(
            conn,
            FREE_UP_FIRST_SQL,
            &[&created_before_ms],
            limit,
            &read,
            asset_row,
            asset_id,
        );
    };
    let (created, local_ref) = after_of(&read, cursor)?;
    read_page(
        conn,
        FREE_UP_AFTER_SQL,
        &[&created_before_ms, &created, &local_ref],
        limit,
        &read,
        asset_row,
        asset_id,
    )
}

/// The assets the server has erased or trashed that are still on the phone, oldest first.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn deleted_on_server(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<HeldAsset>, StoreError> {
    let read = "deleted_on_server";
    let Some(cursor) = after else {
        return read_page(
            conn,
            DELETED_ON_SERVER_FIRST_SQL,
            &[],
            limit,
            read,
            asset_row,
            asset_id,
        );
    };
    let (created, local_ref) = after_of(read, cursor)?;
    read_page(
        conn,
        DELETED_ON_SERVER_AFTER_SQL,
        &[&created, &local_ref],
        limit,
        read,
        asset_row,
        asset_id,
    )
}

/// The statement behind [`deleted_originals`] (`?1` the references).
pub const DELETED_ORIGINALS_SQL: &str = concat!(
    "SELECT local_ref, image_id FROM local_assets
     WHERE local_ref IN rarray(?1) AND local_deleted_ms IS NOT NULL
       AND resource_kind IN ('photo', 'video', 'alternate_photo')
       AND state IN ('present', 'uploaded', 'verified') AND image_id IS NOT NULL
       AND ",
    no_live_copy!()
);

/// For each of `local_refs` the phone deleted and the server holds: the image ids of its originals,
/// as `(local_ref, image_id)` pairs. A reference the phone did not delete, or the server does not
/// hold, or whose photo the phone still has under another reference, names nothing: the core never
/// asks the server to trash what the phone still has.
///
/// # Errors
///
/// A SQLite error.
pub fn deleted_originals(
    conn: &Connection,
    local_refs: &[String],
) -> Result<Vec<(String, String)>, StoreError> {
    if local_refs.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(DELETED_ORIGINALS_SQL)?;
    let rows = stmt.query_map(params![ref_list(local_refs)], |row| {
        Ok((row.get(0)?, row.get(1)?))
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}
