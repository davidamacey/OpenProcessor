//! What is left to back up, read from the local queue alone (no server, so the same offline): the
//! totals the status card shows and the files behind them, keyset-paged by resource.
//!
//! "Left" is what [`super::counts::backup_counts`] calls waiting: not on the server yet (neither
//! verified nor uploaded nor found present), not erased on the server and not deleted from the
//! phone, so the card's count and the list are one set. A resource's
//! size is known from the platform or, failing that, from the hash; before either it is `None`, and
//! the totals say how many have none so the shell can say "at least".

use rusqlite::{Connection, Row};

use super::StoreError;
use super::assets::ResourceKind;
use super::browse::{Keyed, Page, decode, invalid, read_page};

/// The resources left to back up, their size and how many have no size yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaitingTotals {
    /// Photos and videos with a file left (the count of `backup_counts`).
    pub count: u64,
    /// The sum of the sizes that are known.
    pub bytes: u64,
    /// Resources whose size is not known yet (PhotoKit gives none before a resource is read).
    pub unsized_count: u64,
}

/// One resource left to back up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaitingItem {
    /// The asset's reference.
    pub local_ref: String,
    /// Which resource of the asset.
    pub kind: ResourceKind,
    /// Creation time, milliseconds since the epoch.
    pub created_ms: i64,
    /// Size in bytes, when known.
    pub size: Option<u64>,
}

/// The totals of [`waiting_totals`].
pub const WAITING_TOTALS_SQL: &str = concat!(
    "SELECT COUNT(*), COALESCE(SUM(bytes), 0), COALESCE(SUM(unsized), 0)
     FROM (SELECT SUM(size) AS bytes, SUM(size IS NULL) AS unsized
           FROM local_assets WHERE ",
    "state NOT IN ('verified', 'server_deleted', 'uploaded', 'present') AND local_deleted_ms IS NULL",
    " GROUP BY local_ref)"
);

/// The first page of [`waiting`] (`?1` limit).
pub const WAITING_FIRST_SQL: &str = concat!(
    "SELECT local_ref, resource_kind, created_ms, size FROM local_assets WHERE ",
    "state NOT IN ('verified', 'server_deleted', 'uploaded', 'present') AND local_deleted_ms IS NULL",
    " ORDER BY local_ref, resource_kind LIMIT ?1"
);

/// A later page of [`waiting`] (`?1` and `?2` the last row's reference and kind, `?3` limit).
pub const WAITING_AFTER_SQL: &str = concat!(
    "SELECT local_ref, resource_kind, created_ms, size FROM local_assets WHERE ",
    "state NOT IN ('verified', 'server_deleted', 'uploaded', 'present') AND local_deleted_ms IS NULL",
    " AND (local_ref, resource_kind) > (?1, ?2) ORDER BY local_ref, resource_kind LIMIT ?3"
);

/// How many resources are left, how many bytes of them are known and how many have no size yet.
///
/// # Errors
///
/// A SQLite error.
pub fn waiting_totals(conn: &Connection) -> Result<WaitingTotals, StoreError> {
    let (count, bytes, unsized_count): (i64, i64, i64) =
        conn.query_row(WAITING_TOTALS_SQL, [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
    Ok(WaitingTotals {
        count: u64::try_from(count).unwrap_or(0),
        bytes: u64::try_from(bytes).unwrap_or(0),
        unsized_count: u64::try_from(unsized_count).unwrap_or(0),
    })
}

fn from_row(row: &Row<'_>) -> rusqlite::Result<Keyed<WaitingItem>> {
    let kind: String = row.get(1)?;
    let Some(kind) = ResourceKind::parse(&kind) else {
        return Ok(Err(StoreError::Unknown {
            what: "resource kind",
            value: kind,
        }));
    };
    let local_ref: String = row.get(0)?;
    let size: Option<i64> = row.get(3)?;
    Ok(Ok((
        WaitingItem {
            local_ref: local_ref.clone(),
            kind,
            created_ms: row.get(2)?,
            size: size.map(|bytes| u64::try_from(bytes).unwrap_or(0)),
        },
        local_ref,
    )))
}

fn item_kind(item: &WaitingItem) -> &str {
    item.kind.as_str()
}

/// The resources left to back up by reference and kind, a page at a time (`after` is the `next` of
/// the page before; the limit is held between 1 and 500).
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn waiting(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<WaitingItem>, StoreError> {
    let read = "waiting";
    let Some(cursor) = after else {
        return read_page(
            conn,
            WAITING_FIRST_SQL,
            &[],
            limit,
            read,
            from_row,
            item_kind,
        );
    };
    let (local_ref, kind) = decode(read, cursor)?;
    ResourceKind::parse(kind).ok_or_else(|| invalid("cursor", cursor))?;
    read_page(
        conn,
        WAITING_AFTER_SQL,
        &[&local_ref, &kind],
        limit,
        read,
        from_row,
        item_kind,
    )
}
