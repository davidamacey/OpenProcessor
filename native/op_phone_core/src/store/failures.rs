//! The failures the person is shown: resources the shell could not export and uploads that were
//! refused or kept failing, in one list, keyset-paged by resource.
//!
//! The list is the union of two partial indexes (`local_assets_export_failed`, `uploads_failed`).
//! A resource is in at most one stage: an export failure is a resource still `new`, an upload
//! failure one that was exported and hashed. The sentence is the shell's own for an export failure,
//! the server's served message for a refusal, and none for `offline` and `server`, whose words are
//! the shell's chrome (`INTERFACE.md` section 13, rule 5).

use rusqlite::{Connection, Row};

use super::StoreError;
use super::assets::ResourceKind;
use super::browse::{Keyed, Page, decode, invalid, read_page};

/// Which step of the backup a failure belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureStage {
    /// The shell could not export the resource to a file.
    Export,
    /// The upload failed or was refused.
    Upload,
}

/// One failing resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// The asset's reference.
    pub local_ref: String,
    /// Which resource of the asset.
    pub kind: ResourceKind,
    /// Where it failed.
    pub stage: FailureStage,
    /// Why: the shell's code for an export, `offline`, `server` or the server's refusal code.
    pub code: String,
    /// The words to show, when there are any.
    pub sentence: Option<String>,
    /// How many times it failed.
    pub attempts: u32,
    /// Seconds since the epoch before which it is not tried again.
    pub retry_at: i64,
}

macro_rules! failure_arms {
    ($filter:literal) => {
        concat!(
            "SELECT local_ref, resource_kind, 0, last_code, last_error, export_attempts, export_due_at
             FROM local_assets WHERE export_attempts > 0", $filter,
            " UNION ALL
             SELECT local_ref, resource_kind, 1, last_code, last_error, attempts, next_attempt_at
             FROM uploads WHERE attempts > 0", $filter,
            " ORDER BY local_ref, resource_kind LIMIT "
        )
    };
}

/// The first page of [`failures`] (`?1` limit).
pub const FAILURES_FIRST_SQL: &str = concat!(failure_arms!(""), "?1");
/// A later page of [`failures`] (`?1` and `?2` the last row's reference and kind, `?3` limit).
pub const FAILURES_AFTER_SQL: &str = concat!(
    failure_arms!(" AND (local_ref, resource_kind) > (?1, ?2)"),
    "?3"
);

fn from_row(row: &Row<'_>) -> rusqlite::Result<Keyed<Failure>> {
    let kind: String = row.get(1)?;
    let Some(kind) = ResourceKind::parse(&kind) else {
        return Ok(Err(StoreError::Unknown {
            what: "resource kind",
            value: kind,
        }));
    };
    let stage = if row.get::<_, i64>(2)? == 0 {
        FailureStage::Export
    } else {
        FailureStage::Upload
    };
    // A failure recorded before codes existed has none.
    let code = row
        .get::<_, Option<String>>(3)?
        .unwrap_or_else(|| "unknown".to_owned());
    let words: Option<String> = row.get(4)?;
    let sentence = match (stage, code.as_str()) {
        (FailureStage::Upload, "offline" | "server" | "unknown") => None,
        _ => words,
    };
    let local_ref: String = row.get(0)?;
    Ok(Ok((
        Failure {
            local_ref: local_ref.clone(),
            kind,
            stage,
            code,
            sentence,
            attempts: row.get(5)?,
            retry_at: row.get(6)?,
        },
        local_ref,
    )))
}

fn failure_kind(failure: &Failure) -> &str {
    failure.kind.as_str()
}

/// The failing resources by reference and kind, a page at a time (`after` is the `next` of the page
/// before; the limit is held between 1 and 500).
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn failures(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<Failure>, StoreError> {
    let read = "failures";
    let Some(cursor) = after else {
        return read_page(
            conn,
            FAILURES_FIRST_SQL,
            &[],
            limit,
            read,
            from_row,
            failure_kind,
        );
    };
    let (local_ref, kind) = decode(read, cursor)?;
    ResourceKind::parse(kind).ok_or_else(|| invalid("cursor", cursor))?;
    read_page(
        conn,
        FAILURES_AFTER_SQL,
        &[&local_ref, &kind],
        limit,
        read,
        from_row,
        failure_kind,
    )
}
