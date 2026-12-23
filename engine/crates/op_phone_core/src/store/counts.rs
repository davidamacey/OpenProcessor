//! The counts a device report carries (`INTERFACE.md` section 9): what is backed up, what the
//! server holds but has not verified, what waits and what keeps failing. They count photos and
//! videos, not files: a Live Photo is a still and a clip, an edited photo two to four files.

use rusqlite::Connection;

use super::StoreError;

/// The photos and videos of one device, each in one of the first three counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackupCounts {
    /// Every file is verified byte for byte on the server.
    pub backed_up: u64,
    /// The server holds every file and at least one is not verified yet: uploaded (its answer
    /// came, its analysis may still run) or found present. Not left to send, and not yet proved.
    pub on_server: u64,
    /// At least one file is not on the server yet: listed, hashed, checked or being sent.
    pub waiting: u64,
    /// A queued upload has failed at least once, or the shell could not export a file. These are
    /// among `waiting`.
    pub failed: u64,
}

/// The photos by the file furthest behind, read in primary-key order.
pub const COUNTS_SQL: &str = "
    SELECT COALESCE(SUM(NOT waits AND NOT held AND verified), 0),
           COALESCE(SUM(NOT waits AND held), 0),
           COALESCE(SUM(waits), 0)
    FROM (SELECT MAX(state = 'verified') AS verified,
                 MAX(state IN ('uploaded', 'present') AND local_deleted_ms IS NULL) AS held,
                 MAX(state NOT IN ('verified', 'server_deleted', 'uploaded', 'present')
                     AND local_deleted_ms IS NULL) AS waits
          FROM local_assets GROUP BY local_ref)";

/// The counts, from the `state` column and the upload queue. A file the person erased on the
/// server is neither backed up nor waiting; one deleted from the phone is not waiting (its
/// verified copy is still backed up) and is not counted as on the server unverified.
///
/// # Errors
///
/// A SQLite error.
pub fn backup_counts(conn: &Connection) -> Result<BackupCounts, StoreError> {
    let (backed_up, on_server, waiting): (i64, i64, i64) =
        conn.query_row(COUNTS_SQL, [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
    let failed: i64 = conn.query_row(
        "SELECT COUNT(*) FROM (
             SELECT local_ref FROM uploads WHERE state = 'queued' AND attempts > 0
             UNION
             SELECT local_ref FROM local_assets WHERE state = 'new' AND export_attempts > 0)",
        [],
        |row| row.get(0),
    )?;
    Ok(BackupCounts {
        backed_up: u64::try_from(backed_up).unwrap_or(0),
        on_server: u64::try_from(on_server).unwrap_or(0),
        waiting: u64::try_from(waiting).unwrap_or(0),
        failed: u64::try_from(failed).unwrap_or(0),
    })
}
