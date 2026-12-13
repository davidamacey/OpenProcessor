//! The counts a device report carries (`INTERFACE.md` section 9): what is backed up, what the
//! server holds but has not verified, what waits and what keeps failing.

use rusqlite::Connection;

use super::StoreError;

/// Resource counts of one device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackupCounts {
    /// Resources verified byte for byte on the server.
    pub backed_up: u64,
    /// Resources the server holds that are not verified yet: uploaded (its answer came, its
    /// analysis may still run) or found present. They are not left to send, and not yet proved.
    pub on_server: u64,
    /// Resources not on the server yet: listed, hashed, checked or being sent.
    pub waiting: u64,
    /// Queued uploads that have failed at least once, and resources the shell could not export.
    pub failed: u64,
}

/// The counts, from the indexed `state` column and the upload queue. A resource the person erased
/// on the server is neither backed up nor waiting; one deleted from the phone is not waiting (its
/// verified copy is still backed up) and is not counted as on the server unverified.
///
/// # Errors
///
/// A SQLite error.
pub fn backup_counts(conn: &Connection) -> Result<BackupCounts, StoreError> {
    let (backed_up, on_server, waiting): (i64, i64, i64) = conn.query_row(
        "SELECT COALESCE(SUM(state = 'verified'), 0),
                COALESCE(SUM(state IN ('uploaded', 'present') AND local_deleted_ms IS NULL), 0),
                COALESCE(SUM(state NOT IN ('verified', 'server_deleted', 'uploaded', 'present')
                             AND local_deleted_ms IS NULL), 0)
         FROM local_assets",
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    let failed: i64 = conn.query_row(
        "SELECT (SELECT COUNT(*) FROM uploads WHERE state = 'queued' AND attempts > 0)
              + (SELECT COUNT(*) FROM local_assets WHERE state = 'new' AND export_attempts > 0)",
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
