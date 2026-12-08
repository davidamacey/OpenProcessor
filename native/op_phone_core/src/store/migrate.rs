//! Bring a database to [`CURRENT_VERSION`], one script per version, each in one transaction.
//!
//! Foreign keys are switched off while the scripts run and back on afterwards, also when one fails:
//! the pragma is a no-op inside a transaction, and with it on, the `DROP TABLE` of a table rebuild
//! would cascade-delete the rows that reference it (the 12-step procedure,
//! <https://www.sqlite.org/lang_altertable.html#otheralter>). Each version then proves with
//! `PRAGMA foreign_key_check` that it left no row that breaks a key, before it commits.

use rusqlite::Connection;

use super::StoreError;
use super::schema::{CURRENT_VERSION, MIGRATIONS};

/// Read `user_version` and apply every script from there up to the current version.
///
/// # Errors
///
/// [`StoreError::NewerThanApp`] when the file was written by a newer app (an older app must not
/// guess at tables it does not know), [`StoreError::Integrity`] when a script broke a foreign key,
/// or any SQLite error.
pub fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
    let found: u32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if found > CURRENT_VERSION {
        return Err(StoreError::NewerThanApp {
            found,
            supported: CURRENT_VERSION,
        });
    }
    if found == CURRENT_VERSION {
        return Ok(());
    }
    conn.pragma_update(None, "foreign_keys", false)?;
    let applied = apply(conn, found);
    conn.pragma_update(None, "foreign_keys", true)?;
    applied
}

fn apply(conn: &mut Connection, found: u32) -> Result<(), StoreError> {
    for version in found..CURRENT_VERSION {
        let tx = conn.transaction()?;
        tx.execute_batch(MIGRATIONS[version as usize])?;
        let broken = tx.prepare("PRAGMA foreign_key_check")?.exists([])?;
        if broken {
            return Err(StoreError::Integrity {
                version: version + 1,
            });
        }
        tx.pragma_update(None, "user_version", version + 1)?;
        tx.commit()?;
    }
    Ok(())
}
