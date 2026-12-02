//! Bring a database to [`CURRENT_VERSION`], one script per version, each in one transaction.

use rusqlite::Connection;

use super::StoreError;
use super::schema::{CURRENT_VERSION, MIGRATIONS};

/// Read `user_version` and apply every script from there up to the current version.
///
/// # Errors
///
/// [`StoreError::NewerThanApp`] when the file was written by a newer app (an older app must not
/// guess at tables it does not know), or any SQLite error.
pub fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
    let found: u32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if found > CURRENT_VERSION {
        return Err(StoreError::NewerThanApp {
            found,
            supported: CURRENT_VERSION,
        });
    }
    for version in found..CURRENT_VERSION {
        let tx = conn.transaction()?;
        tx.execute_batch(MIGRATIONS[version as usize])?;
        tx.pragma_update(None, "user_version", version + 1)?;
        tx.commit()?;
    }
    Ok(())
}
