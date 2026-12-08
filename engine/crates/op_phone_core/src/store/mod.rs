//! The phone's SQLite store: what the feed sent, what the shell exported and what the planner
//! decided. One file, opened in WAL mode (<https://www.sqlite.org/wal.html>) so a read never
//! waits for a write; the schema is versioned by `user_version` ([`schema`], [`migrate`]).

use std::path::Path;

use rusqlite::{Connection, OpenFlags, Transaction};

pub mod albums;
pub mod assets;
pub mod browse;
pub mod checkpoints;
pub mod counts;
pub mod failures;
pub mod hint_assets;
pub mod hints;
pub mod migrate;
pub mod own_copy;
pub mod photos;
pub mod schema;
pub mod shared;
pub mod space;
pub mod uploads;
pub mod waiting;

/// Why a store call failed.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// SQLite refused the statement.
    #[error("the store failed: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// The file's `user_version` is above what this app knows.
    #[error("the store is version {found}, this app reads up to {supported}")]
    NewerThanApp {
        /// The version in the file.
        found: u32,
        /// The newest version this app can open.
        supported: u32,
    },
    /// A stored word is not one this app wrote.
    #[error("the store holds an unknown {what}: {value}")]
    Unknown {
        /// What kind of word.
        what: &'static str,
        /// The value found.
        value: String,
    },
    /// A migration left rows that break a foreign key (`PRAGMA foreign_key_check`).
    #[error("the migration to version {version} left rows that break a foreign key")]
    Integrity {
        /// The version being migrated to.
        version: u32,
    },
    /// A value the caller passed (a cursor, a month) is not one this app gave or accepts.
    #[error("not a valid {what}: {value:?}")]
    Invalid {
        /// What kind of value.
        what: &'static str,
        /// The value given.
        value: String,
    },
}

/// A second, read-only connection to the store's file (`SQLITE_OPEN_READ_ONLY`). In WAL mode it reads
/// the last committed state while the writer writes
/// (<https://www.sqlite.org/wal.html>: readers do not block the writer, the writer does not block
/// readers), so a screen's read never waits for the sync engine's page.
#[derive(Debug)]
pub struct Reader {
    conn: Connection,
}

impl Reader {
    /// The connection, for reads.
    #[must_use]
    pub fn conn(&self) -> &Connection {
        &self.conn
    }
}

/// The open database.
#[derive(Debug)]
pub struct Store {
    conn: Connection,
}

impl Store {
    /// Open (and create) the store at `path`, in WAL mode, migrated to the current version.
    ///
    /// # Errors
    ///
    /// Any SQLite error, or [`StoreError::NewerThanApp`].
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let conn = Connection::open(path)?;
        conn.pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get::<_, String>(0))?;
        Self::prepare(conn)
    }

    /// An in-memory store (tests and the stub transport).
    ///
    /// # Errors
    ///
    /// Any SQLite error.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        Self::prepare(Connection::open_in_memory()?)
    }

    fn prepare(mut conn: Connection) -> Result<Self, StoreError> {
        conn.pragma_update(None, "foreign_keys", true)?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        // `rarray(?)`: a list of references bound once (<https://docs.rs/rusqlite/0.43.0/rusqlite/vtab/array/>).
        rusqlite::vtab::array::load_module(&conn)?;
        migrate::migrate(&mut conn)?;
        Ok(Self { conn })
    }

    /// The connection, for reads.
    #[must_use]
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Open a read-only connection to the file at `path`, which a writer has already opened and
    /// migrated ([`Store::open`]).
    ///
    /// # Errors
    ///
    /// Any SQLite error (the file is missing, or no writer has made it yet).
    pub fn open_reader(path: &Path) -> Result<Reader, StoreError> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        Ok(Reader { conn })
    }

    /// Run `work` in one transaction: committed when it returns `Ok`, rolled back otherwise.
    ///
    /// # Errors
    ///
    /// The error of `work`, or of beginning or committing.
    pub fn write<T, E>(
        &mut self,
        work: impl FnOnce(&Transaction<'_>) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<StoreError>,
    {
        let tx = self.conn.transaction().map_err(StoreError::from)?;
        let out = work(&tx)?;
        tx.commit().map_err(StoreError::from)?;
        Ok(out)
    }
}

/// Empty the tables the feed fills and the checkpoints (a reset); what the shell exported and the
/// upload queue stay.
///
/// # Errors
///
/// A SQLite error.
pub fn clear_synced(conn: &Connection) -> Result<(), StoreError> {
    for table in schema::SYNCED_TABLES {
        conn.execute(&format!("DELETE FROM {table}"), [])?;
    }
    Ok(())
}
