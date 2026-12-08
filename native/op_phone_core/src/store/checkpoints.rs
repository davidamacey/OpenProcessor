//! The last ack stored per feed kind; it only moves forward.

use rusqlite::{Connection, OptionalExtension, params};

use super::StoreError;
use crate::ack::Ack;

fn parse(text: &str) -> Result<Ack, StoreError> {
    Ack::parse(text).map_err(|_| StoreError::Unknown {
        what: "checkpoint",
        value: text.to_owned(),
    })
}

/// The stored checkpoint of `kind`.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`] for text this app did not write.
pub fn get(conn: &Connection, kind: &str) -> Result<Option<Ack>, StoreError> {
    let text: Option<String> = conn
        .query_row(
            "SELECT ack FROM checkpoints WHERE kind = ?1",
            [kind],
            |row| row.get(0),
        )
        .optional()?;
    text.as_deref().map(parse).transpose()
}

/// Every stored checkpoint, by kind.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn all(conn: &Connection) -> Result<Vec<Ack>, StoreError> {
    let mut stmt = conn.prepare("SELECT ack FROM checkpoints ORDER BY kind")?;
    let texts = stmt.query_map([], |row| row.get::<_, String>(0))?;
    texts.map(|text| parse(&text?)).collect()
}

/// Store `ack` unless the stored checkpoint of its kind is already at or past it (a replayed page
/// changes nothing). Returns the checkpoint now stored, the one to post back to the server.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn advance(conn: &Connection, ack: &Ack) -> Result<Ack, StoreError> {
    if let Some(stored) = get(conn, &ack.kind)?
        && stored >= *ack
    {
        return Ok(stored);
    }
    conn.execute(
        "INSERT INTO checkpoints (kind, ack) VALUES (?1, ?2)
         ON CONFLICT (kind) DO UPDATE SET ack = excluded.ack",
        params![ack.kind, ack.to_string()],
    )?;
    Ok(ack.clone())
}

/// Drop every checkpoint (a reset).
///
/// # Errors
///
/// A SQLite error.
pub fn clear(conn: &Connection) -> Result<(), StoreError> {
    conn.execute("DELETE FROM checkpoints", [])?;
    Ok(())
}
