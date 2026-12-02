//! The readings the phone made and has not sent yet: one row each, oldest first.

use rusqlite::{Connection, params};

use super::StoreError;
use crate::wire_hints::{HintItem, HintKind, HintPayload};

/// A reading waiting to go, with its place in the queue.
#[derive(Debug, Clone, PartialEq)]
pub struct QueuedHint {
    /// The row's number: higher is newer. Removing a sent reading is by this number, so a newer
    /// reading that replaced it meanwhile (it has a new number) stays.
    pub seq: i64,
    /// The reading.
    pub item: HintItem,
}

/// Put a reading at the back of the queue. A waiting reading of the same photo, kind and model is
/// replaced by this one.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`] for a payload that cannot be written.
pub fn push(conn: &Connection, item: &HintItem, now_ms: i64) -> Result<(), StoreError> {
    let payload = serde_json::to_string(&item.payload).map_err(|_| StoreError::Unknown {
        what: "hint payload",
        value: item.image_id.clone(),
    })?;
    conn.execute(
        "INSERT OR REPLACE INTO hint_queue (image_id, kind, model, payload, created_ms)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            item.image_id,
            item.kind.as_str(),
            item.model,
            payload,
            now_ms
        ],
    )?;
    Ok(())
}

/// The oldest `limit` readings, oldest first.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`] for a row this app did not write.
pub fn next_batch(conn: &Connection, limit: usize) -> Result<Vec<QueuedHint>, StoreError> {
    let mut stmt = conn.prepare(
        "SELECT seq, image_id, kind, model, payload FROM hint_queue ORDER BY seq LIMIT ?1",
    )?;
    let rows = stmt.query_map([i64::try_from(limit).unwrap_or(i64::MAX)], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, String>(4)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (seq, image_id, kind, model, payload) = row?;
        let kind = HintKind::from_word(&kind).ok_or_else(|| StoreError::Unknown {
            what: "hint kind",
            value: kind,
        })?;
        let payload: HintPayload =
            serde_json::from_str(&payload).map_err(|_| StoreError::Unknown {
                what: "hint payload",
                value: image_id.clone(),
            })?;
        out.push(QueuedHint {
            seq,
            item: HintItem {
                image_id,
                kind,
                model,
                payload,
            },
        });
    }
    Ok(out)
}

/// Remove sent (or never acceptable) readings by their numbers.
///
/// # Errors
///
/// A SQLite error.
pub fn remove(conn: &Connection, seqs: &[i64]) -> Result<(), StoreError> {
    let mut stmt = conn.prepare("DELETE FROM hint_queue WHERE seq = ?1")?;
    for seq in seqs {
        stmt.execute([seq])?;
    }
    Ok(())
}

/// How many readings wait.
///
/// # Errors
///
/// A SQLite error.
pub fn pending(conn: &Connection) -> Result<u64, StoreError> {
    let count: i64 = conn.query_row("SELECT count(*) FROM hint_queue", [], |row| row.get(0))?;
    Ok(u64::try_from(count).unwrap_or(0))
}
