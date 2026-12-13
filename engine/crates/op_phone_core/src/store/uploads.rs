//! The upload queue: one row per resource to send, with the back-off of its retries.

use rusqlite::{Connection, OptionalExtension, params};

use super::StoreError;
use super::assets::{AssetKey, ResourceKind, UploadRole, ref_list};

/// The first retry waits this many seconds; each failure doubles it.
pub const BACKOFF_BASE_SECS: i64 = 30;
/// A retry never waits longer than this.
pub const BACKOFF_CAP_SECS: i64 = 3600;

/// How long to wait after `attempts` failures (`attempts >= 1`): 30 s, 60 s, 120 s and so on,
/// capped at one hour.
#[must_use]
pub fn backoff_secs(attempts: u32) -> i64 {
    let doublings = attempts.saturating_sub(1).min(20);
    (BACKOFF_BASE_SECS << doublings).min(BACKOFF_CAP_SECS)
}

/// Where an upload is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadState {
    /// Waiting for its turn (or for its back-off to pass).
    Queued,
    /// The shell's session is sending it.
    InFlight,
    /// Sent and accepted.
    Done,
}

impl UploadState {
    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "queued" => Self::Queued,
            "in_flight" => Self::InFlight,
            "done" => Self::Done,
            _ => return None,
        })
    }
}

/// A stored upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadRow {
    /// The resource it sends.
    pub key: AssetKey,
    /// Where it is.
    pub state: UploadState,
    /// How many times it failed.
    pub attempts: u32,
    /// Seconds since the epoch before which it is not tried again.
    pub next_attempt_at: i64,
    /// The last failure's sentence or text.
    pub last_error: Option<String>,
    /// The last failure's code: `offline`, `server` or the server's refusal code.
    pub last_code: Option<String>,
}

/// An upload that may start now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DueUpload {
    /// The resource to send.
    pub key: AssetKey,
    /// Its role (`OP-Role`).
    pub role: UploadRole,
    /// Its size in bytes.
    pub size: u64,
    /// Its image id as the core derived it.
    pub image_id: String,
    /// Its SHA-256 in hex (`OP-Sha256`).
    pub sha256: String,
    /// For a member, the image id of its original (`OP-Of`).
    pub of_image_id: Option<String>,
    /// How many times it failed before.
    pub attempts: u32,
    /// The name the platform gave the resource (`OP-Name`).
    pub original_name: Option<String>,
}

/// Put a resource in the queue (again): queued, no failures, due now.
///
/// # Errors
///
/// A SQLite error.
pub fn enqueue(conn: &Connection, key: &AssetKey) -> Result<(), StoreError> {
    conn.execute(
        "INSERT INTO uploads (local_ref, resource_kind, state) VALUES (?1, ?2, 'queued')
         ON CONFLICT (local_ref, resource_kind) DO UPDATE SET
             state = 'queued', attempts = 0, next_attempt_at = 0, last_error = NULL",
        params![key.local_ref, key.kind.as_str()],
    )?;
    Ok(())
}

/// One upload.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn get(conn: &Connection, key: &AssetKey) -> Result<Option<UploadRow>, StoreError> {
    let row = conn
        .query_row(
            "SELECT state, attempts, next_attempt_at, last_error, last_code FROM uploads
             WHERE local_ref = ?1 AND resource_kind = ?2",
            params![key.local_ref, key.kind.as_str()],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, u32>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                ))
            },
        )
        .optional()?;
    row.map(
        |(state, attempts, next_attempt_at, last_error, last_code)| {
            let state = UploadState::parse(&state).ok_or(StoreError::Unknown {
                what: "upload state",
                value: state,
            })?;
            Ok(UploadRow {
                key: key.clone(),
                state,
                attempts,
                next_attempt_at,
                last_error,
                last_code,
            })
        },
    )
    .transpose()
}

/// Set the state of a queued or running upload.
///
/// # Errors
///
/// A SQLite error.
pub fn set_state(conn: &Connection, key: &AssetKey, state: UploadState) -> Result<(), StoreError> {
    let word = match state {
        UploadState::Queued => "queued",
        UploadState::InFlight => "in_flight",
        UploadState::Done => "done",
    };
    conn.execute(
        "UPDATE uploads SET state = ?3 WHERE local_ref = ?1 AND resource_kind = ?2",
        params![key.local_ref, key.kind.as_str(), word],
    )?;
    Ok(())
}

/// Record a failure: back to the queue, one more attempt, due after the back-off, with the code
/// that names it (`offline`, `server` or the server's refusal code) and the sentence or text that
/// goes with it. Returns when.
///
/// # Errors
///
/// A SQLite error.
pub fn record_failure(
    conn: &Connection,
    key: &AssetKey,
    now: i64,
    code: &str,
    error: Option<&str>,
) -> Result<i64, StoreError> {
    record_failure_after(conn, key, now, code, error, None)
}

/// [`record_failure`] for an answer that asked the phone to wait `retry_after` seconds
/// (`Retry-After`, RFC 9110 section 10.2.3): it is tried again after the longer of that and the
/// back-off, never after more than [`BACKOFF_CAP_SECS`].
///
/// # Errors
///
/// A SQLite error.
pub fn record_failure_after(
    conn: &Connection,
    key: &AssetKey,
    now: i64,
    code: &str,
    error: Option<&str>,
    retry_after: Option<u64>,
) -> Result<i64, StoreError> {
    let attempts: u32 = conn.query_row(
        "SELECT attempts FROM uploads WHERE local_ref = ?1 AND resource_kind = ?2",
        params![key.local_ref, key.kind.as_str()],
        |row| row.get(0),
    )?;
    let attempts = attempts.saturating_add(1);
    let asked = retry_after.map_or(0, |s| i64::try_from(s).unwrap_or(i64::MAX));
    let wait = backoff_secs(attempts).max(asked).min(BACKOFF_CAP_SECS);
    let due = now.saturating_add(wait);
    conn.execute(
        "UPDATE uploads SET state = 'queued', attempts = ?3, next_attempt_at = ?4, last_code = ?5,
                            last_error = ?6
         WHERE local_ref = ?1 AND resource_kind = ?2",
        params![key.local_ref, key.kind.as_str(), attempts, due, code, error],
    )?;
    Ok(due)
}

/// Put an upload back in the queue to wait, not to retry: due at `due`, with its attempts and its
/// last failure as they were. It is what a clip does while the server does not know its still yet,
/// and what any upload does while the server asks the phone to slow down.
///
/// # Errors
///
/// A SQLite error.
pub fn defer(conn: &Connection, key: &AssetKey, due: i64) -> Result<(), StoreError> {
    conn.execute(
        "UPDATE uploads SET state = 'queued', next_attempt_at = ?3
         WHERE local_ref = ?1 AND resource_kind = ?2",
        params![key.local_ref, key.kind.as_str(), due],
    )?;
    Ok(())
}

/// Put the in-flight uploads the shell's session no longer holds back in the queue (`?1` the
/// uploads it still holds, each as `"<kind>:<local_ref>"`). It is not a failure: nothing is counted
/// and nothing waits. The `uploads_due` index finds the in-flight rows; the list is read once.
pub const RESET_STALE_IN_FLIGHT_SQL: &str = "UPDATE uploads SET state = 'queued'
     WHERE state = 'in_flight' AND resource_kind || ':' || local_ref NOT IN rarray(?1)";

/// An in-flight upload belongs to the shell's session (a background `URLSession` on iOS). When the
/// app was force-quit the system cancels that session's tasks and the core is never told, so the
/// row stays `in_flight` and no plan lists it again. `live` names the uploads the session still
/// holds (`"<kind>:<local_ref>"`); every other in-flight row goes back to `queued`, due at once,
/// with its attempts unchanged. Returns how many.
///
/// # Errors
///
/// A SQLite error.
pub fn reset_stale_in_flight(conn: &Connection, live: &[String]) -> Result<u64, StoreError> {
    Ok(conn.execute(RESET_STALE_IN_FLIGHT_SQL, [ref_list(live)])? as u64)
}

/// The statement of [`due`] (`?1` the time, `?2` the limit), public so a test can ask SQLite for
/// its query plan.
pub const DUE_SQL: &str =
    "SELECT a.local_ref, a.resource_kind, a.size, a.image_id, a.sha256, u.attempts,
                o.image_id, a.original_name
         FROM uploads u
         JOIN local_assets a ON a.local_ref = u.local_ref AND a.resource_kind = u.resource_kind
         LEFT JOIN local_assets o ON o.local_ref = a.local_ref
                                 AND o.resource_kind IN ('photo', 'video')
         WHERE u.state = 'queued' AND u.next_attempt_at <= ?1 AND a.state = 'absent'
           AND a.local_deleted_ms IS NULL
           AND (a.resource_kind IN ('photo', 'video', 'alternate_photo')
                OR o.state IN ('present', 'uploaded', 'verified'))
         ORDER BY a.resource_kind NOT IN ('photo', 'video', 'alternate_photo'),
                  a.created_ms DESC, a.local_ref DESC, a.resource_kind DESC
         LIMIT ?2";

/// The queued uploads that are due at `now`, originals before members, newest capture first (as Google Photos and
/// Immich do: what was just taken is backed up first). A
/// member (a Live Photo's clip, an edit) is listed only once the server holds its original: the
/// original's upload finished with a 201 (`uploaded`, `verified`), or the library already had it
/// (`present`). A hashed original has an image id too, but a member sent before the server
/// accepted it is refused with `upload_original_unknown`. A member is never listed when its asset
/// was erased on the server.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`].
pub fn due(conn: &Connection, now: i64, limit: usize) -> Result<Vec<DueUpload>, StoreError> {
    let mut stmt = conn.prepare(DUE_SQL)?;
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows = stmt.query_map(params![now, limit], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<i64>>(2)?,
            row.get::<_, Option<String>>(3)?,
            row.get::<_, Option<String>>(4)?,
            row.get::<_, u32>(5)?,
            row.get::<_, Option<String>>(6)?,
            row.get::<_, Option<String>>(7)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (local_ref, kind, size, image_id, sha256, attempts, original, original_name) = row?;
        let kind = ResourceKind::parse(&kind).ok_or(StoreError::Unknown {
            what: "resource kind",
            value: kind,
        })?;
        let (Some(image_id), Some(sha256), Some(size)) = (image_id, sha256, size) else {
            continue;
        };
        let role = kind.role();
        out.push(DueUpload {
            key: AssetKey { local_ref, kind },
            role,
            size: u64::try_from(size).unwrap_or(0),
            image_id,
            sha256,
            of_image_id: (role != UploadRole::Original).then_some(original).flatten(),
            attempts,
            original_name,
        });
    }
    Ok(out)
}
