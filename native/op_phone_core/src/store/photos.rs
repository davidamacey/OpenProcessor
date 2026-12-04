//! The photos the feed sent.

use rusqlite::{Connection, OptionalExtension, Row, params};

use super::StoreError;
use crate::wire::{HdrKind, Media, PhotoRow};

/// The columns [`from_row`] reads, in its order, for the photos table aliased `p`: every read of
/// photo rows selects exactly these, so there is one mapper and one list.
macro_rules! photo_columns {
    () => {
        "p.image_id, p.aspect, p.thumbhash, p.taken_local, p.taken_utc, p.favourite, p.in_timeline, \
         p.media, p.duration_s, p.stack_id, p.stack_pick, p.badges, p.alt, p.updated, p.hdr_kind, p.content_etag"
    };
}
pub(super) use photo_columns;

/// Insert or replace one photo.
///
/// # Errors
///
/// A SQLite error.
pub fn upsert(conn: &Connection, photo: &PhotoRow) -> Result<(), StoreError> {
    let badges = serde_json::to_string(&photo.badges).map_err(|_| StoreError::Unknown {
        what: "badges",
        value: photo.image_id.clone(),
    })?;
    conn.execute(
        "INSERT INTO photos (image_id, aspect, thumbhash, taken_local, taken_utc, favourite,
                             in_timeline, media, duration_s, stack_id, stack_pick, badges, alt,
                             updated, hdr_kind, content_etag)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
         ON CONFLICT (image_id) DO UPDATE SET
             aspect = excluded.aspect, thumbhash = excluded.thumbhash,
             taken_local = excluded.taken_local, taken_utc = excluded.taken_utc,
             favourite = excluded.favourite, in_timeline = excluded.in_timeline,
             media = excluded.media, duration_s = excluded.duration_s,
             stack_id = excluded.stack_id, stack_pick = excluded.stack_pick,
             badges = excluded.badges, alt = excluded.alt, updated = excluded.updated,
             hdr_kind = excluded.hdr_kind, content_etag = excluded.content_etag",
        params![
            photo.image_id,
            photo.aspect,
            photo.thumbhash,
            photo.taken_local,
            photo.taken_utc,
            photo.favourite,
            photo.in_timeline,
            photo.media.as_str(),
            photo.duration_s,
            photo.stack_id,
            photo.stack_pick,
            badges,
            photo.alt,
            photo.updated,
            photo.hdr_kind.map(HdrKind::as_str),
            photo.content_etag,
        ],
    )?;
    Ok(())
}

/// The stored `content_etag` of a photo: `None` when the photo is not held or has no etag yet.
///
/// # Errors
///
/// A SQLite error.
pub fn content_etag(conn: &Connection, image_id: &str) -> Result<Option<String>, StoreError> {
    Ok(conn
        .query_row(
            "SELECT content_etag FROM photos WHERE image_id = ?1",
            [image_id],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()?
        .flatten())
}

/// Remove a photo; true when it was there.
///
/// # Errors
///
/// A SQLite error.
pub fn delete(conn: &Connection, image_id: &str) -> Result<bool, StoreError> {
    Ok(conn.execute("DELETE FROM photos WHERE image_id = ?1", [image_id])? > 0)
}

/// One photo by id.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`] for a word this app did not write.
pub fn get(conn: &Connection, image_id: &str) -> Result<Option<PhotoRow>, StoreError> {
    conn.query_row(
        concat!(
            "SELECT ",
            photo_columns!(),
            " FROM photos p WHERE p.image_id = ?1"
        ),
        [image_id],
        from_row,
    )
    .optional()?
    .transpose()
}

/// Set one photo's favourite flag; true when the photo is held.
///
/// # Errors
///
/// A SQLite error.
pub fn set_favourite(
    conn: &Connection,
    image_id: &str,
    favourite: bool,
) -> Result<bool, StoreError> {
    Ok(conn.execute(
        "UPDATE photos SET favourite = ?2 WHERE image_id = ?1",
        params![image_id, favourite],
    )? > 0)
}

/// How many photos the store holds.
///
/// # Errors
///
/// A SQLite error.
pub fn count(conn: &Connection) -> Result<u64, StoreError> {
    let count: i64 = conn.query_row("SELECT count(*) FROM photos", [], |row| row.get(0))?;
    Ok(u64::try_from(count).unwrap_or(0))
}

pub(super) fn from_row(row: &Row<'_>) -> rusqlite::Result<Result<PhotoRow, StoreError>> {
    let media: String = row.get(7)?;
    let badges: String = row.get(11)?;
    let media = match media.as_str() {
        "photo" => Media::Photo,
        "video" => Media::Video,
        "live" => Media::Live,
        _ => {
            return Ok(Err(StoreError::Unknown {
                what: "media",
                value: media,
            }));
        }
    };
    let hdr_kind: Option<String> = row.get(14)?;
    let content_etag: Option<String> = row.get(15)?;
    let hdr_kind = match hdr_kind.as_deref() {
        None => None,
        Some("none") => Some(HdrKind::Sdr),
        Some("gain_map") => Some(HdrKind::GainMap),
        Some("pq") => Some(HdrKind::Pq),
        Some("hlg") => Some(HdrKind::Hlg),
        Some(other) => {
            return Ok(Err(StoreError::Unknown {
                what: "hdr_kind",
                value: other.to_owned(),
            }));
        }
    };
    let Ok(badges) = serde_json::from_str(&badges) else {
        return Ok(Err(StoreError::Unknown {
            what: "badges",
            value: badges,
        }));
    };
    Ok(Ok(PhotoRow {
        image_id: row.get(0)?,
        aspect: row.get(1)?,
        thumbhash: row.get(2)?,
        taken_local: row.get(3)?,
        taken_utc: row.get(4)?,
        favourite: row.get(5)?,
        in_timeline: row.get(6)?,
        media,
        duration_s: row.get(8)?,
        stack_id: row.get(9)?,
        stack_pick: row.get(10)?,
        badges,
        alt: row.get(12)?,
        updated: row.get(13)?,
        hdr_kind,
        content_etag,
    }))
}
