//! The albums the feed sent and which photos sit in them.

use rusqlite::{Connection, OptionalExtension, Row, params};

use super::StoreError;
use crate::wire::{AlbumMemberRow, AlbumRow};

/// Insert or replace one album.
///
/// # Errors
///
/// A SQLite error.
pub fn upsert_album(conn: &Connection, album: &AlbumRow) -> Result<(), StoreError> {
    conn.execute(
        "INSERT INTO albums (album_id, name, cover_image_id, count, sort, updated)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT (album_id) DO UPDATE SET
             name = excluded.name, cover_image_id = excluded.cover_image_id,
             count = excluded.count, sort = excluded.sort, updated = excluded.updated",
        params![
            album.album_id,
            album.name,
            album.cover_image_id,
            album.count,
            album.sort,
            album.updated
        ],
    )?;
    Ok(())
}

/// Remove an album and its memberships; true when the album was there.
///
/// # Errors
///
/// A SQLite error.
pub fn delete_album(conn: &Connection, album_id: &str) -> Result<bool, StoreError> {
    conn.execute("DELETE FROM album_members WHERE album_id = ?1", [album_id])?;
    Ok(conn.execute("DELETE FROM albums WHERE album_id = ?1", [album_id])? > 0)
}

/// The columns [`album_from_row`] reads, in its order.
macro_rules! album_columns {
    () => {
        "album_id, name, cover_image_id, count, sort, updated"
    };
}
pub(super) use album_columns;

pub(super) fn album_from_row(row: &Row<'_>) -> rusqlite::Result<AlbumRow> {
    Ok(AlbumRow {
        album_id: row.get(0)?,
        name: row.get(1)?,
        cover_image_id: row.get(2)?,
        count: row.get(3)?,
        sort: row.get(4)?,
        updated: row.get(5)?,
    })
}

/// One album by id.
///
/// # Errors
///
/// A SQLite error.
pub fn get_album(conn: &Connection, album_id: &str) -> Result<Option<AlbumRow>, StoreError> {
    Ok(conn
        .query_row(
            concat!(
                "SELECT ",
                album_columns!(),
                " FROM albums WHERE album_id = ?1"
            ),
            [album_id],
            album_from_row,
        )
        .optional()?)
}

/// Insert or replace one membership.
///
/// # Errors
///
/// A SQLite error.
pub fn upsert_member(conn: &Connection, member: &AlbumMemberRow) -> Result<(), StoreError> {
    conn.execute(
        "INSERT INTO album_members (album_id, image_id, position) VALUES (?1, ?2, ?3)
         ON CONFLICT (album_id, image_id) DO UPDATE SET position = excluded.position",
        params![member.album_id, member.image_id, member.position],
    )?;
    Ok(())
}

/// Remove one membership; true when it was there.
///
/// # Errors
///
/// A SQLite error.
pub fn delete_member(
    conn: &Connection,
    album_id: &str,
    image_id: &str,
) -> Result<bool, StoreError> {
    Ok(conn.execute(
        "DELETE FROM album_members WHERE album_id = ?1 AND image_id = ?2",
        [album_id, image_id],
    )? > 0)
}

/// Remove every membership of a photo (its delete line); returns how many.
///
/// # Errors
///
/// A SQLite error.
pub fn delete_members_of_photo(conn: &Connection, image_id: &str) -> Result<usize, StoreError> {
    Ok(conn.execute("DELETE FROM album_members WHERE image_id = ?1", [image_id])?)
}
