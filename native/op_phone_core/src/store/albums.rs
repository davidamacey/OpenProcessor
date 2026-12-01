//! The albums the feed sent and which photos sit in them.

use rusqlite::{Connection, OptionalExtension, params};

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

/// One album by id.
///
/// # Errors
///
/// A SQLite error.
pub fn get_album(conn: &Connection, album_id: &str) -> Result<Option<AlbumRow>, StoreError> {
    Ok(conn
        .query_row(
            "SELECT album_id, name, cover_image_id, count, sort, updated FROM albums
             WHERE album_id = ?1",
            [album_id],
            |row| {
                Ok(AlbumRow {
                    album_id: row.get(0)?,
                    name: row.get(1)?,
                    cover_image_id: row.get(2)?,
                    count: row.get(3)?,
                    sort: row.get(4)?,
                    updated: row.get(5)?,
                })
            },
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

/// The photos of an album in the album's order.
///
/// # Errors
///
/// A SQLite error.
pub fn members(conn: &Connection, album_id: &str) -> Result<Vec<AlbumMemberRow>, StoreError> {
    let mut stmt = conn.prepare(
        "SELECT album_id, image_id, position FROM album_members
         WHERE album_id = ?1 ORDER BY position, image_id",
    )?;
    let rows = stmt.query_map([album_id], |row| {
        Ok(AlbumMemberRow {
            album_id: row.get(0)?,
            image_id: row.get(1)?,
            position: row.get(2)?,
        })
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}
