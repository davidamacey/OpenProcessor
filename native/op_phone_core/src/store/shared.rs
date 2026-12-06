//! The albums other people share with the person, and the photos in them (chapter 17).
//!
//! Read-only copies of the feed's shared rows, apart from the person's own albums. A shared album
//! is named by its share and its album id; a member holds only what the share's details choice
//! lets out. The reads are keyset-paged like the person's own (`browse.rs`) over indexes made for
//! them (`schema.rs`, version 8), and their statements are `pub const` so a test reads the plans.
//!
//! When a share goes (unshared, left, a revoked grant), its rows go with it; a picture the phone
//! cached for a shared photo is dropped when no shared album holds that photo any more
//! ([`unreferenced`]).

use std::collections::BTreeSet;

use rusqlite::{Connection, OptionalExtension, Row, params};

use super::StoreError;
use super::assets::ref_list;
use super::browse::{AlbumOrder, Keyed, Page, decode, invalid, read_page};
use crate::wire_shared::{ShareDetails, SharedAlbumMemberRow, SharedAlbumRow};

const ALBUM_COLUMNS: &str = "share_id, album_id, name, cover_image_id, count, sort, shared_by, details, allow_download, updated";

/// Insert or replace one shared album.
///
/// # Errors
///
/// A SQLite error.
pub fn upsert_album(conn: &Connection, album: &SharedAlbumRow) -> Result<(), StoreError> {
    conn.execute(
        "INSERT INTO shared_albums (share_id, album_id, name, cover_image_id, count, sort,
                                    shared_by, details, allow_download, updated)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT (share_id, album_id) DO UPDATE SET
             name = excluded.name, cover_image_id = excluded.cover_image_id,
             count = excluded.count, sort = excluded.sort, shared_by = excluded.shared_by,
             details = excluded.details, allow_download = excluded.allow_download,
             updated = excluded.updated",
        params![
            album.share_id,
            album.album_id,
            album.name,
            album.cover_image_id,
            album.count,
            album.sort,
            album.shared_by,
            album.details.as_str(),
            album.allow_download,
            album.updated
        ],
    )?;
    Ok(())
}

fn album_from_row(row: &Row<'_>) -> rusqlite::Result<Result<SharedAlbumRow, StoreError>> {
    let details: String = row.get(7)?;
    let Some(details) = ShareDetails::from_word(&details) else {
        return Ok(Err(StoreError::Unknown {
            what: "share details",
            value: details,
        }));
    };
    Ok(Ok(SharedAlbumRow {
        share_id: row.get(0)?,
        album_id: row.get(1)?,
        name: row.get(2)?,
        cover_image_id: row.get(3)?,
        count: row.get(4)?,
        sort: row.get(5)?,
        shared_by: row.get(6)?,
        details,
        allow_download: row.get(8)?,
        updated: row.get(9)?,
    }))
}

/// One shared album.
///
/// # Errors
///
/// A SQLite error, or [`StoreError::Unknown`] for a details word this app did not write.
pub fn get_album(
    conn: &Connection,
    share_id: &str,
    album_id: &str,
) -> Result<Option<SharedAlbumRow>, StoreError> {
    conn.query_row(
        &format!("SELECT {ALBUM_COLUMNS} FROM shared_albums WHERE share_id = ?1 AND album_id = ?2"),
        [share_id, album_id],
        album_from_row,
    )
    .optional()?
    .transpose()
}

/// Remove a shared album and its photos; returns the image ids it held (for [`unreferenced`]).
///
/// # Errors
///
/// A SQLite error.
pub fn delete_album(
    conn: &Connection,
    share_id: &str,
    album_id: &str,
) -> Result<Vec<String>, StoreError> {
    let held = member_ids(conn, share_id, Some(album_id))?;
    conn.execute(
        "DELETE FROM shared_album_members WHERE share_id = ?1 AND album_id = ?2",
        [share_id, album_id],
    )?;
    conn.execute(
        "DELETE FROM shared_albums WHERE share_id = ?1 AND album_id = ?2",
        [share_id, album_id],
    )?;
    Ok(held)
}

fn member_ids(
    conn: &Connection,
    share_id: &str,
    album_id: Option<&str>,
) -> Result<Vec<String>, StoreError> {
    let mut stmt = conn.prepare(
        "SELECT image_id FROM shared_album_members
         WHERE share_id = ?1 AND (?2 IS NULL OR album_id = ?2)",
    )?;
    let rows = stmt.query_map(params![share_id, album_id], |row| row.get(0))?;
    Ok(rows.collect::<Result<_, _>>()?)
}

/// Insert or replace one photo of a shared album.
///
/// # Errors
///
/// A SQLite error.
pub fn upsert_member(conn: &Connection, member: &SharedAlbumMemberRow) -> Result<(), StoreError> {
    conn.execute(
        "INSERT INTO shared_album_members (share_id, album_id, image_id, position, aspect, thumbhash,
                                           taken_local, taken_utc, place, file_name, alt)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
         ON CONFLICT (share_id, album_id, image_id) DO UPDATE SET
             position = excluded.position, aspect = excluded.aspect,
             thumbhash = excluded.thumbhash, taken_local = excluded.taken_local,
             taken_utc = excluded.taken_utc, place = excluded.place,
             file_name = excluded.file_name, alt = excluded.alt",
        params![
            member.share_id,
            member.album_id,
            member.image_id,
            member.position,
            member.aspect,
            member.thumbhash,
            member.taken_local,
            member.taken_utc,
            member.place,
            member.file_name,
            member.alt
        ],
    )?;
    Ok(())
}

/// Remove one photo from a shared album; true when it was there.
///
/// # Errors
///
/// A SQLite error.
pub fn delete_member(
    conn: &Connection,
    share_id: &str,
    album_id: &str,
    image_id: &str,
) -> Result<bool, StoreError> {
    Ok(conn.execute(
        "DELETE FROM shared_album_members
         WHERE share_id = ?1 AND album_id = ?2 AND image_id = ?3",
        [share_id, album_id, image_id],
    )? > 0)
}

/// Keep the shared albums and photos of `share_ids` and remove every other share's; returns the
/// image ids the removed shares held (for [`unreferenced`]). The snapshot line of a stream calls
/// this: unsharing, leaving, a revoked grant, a removed group member and a disabled person are all
/// heard as a share missing from it.
///
/// # Errors
///
/// A SQLite error.
pub fn keep_shares(conn: &Connection, share_ids: &[String]) -> Result<Vec<String>, StoreError> {
    let keep: BTreeSet<&str> = share_ids.iter().map(String::as_str).collect();
    let mut stmt = conn.prepare(
        "SELECT share_id FROM shared_albums UNION SELECT DISTINCT share_id FROM shared_album_members",
    )?;
    let stored: Vec<String> = stmt
        .query_map([], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    let mut held = Vec::new();
    for share_id in stored.iter().filter(|id| !keep.contains(id.as_str())) {
        held.extend(member_ids(conn, share_id, None)?);
        conn.execute(
            "DELETE FROM shared_album_members WHERE share_id = ?1",
            [share_id],
        )?;
        conn.execute("DELETE FROM shared_albums WHERE share_id = ?1", [share_id])?;
    }
    Ok(held)
}

/// The statement behind [`unreferenced`] (`?1` the image ids).
pub const STILL_HELD_SQL: &str =
    "SELECT DISTINCT image_id FROM shared_album_members WHERE image_id IN rarray(?1)";

/// Of `image_ids`, those no shared album holds now: their cached pictures can go.
///
/// # Errors
///
/// A SQLite error.
pub fn unreferenced(conn: &Connection, image_ids: &[String]) -> Result<Vec<String>, StoreError> {
    if image_ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(STILL_HELD_SQL)?;
    let held: BTreeSet<String> = stmt
        .query_map(params![ref_list(image_ids)], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    let gone: BTreeSet<&String> = image_ids.iter().filter(|id| !held.contains(*id)).collect();
    Ok(gone.into_iter().cloned().collect())
}

/// The first page of the shared albums (`?1` limit).
pub const ALBUMS_FIRST_SQL: &str = "SELECT share_id, album_id, name, cover_image_id, count, sort,
            shared_by, details, allow_download, updated
     FROM shared_albums ORDER BY name COLLATE NOCASE, share_id, album_id LIMIT ?1";

/// A later page of the shared albums (`?1`, `?2` and `?3` the last row's name, share and album,
/// `?4` limit).
pub const ALBUMS_AFTER_SQL: &str = "SELECT share_id, album_id, name, cover_image_id, count, sort,
            shared_by, details, allow_download, updated
     FROM shared_albums WHERE (name COLLATE NOCASE, share_id, album_id) > (?1, ?2, ?3)
     ORDER BY name COLLATE NOCASE, share_id, album_id LIMIT ?4";

/// Joins an album's name and share in a cursor's sort key; the share id is last, so a name that
/// holds this character still splits right.
const KEY_SEP: char = '\u{1e}';

fn album_keyed(row: &Row<'_>) -> rusqlite::Result<Keyed<SharedAlbumRow>> {
    Ok(album_from_row(row)?.map(|album| {
        let key = format!("{}{KEY_SEP}{}", album.name, album.share_id);
        (album, key)
    }))
}

fn album_id_of(album: &SharedAlbumRow) -> &str {
    &album.album_id
}

/// A page of the shared albums by name without regard to case, then by share and album id.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn albums_page(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<SharedAlbumRow>, StoreError> {
    let read = "shared_albums";
    let Some(cursor) = after else {
        return read_page(
            conn,
            ALBUMS_FIRST_SQL,
            &[],
            limit,
            read,
            album_keyed,
            album_id_of,
        );
    };
    let (key, album) = decode(read, cursor)?;
    let (name, share) = key
        .rsplit_once(KEY_SEP)
        .ok_or_else(|| invalid("cursor", cursor))?;
    read_page(
        conn,
        ALBUMS_AFTER_SQL,
        &[&name, &share, &album],
        limit,
        read,
        album_keyed,
        album_id_of,
    )
}

fn member_from_row(row: &Row<'_>) -> rusqlite::Result<SharedAlbumMemberRow> {
    Ok(SharedAlbumMemberRow {
        share_id: row.get(0)?,
        album_id: row.get(1)?,
        image_id: row.get(2)?,
        position: row.get(3)?,
        aspect: row.get(4)?,
        thumbhash: row.get(5)?,
        taken_local: row.get(6)?,
        taken_utc: row.get(7)?,
        place: row.get(8)?,
        file_name: row.get(9)?,
        alt: row.get(10)?,
    })
}

macro_rules! member_select {
    () => {
        "SELECT share_id, album_id, image_id, position, aspect, thumbhash, taken_local, taken_utc,
                place, file_name, alt FROM shared_album_members WHERE share_id = ?1 AND album_id = ?2"
    };
}

/// The first page of a shared album in its own order (`?1` share, `?2` album, `?3` limit).
pub const MEMBERS_POSITION_FIRST_SQL: &str =
    concat!(member_select!(), " ORDER BY position, image_id LIMIT ?3");
/// A later page in the album's own order (`?3` and `?4` the last position and image id, `?5` limit).
pub const MEMBERS_POSITION_AFTER_SQL: &str = concat!(
    member_select!(),
    " AND (position, image_id) > (?3, ?4) ORDER BY position, image_id LIMIT ?5"
);
/// The first page sorted by capture time, oldest first (`?1` share, `?2` album, `?3` limit).
pub const MEMBERS_TAKEN_ASC_FIRST_SQL: &str =
    concat!(member_select!(), " ORDER BY taken_sort, image_id LIMIT ?3");
/// A later page sorted oldest first (`?3` and `?4` the last key, `?5` limit).
pub const MEMBERS_TAKEN_ASC_AFTER_SQL: &str = concat!(
    member_select!(),
    " AND (taken_sort, image_id) > (?3, ?4) ORDER BY taken_sort, image_id LIMIT ?5"
);
/// The first page sorted newest first (`?1` share, `?2` album, `?3` limit).
pub const MEMBERS_TAKEN_DESC_FIRST_SQL: &str = concat!(
    member_select!(),
    " ORDER BY taken_sort DESC, image_id DESC LIMIT ?3"
);
/// A later page sorted newest first (`?3` and `?4` the last key, `?5` limit).
pub const MEMBERS_TAKEN_DESC_AFTER_SQL: &str = concat!(
    member_select!(),
    " AND (taken_sort, image_id) < (?3, ?4) ORDER BY taken_sort DESC, image_id DESC LIMIT ?5"
);

fn member_keyed(
    order: AlbumOrder,
) -> impl Fn(&Row<'_>) -> rusqlite::Result<Keyed<SharedAlbumMemberRow>> {
    move |row| {
        let member = member_from_row(row)?;
        let key = match order {
            AlbumOrder::Position => member.position.to_string(),
            _ => member.taken_local.clone().unwrap_or_default(),
        };
        Ok(Ok((member, key)))
    }
}

fn member_id_of(member: &SharedAlbumMemberRow) -> &str {
    &member.image_id
}

/// A page of the photos of a shared album in the album's own sort (`position`, `taken_asc`,
/// `taken_desc`); an album that is not in the store has no photos.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; [`StoreError::Unknown`] for a sort
/// word this app does not know; a SQLite error.
pub fn album_page(
    conn: &Connection,
    share_id: &str,
    album_id: &str,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<SharedAlbumMemberRow>, StoreError> {
    let Some(album) = get_album(conn, share_id, album_id)? else {
        return Ok(Page {
            items: Vec::new(),
            next: None,
        });
    };
    let order = AlbumOrder::of(&album.sort)?;
    let read = format!("shared_album:{share_id}:{album_id}");
    let (first, later) = match order {
        AlbumOrder::Position => (MEMBERS_POSITION_FIRST_SQL, MEMBERS_POSITION_AFTER_SQL),
        AlbumOrder::TakenAsc => (MEMBERS_TAKEN_ASC_FIRST_SQL, MEMBERS_TAKEN_ASC_AFTER_SQL),
        AlbumOrder::TakenDesc => (MEMBERS_TAKEN_DESC_FIRST_SQL, MEMBERS_TAKEN_DESC_AFTER_SQL),
    };
    let row_of = member_keyed(order);
    let Some(cursor) = after else {
        return read_page(
            conn,
            first,
            &[&share_id, &album_id],
            limit,
            &read,
            row_of,
            member_id_of,
        );
    };
    let (key, id) = decode(&read, cursor)?;
    if order == AlbumOrder::Position {
        let position: f64 = key.parse().map_err(|_| invalid("cursor", key))?;
        read_page(
            conn,
            later,
            &[&share_id, &album_id, &position, &id],
            limit,
            &read,
            row_of,
            member_id_of,
        )
    } else {
        read_page(
            conn,
            later,
            &[&share_id, &album_id, &key, &id],
            limit,
            &read,
            row_of,
            member_id_of,
        )
    }
}
