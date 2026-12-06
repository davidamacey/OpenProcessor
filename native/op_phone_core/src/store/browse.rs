//! The reads a library screen makes: months, the timeline of a month, favourites, albums and the
//! photos of an album, each paged by a keyset cursor.
//!
//! A page is read with a row-value comparison on the sort key (<https://www.sqlite.org/rowvalue.html>)
//! over an index made for it (`schema.rs`, version 4), so a page costs the rows it holds and a photo
//! that arrives or leaves between two pages never makes a row repeat or vanish, which `OFFSET` cannot
//! promise. Every statement is a `pub const` so a test reads its query plan
//! (<https://www.sqlite.org/eqp.html>). The first page of a read is a separate statement without the
//! row-value clause, so no sentinel key is needed.
//!
//! A cursor is an opaque string this module writes: `<read>\u{1f}<sort key>\u{1f}<id>`, where `<read>`
//! names the read and its fixed arguments (a month, an album). A cursor of another read, or a
//! malformed one, is [`StoreError::Invalid`]: the caller asked for something this store never gave.

use rusqlite::{Connection, Row, ToSql};

use super::StoreError;
use super::albums::{album_columns, album_from_row};
use super::photos::{from_row, photo_columns};
use crate::wire::{AlbumRow, PhotoRow};

/// The most rows one page holds.
pub const MAX_PAGE: u32 = 500;

pub(super) const SEP: char = '\u{1f}';

/// One page of a read: its rows, and the cursor of the page after it (`None` on the last page).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page<T> {
    /// The rows, in the read's order.
    pub items: Vec<T>,
    /// Pass this as `after` to read the next page.
    pub next: Option<String>,
}

/// How many timeline photos one month holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonthCount {
    /// `YYYY-MM`, or empty for photos without a capture time.
    pub month: String,
    /// The photos of the month that show in the timeline.
    pub count: u64,
}

macro_rules! timeline_order {
    () => {
        "ORDER BY p.taken_sort DESC, p.image_id DESC"
    };
}

/// Months with their counts, newest first, the undated (empty month) last. A covering scan of
/// `photos_months`: no table row is read and nothing is sorted. The expression is `taken_month`'s
/// own, spelled out so the expression index matches (see the schema's version 5).
pub const MONTHS_SQL: &str = "SELECT substr(ifnull(taken_local, ''), 1, 7), count(*) FROM photos
     WHERE in_timeline = 1 GROUP BY substr(ifnull(taken_local, ''), 1, 7)
     ORDER BY substr(ifnull(taken_local, ''), 1, 7) DESC";

/// The first page of a month of the timeline (`?1` month, `?2` limit).
pub const TIMELINE_FIRST_SQL: &str = concat!(
    "SELECT ",
    photo_columns!(),
    " FROM photos p WHERE p.in_timeline = 1 AND p.taken_month = ?1 ",
    timeline_order!(),
    " LIMIT ?2"
);

/// A later page of a month (`?1` month, `?2` and `?3` the last row's key, `?4` limit).
pub const TIMELINE_AFTER_SQL: &str = concat!(
    "SELECT ",
    photo_columns!(),
    " FROM photos p WHERE p.in_timeline = 1 AND p.taken_month = ?1
       AND (p.taken_sort, p.image_id) < (?2, ?3) ",
    timeline_order!(),
    " LIMIT ?4"
);

/// The first page of the favourites (`?1` limit). `INDEXED BY` because the planner, which does not
/// weigh a `LIMIT`, prefers `photos_timeline` and a sort over a scan of the small partial index
/// (<https://www.sqlite.org/lang_indexedby.html>); the plan test and the migration keep the name true.
pub const FAVOURITES_FIRST_SQL: &str = concat!(
    "SELECT ",
    photo_columns!(),
    " FROM photos p INDEXED BY photos_favourite WHERE p.favourite = 1 AND p.in_timeline = 1 ",
    timeline_order!(),
    " LIMIT ?1"
);

/// A later page of the favourites (`?1` and `?2` the last row's key, `?3` limit).
pub const FAVOURITES_AFTER_SQL: &str = concat!(
    "SELECT ",
    photo_columns!(),
    " FROM photos p INDEXED BY photos_favourite WHERE p.favourite = 1 AND p.in_timeline = 1
       AND (p.taken_sort, p.image_id) < (?1, ?2) ",
    timeline_order!(),
    " LIMIT ?3"
);

/// The first page of the albums (`?1` limit).
pub const ALBUMS_FIRST_SQL: &str = concat!(
    "SELECT ",
    album_columns!(),
    " FROM albums ORDER BY name COLLATE NOCASE, album_id LIMIT ?1"
);

/// A later page of the albums (`?1` and `?2` the last row's name and id, `?3` limit).
pub const ALBUMS_AFTER_SQL: &str = concat!(
    "SELECT ",
    album_columns!(),
    " FROM albums WHERE (name COLLATE NOCASE, album_id) > (?1, ?2)
       ORDER BY name COLLATE NOCASE, album_id LIMIT ?3"
);

/// The first page of an album in its own order (`?1` album, `?2` limit); column 15 is the position.
pub const ALBUM_POSITION_FIRST_SQL: &str = concat!(
    "SELECT ",
    photo_columns!(),
    ", m.position FROM album_members m JOIN photos p ON p.image_id = m.image_id
       WHERE m.album_id = ?1 ORDER BY m.position, m.image_id LIMIT ?2"
);

/// A later page of an album in its own order (`?1` album, `?2` and `?3` the last key, `?4` limit).
pub const ALBUM_POSITION_AFTER_SQL: &str = concat!(
    "SELECT ",
    photo_columns!(),
    ", m.position FROM album_members m JOIN photos p ON p.image_id = m.image_id
       WHERE m.album_id = ?1 AND (m.position, m.image_id) > (?2, ?3)
       ORDER BY m.position, m.image_id LIMIT ?4"
);

macro_rules! album_by_taken {
    ($cmp:literal, $dir:literal, first) => {
        concat!(
            "SELECT ",
            photo_columns!(),
            " FROM album_members m JOIN photos p ON p.image_id = m.image_id
               WHERE m.album_id = ?1 ORDER BY p.taken_sort ",
            $dir,
            ", p.image_id ",
            $dir,
            " LIMIT ?2"
        )
    };
    ($cmp:literal, $dir:literal, after) => {
        concat!(
            "SELECT ",
            photo_columns!(),
            " FROM album_members m JOIN photos p ON p.image_id = m.image_id
               WHERE m.album_id = ?1 AND (p.taken_sort, p.image_id) ",
            $cmp,
            " (?2, ?3) ORDER BY p.taken_sort ",
            $dir,
            ", p.image_id ",
            $dir,
            " LIMIT ?4"
        )
    };
}

/// The first page of an album sorted by capture time, oldest first (`?1` album, `?2` limit). The
/// album's members are sorted in a temp b-tree: one album's size, the one sort a read has.
pub const ALBUM_TAKEN_ASC_FIRST_SQL: &str = album_by_taken!(">", "ASC", first);
/// A later page of an album sorted oldest first (`?1` album, `?2` and `?3` the last key, `?4` limit).
pub const ALBUM_TAKEN_ASC_AFTER_SQL: &str = album_by_taken!(">", "ASC", after);
/// The first page of an album sorted newest first (`?1` album, `?2` limit).
pub const ALBUM_TAKEN_DESC_FIRST_SQL: &str = album_by_taken!("<", "DESC", first);
/// A later page of an album sorted newest first (`?1` album, `?2` and `?3` the last key, `?4` limit).
pub const ALBUM_TAKEN_DESC_AFTER_SQL: &str = album_by_taken!("<", "DESC", after);

pub(super) fn invalid(what: &'static str, value: &str) -> StoreError {
    StoreError::Invalid {
        what,
        value: value.to_owned(),
    }
}

pub(super) fn encode(read: &str, key: &str, id: &str) -> String {
    format!("{read}{SEP}{key}{SEP}{id}")
}

/// The sort key and id of a cursor made by the read named `read`.
pub(super) fn decode<'a>(read: &str, cursor: &'a str) -> Result<(&'a str, &'a str), StoreError> {
    cursor
        .strip_prefix(read)
        .and_then(|rest| rest.strip_prefix(SEP))
        // The id is last and holds no separator; a sort key (an album's name) may.
        .and_then(|rest| rest.rsplit_once(SEP))
        .filter(|(_, id)| !id.is_empty())
        .ok_or_else(|| invalid("cursor", cursor))
}

fn page_size(limit: u32) -> usize {
    limit.clamp(1, MAX_PAGE) as usize
}

/// A row of a page with the sort key of its cursor.
pub(super) type Keyed<T> = Result<(T, String), StoreError>;

/// Read one page: `limit + 1` rows are fetched, so a full last page is known to be the last.
pub(super) fn read_page<T>(
    conn: &Connection,
    sql: &str,
    args: &[&dyn ToSql],
    limit: u32,
    read: &str,
    row_of: impl Fn(&Row<'_>) -> rusqlite::Result<Keyed<T>>,
    id_of: impl Fn(&T) -> &str,
) -> Result<Page<T>, StoreError> {
    let wanted = page_size(limit);
    let fetch = i64::try_from(wanted + 1).unwrap_or(i64::MAX);
    let mut all: Vec<&dyn ToSql> = args.to_vec();
    all.push(&fetch);
    let mut stmt = conn.prepare(sql)?;
    let mut rows = stmt.query(all.as_slice())?;
    let mut items: Vec<(T, String)> = Vec::with_capacity(wanted + 1);
    while let Some(row) = rows.next()? {
        items.push(row_of(row)??);
    }
    let more = items.len() > wanted;
    items.truncate(wanted);
    let next = match items.last() {
        Some((item, key)) if more => Some(encode(read, key, id_of(item))),
        _ => None,
    };
    Ok(Page {
        items: items.into_iter().map(|(item, _)| item).collect(),
        next,
    })
}

fn photo_keyed(row: &Row<'_>) -> rusqlite::Result<Keyed<PhotoRow>> {
    Ok(from_row(row)?.map(|photo| {
        let key = photo.taken_local.clone().unwrap_or_default();
        (photo, key)
    }))
}

fn photo_id(photo: &PhotoRow) -> &str {
    &photo.image_id
}

/// The months of the timeline with their photo counts, newest first, the undated (month `""`) last.
///
/// # Errors
///
/// A SQLite error.
pub fn months(conn: &Connection) -> Result<Vec<MonthCount>, StoreError> {
    let mut stmt = conn.prepare(MONTHS_SQL)?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
    })?;
    rows.map(|row| {
        let (month, count) = row?;
        Ok(MonthCount {
            month,
            count: u64::try_from(count).unwrap_or(0),
        })
    })
    .collect()
}

fn check_month(month: &str) -> Result<(), StoreError> {
    let bytes = month.as_bytes();
    let well_formed = bytes.is_empty()
        || (bytes.len() == 7
            && bytes[4] == b'-'
            && bytes
                .iter()
                .enumerate()
                .all(|(i, b)| i == 4 || b.is_ascii_digit()));
    if well_formed {
        Ok(())
    } else {
        Err(invalid("month", month))
    }
}

/// A page of the timeline photos of `month` (`YYYY-MM`, or `""` for the undated), newest capture
/// first, then by image id.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a month that is not one or a cursor this read did not give; a SQLite
/// error.
pub fn timeline_page(
    conn: &Connection,
    month: &str,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<PhotoRow>, StoreError> {
    check_month(month)?;
    let read = format!("timeline:{month}");
    match after {
        None => read_page(
            conn,
            TIMELINE_FIRST_SQL,
            &[&month],
            limit,
            &read,
            photo_keyed,
            photo_id,
        ),
        Some(cursor) => {
            let (key, id) = decode(&read, cursor)?;
            read_page(
                conn,
                TIMELINE_AFTER_SQL,
                &[&month, &key, &id],
                limit,
                &read,
                photo_keyed,
                photo_id,
            )
        }
    }
}

/// A page of the favourites that show in the timeline, newest capture first, then by image id.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn favourites_page(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<PhotoRow>, StoreError> {
    let read = "favourites";
    match after {
        None => read_page(
            conn,
            FAVOURITES_FIRST_SQL,
            &[],
            limit,
            read,
            photo_keyed,
            photo_id,
        ),
        Some(cursor) => {
            let (key, id) = decode(read, cursor)?;
            read_page(
                conn,
                FAVOURITES_AFTER_SQL,
                &[&key, &id],
                limit,
                read,
                photo_keyed,
                photo_id,
            )
        }
    }
}

fn album_id_of(album: &AlbumRow) -> &str {
    &album.album_id
}

fn album_keyed(row: &Row<'_>) -> rusqlite::Result<Keyed<AlbumRow>> {
    let album = album_from_row(row)?;
    let key = album.name.clone();
    Ok(Ok((album, key)))
}

/// A page of the albums by name without regard to case, then by album id.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; a SQLite error.
pub fn albums_page(
    conn: &Connection,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<AlbumRow>, StoreError> {
    let read = "albums";
    match after {
        None => read_page(
            conn,
            ALBUMS_FIRST_SQL,
            &[],
            limit,
            read,
            album_keyed,
            album_id_of,
        ),
        Some(cursor) => {
            let (key, id) = decode(read, cursor)?;
            read_page(
                conn,
                ALBUMS_AFTER_SQL,
                &[&key, &id],
                limit,
                read,
                album_keyed,
                album_id_of,
            )
        }
    }
}

/// How an album orders its photos: the word the server serves in `AlbumRow.sort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AlbumOrder {
    Position,
    TakenAsc,
    TakenDesc,
}

impl AlbumOrder {
    pub(super) fn of(word: &str) -> Result<Self, StoreError> {
        match word {
            "position" => Ok(Self::Position),
            "taken_asc" => Ok(Self::TakenAsc),
            "taken_desc" => Ok(Self::TakenDesc),
            other => Err(StoreError::Unknown {
                what: "album sort",
                value: other.to_owned(),
            }),
        }
    }
}

fn positioned(row: &Row<'_>) -> rusqlite::Result<Keyed<PhotoRow>> {
    let position: f64 = row.get(16)?;
    Ok(from_row(row)?.map(|photo| (photo, position.to_string())))
}

/// A page of the photos of an album in the album's own sort (`position`, `taken_asc`, `taken_desc`);
/// an album that is not in the store has no photos.
///
/// # Errors
///
/// [`StoreError::Invalid`] for a cursor this read did not give; [`StoreError::Unknown`] for a sort
/// word this app does not know; a SQLite error.
pub fn album_page(
    conn: &Connection,
    album_id: &str,
    after: Option<&str>,
    limit: u32,
) -> Result<Page<PhotoRow>, StoreError> {
    let Some(album) = super::albums::get_album(conn, album_id)? else {
        return Ok(Page {
            items: Vec::new(),
            next: None,
        });
    };
    let order = AlbumOrder::of(&album.sort)?;
    let read = format!("album:{album_id}");
    let cursor = after.map(|c| decode(&read, c)).transpose()?;
    let (first, later): (&str, &str) = match order {
        AlbumOrder::Position => (ALBUM_POSITION_FIRST_SQL, ALBUM_POSITION_AFTER_SQL),
        AlbumOrder::TakenAsc => (ALBUM_TAKEN_ASC_FIRST_SQL, ALBUM_TAKEN_ASC_AFTER_SQL),
        AlbumOrder::TakenDesc => (ALBUM_TAKEN_DESC_FIRST_SQL, ALBUM_TAKEN_DESC_AFTER_SQL),
    };
    let row_of: fn(&Row<'_>) -> rusqlite::Result<Keyed<PhotoRow>> = match order {
        AlbumOrder::Position => positioned,
        _ => photo_keyed,
    };
    match cursor {
        None => read_page(conn, first, &[&album_id], limit, &read, row_of, photo_id),
        Some((key, id)) if order == AlbumOrder::Position => {
            let position: f64 = key.parse().map_err(|_| invalid("cursor", key))?;
            read_page(
                conn,
                later,
                &[&album_id, &position, &id],
                limit,
                &read,
                row_of,
                photo_id,
            )
        }
        Some((key, id)) => read_page(
            conn,
            later,
            &[&album_id, &key, &id],
            limit,
            &read,
            row_of,
            photo_id,
        ),
    }
}
