//! The browse reads over a seeded store: months, timeline, favourites, albums and an album's photos,
//! keyset-paged, each statement's query plan, and the reader connection beside an open write.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the seeding helpers panic on a broken fixture"
)]

use std::cmp::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use op_phone_core::store::browse::{self, Page};
use op_phone_core::store::{Reader, Store, StoreError, albums, photos};
use op_phone_core::wire::{AlbumMemberRow, AlbumRow, Media, PhotoRow};
use rusqlite::{Connection, ToSql};

const PHOTOS: u32 = 10_000;
const MONTHS: u32 = 40;
const MAX_PAGE_FOR_TEST: u32 = 500;
const UNDATED_FROM: u32 = 9_970;

fn photo(n: u32, months: u32, undated_from: u32) -> PhotoRow {
    let taken_local = (n < undated_from).then(|| {
        let month = n % months;
        let (year, mo) = (2023 + month / 12, 1 + month % 12);
        let day = 1 + (n / 7) % 28;
        // Three hours only, so many photos share one capture time and the image id breaks the tie.
        let hour = n % 3;
        format!("{year:04}-{mo:02}-{day:02}T{hour:02}:00:00")
    });
    PhotoRow {
        image_id: format!("p{n:06}"),
        aspect: 1.5,
        thumbhash: None,
        taken_local,
        taken_utc: None,
        favourite: n.is_multiple_of(7),
        in_timeline: !n.is_multiple_of(50),
        media: Media::Photo,
        duration_s: None,
        stack_id: None,
        stack_pick: None,
        badges: Vec::new(),
        alt: "Photo".into(),
        updated: "2026-12-01T10:00:00Z".into(),
        hdr_kind: None,
        content_etag: None,
    }
}

fn album(id: &str, name: &str, sort: &str) -> AlbumRow {
    AlbumRow {
        album_id: id.into(),
        name: name.into(),
        cover_image_id: None,
        count: 300,
        sort: sort.into(),
        updated: "2026-12-01T10:00:00Z".into(),
    }
}

struct World {
    // Held so the file outlives the connections.
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
    store: Store,
    reader: Reader,
    photos: Vec<PhotoRow>,
    albums: Vec<AlbumRow>,
    members: Vec<AlbumMemberRow>,
}

fn seed(photo_count: u32, months: u32, undated_from: u32) -> World {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phone.sqlite");
    let mut store = Store::open(&path).unwrap();
    let reader = Store::open_reader(&path).unwrap();
    let all: Vec<PhotoRow> = (0..photo_count)
        .map(|n| photo(n, months, undated_from))
        .collect();
    let mut shelves = vec![
        album("a-zeta", "Zeta trip", "position"),
        album("a-alpha", "alpha", "taken_asc"),
        album("a-beta", "Beta", "taken_desc"),
    ];
    // Twenty more, with names that differ only by case and some that are equal, for the name order.
    for i in 0..20 {
        let name = if i % 2 == 0 { "Same" } else { "same" };
        shelves.push(album(&format!("a-same-{i:02}"), name, "position"));
    }
    let mut members = Vec::new();
    for (index, shelf) in shelves.iter().take(3).enumerate() {
        for k in 0..300_u32 {
            // Every third photo, a different third for each album; positions repeat so the image id
            // breaks ties, and run against the id order.
            let n = (k * 3 + u32::try_from(index).unwrap()) % photo_count;
            members.push(AlbumMemberRow {
                album_id: shelf.album_id.clone(),
                image_id: format!("p{n:06}"),
                position: f64::from((300 - k) / 4) + 0.25,
            });
        }
    }
    store
        .write::<_, StoreError>(|tx| {
            for p in &all {
                photos::upsert(tx, p)?;
            }
            for a in &shelves {
                albums::upsert_album(tx, a)?;
            }
            for m in &members {
                albums::upsert_member(tx, m)?;
            }
            Ok(())
        })
        .unwrap();
    store.conn().execute_batch("ANALYZE").unwrap();
    World {
        _dir: dir,
        path,
        store,
        reader,
        photos: all,
        albums: shelves,
        members,
    }
}

fn world() -> World {
    seed(PHOTOS, MONTHS, UNDATED_FROM)
}

fn by_taken_desc(a: &PhotoRow, b: &PhotoRow) -> Ordering {
    let key = |p: &PhotoRow| p.taken_local.clone().unwrap_or_default();
    key(b)
        .cmp(&key(a))
        .then_with(|| b.image_id.cmp(&a.image_id))
}

fn ids(rows: &[PhotoRow]) -> Vec<String> {
    rows.iter().map(|p| p.image_id.clone()).collect()
}

/// Every page of a read, until `next` is `None`; each page is at most `limit` rows.
fn walk<T>(
    limit: u32,
    mut page: impl FnMut(Option<&str>, u32) -> Result<Page<T>, StoreError>,
) -> Vec<T> {
    let mut all = Vec::new();
    let mut after: Option<String> = None;
    for _ in 0..10_000 {
        let got = page(after.as_deref(), limit).unwrap();
        assert!(got.items.len() <= limit as usize);
        all.extend(got.items);
        match got.next {
            Some(next) => after = Some(next),
            None => return all,
        }
    }
    panic!("a read never ended");
}

#[test]
fn months_are_newest_first_with_the_undated_last() {
    let w = world();
    let got = browse::months(w.reader.conn()).unwrap();
    let mut expected: Vec<(String, u64)> = Vec::new();
    for p in w.photos.iter().filter(|p| p.in_timeline) {
        let month: String = p
            .taken_local
            .as_deref()
            .map_or_default(|t| t[..7].to_owned());
        match expected.iter_mut().find(|(m, _)| *m == month) {
            Some((_, count)) => *count += 1,
            None => expected.push((month, 1)),
        }
    }
    expected.sort_by(|a, b| b.0.cmp(&a.0));
    let got: Vec<(String, u64)> = got.into_iter().map(|m| (m.month, m.count)).collect();
    assert_eq!(got.len(), 41, "forty months and the undated");
    assert_eq!(got.last().unwrap(), &(String::new(), 30));
    assert_eq!(got, expected);
}

#[test]
fn the_timeline_of_every_month_is_walked_without_a_repeat_or_a_skip() {
    let w = world();
    for month in browse::months(w.reader.conn())
        .unwrap()
        .into_iter()
        .map(|m| m.month)
    {
        let mut expected: Vec<PhotoRow> = w
            .photos
            .iter()
            .filter(|p| p.in_timeline)
            .filter(|p| p.taken_local.as_deref().map_or("", |t| &t[..7]) == month)
            .cloned()
            .collect();
        expected.sort_by(by_taken_desc);
        let got = walk(37, |after, limit| {
            browse::timeline_page(w.reader.conn(), &month, after, limit)
        });
        assert_eq!(ids(&got), ids(&expected), "month {month:?}");
        assert_eq!(got, expected, "the rows carry every column of the photo");
    }
}

#[test]
fn the_favourites_are_walked_in_the_same_order_and_leave_out_the_archived() {
    let w = world();
    let mut expected: Vec<PhotoRow> = w
        .photos
        .iter()
        .filter(|p| p.favourite && p.in_timeline)
        .cloned()
        .collect();
    expected.sort_by(by_taken_desc);
    let got = walk(64, |after, limit| {
        browse::favourites_page(w.reader.conn(), after, limit)
    });
    assert_eq!(ids(&got), ids(&expected));
    assert!(got.len() > 1_000);
}

#[test]
fn the_albums_are_walked_by_name_without_regard_to_case_then_by_id() {
    let w = world();
    let mut expected = w.albums.clone();
    expected.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.album_id.cmp(&b.album_id))
    });
    let got = walk(4, |after, limit| {
        browse::albums_page(w.reader.conn(), after, limit)
    });
    assert_eq!(got, expected);
    assert_eq!(got.len(), 23);
}

#[test]
fn an_albums_photos_are_walked_in_its_served_sort() {
    let w = world();
    let by_id = |id: &str| w.photos.iter().find(|p| p.image_id == id).unwrap().clone();
    for shelf in w.albums.iter().take(3) {
        let members: Vec<&AlbumMemberRow> = w
            .members
            .iter()
            .filter(|m| m.album_id == shelf.album_id)
            .collect();
        let mut expected: Vec<(String, f64, PhotoRow)> = members
            .iter()
            .map(|m| (m.image_id.clone(), m.position, by_id(&m.image_id)))
            .collect();
        match shelf.sort.as_str() {
            "position" => expected.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))),
            "taken_asc" => expected.sort_by(|a, b| by_taken_desc(&b.2, &a.2)),
            _ => expected.sort_by(|a, b| by_taken_desc(&a.2, &b.2)),
        }
        let want: Vec<PhotoRow> = expected.into_iter().map(|e| e.2).collect();
        let got = walk(29, |after, limit| {
            browse::album_page(w.reader.conn(), &shelf.album_id, after, limit)
        });
        assert_eq!(
            ids(&got),
            ids(&want),
            "album {} ({})",
            shelf.name,
            shelf.sort
        );
    }
}

#[test]
fn a_page_holds_between_one_and_five_hundred_rows_and_ends_with_no_next() {
    let w = world();
    let c = w.reader.conn();
    let none = browse::favourites_page(c, None, 0).unwrap();
    assert_eq!(none.items.len(), 1, "zero is read as one");
    let huge = browse::favourites_page(c, None, u32::MAX).unwrap();
    assert_eq!(huge.items.len(), 500, "the most a page holds");
    assert!(huge.next.is_some());
    // A month asked with a limit of exactly its size: the page is full and also the last.
    let month = browse::months(c).unwrap().swap_remove(3);
    let size = u32::try_from(month.count).unwrap();
    assert!((2..=MAX_PAGE_FOR_TEST).contains(&size));
    let exact = browse::timeline_page(c, &month.month, None, size).unwrap();
    assert_eq!(exact.items.len(), size as usize);
    let short = browse::timeline_page(c, &month.month, None, size - 1).unwrap();
    assert!(short.next.is_some(), "one row is left");
    assert_eq!(exact.next, None, "the last page, though it is full");
    let empty = browse::timeline_page(c, "1999-01", None, 10).unwrap();
    assert!(empty.items.is_empty() && empty.next.is_none());
}

#[test]
fn a_cursor_of_another_read_or_a_malformed_one_is_refused() {
    let w = world();
    let c = w.reader.conn();
    let fav = browse::favourites_page(c, None, 5).unwrap().next.unwrap();
    let month = browse::months(c).unwrap()[0].month.clone();
    let line = browse::timeline_page(c, &month, None, 5)
        .unwrap()
        .next
        .unwrap();
    let names = browse::albums_page(c, None, 2).unwrap().next.unwrap();
    let in_album = browse::album_page(c, "a-zeta", None, 2)
        .unwrap()
        .next
        .unwrap();
    for (what, result) in [
        (
            "garbage",
            browse::favourites_page(c, Some("garbage"), 5).map(drop),
        ),
        ("empty", browse::favourites_page(c, Some(""), 5).map(drop)),
        (
            "favourites in the timeline",
            browse::timeline_page(c, &month, Some(&fav), 5).map(drop),
        ),
        (
            "a timeline in favourites",
            browse::favourites_page(c, Some(&line), 5).map(drop),
        ),
        (
            "album names in favourites",
            browse::favourites_page(c, Some(&names), 5).map(drop),
        ),
        (
            "another month",
            browse::timeline_page(c, "2023-01", Some(&line), 5).map(drop),
        ),
        (
            "another album",
            browse::album_page(c, "a-alpha", Some(&in_album), 5).map(drop),
        ),
        (
            "a month that is not one",
            browse::timeline_page(c, "June", None, 5).map(drop),
        ),
    ] {
        assert!(
            matches!(result, Err(StoreError::Invalid { .. })),
            "{what}: {result:?}"
        );
    }
    // The cursor of a read is accepted by that read.
    browse::favourites_page(c, Some(&fav), 5).unwrap();
}

#[test]
fn rows_changing_between_pages_never_repeat_or_skip_the_rest() {
    let mut w = world();
    let first = browse::favourites_page(w.reader.conn(), None, 100).unwrap();
    let cursor = first.next.clone().unwrap();
    // A newer favourite arrives (sorts before the cursor), and one already shown leaves.
    let mut newer = photo(1, MONTHS, UNDATED_FROM);
    newer.image_id = "p-new".into();
    newer.taken_local = Some("2030-01-01T00:00:00".into());
    newer.favourite = true;
    w.store
        .write::<_, StoreError>(|tx| {
            photos::upsert(tx, &newer)?;
            photos::delete(tx, &first.items[3].image_id)?;
            Ok(())
        })
        .unwrap();
    let mut got = first.items.clone();
    let mut after = Some(cursor);
    while let Some(c) = after {
        let page = browse::favourites_page(w.reader.conn(), Some(&c), 100).unwrap();
        got.extend(page.items);
        after = page.next;
    }
    let mut expected: Vec<PhotoRow> = w
        .photos
        .iter()
        .filter(|p| p.favourite && p.in_timeline)
        .cloned()
        .collect();
    expected.sort_by(by_taken_desc);
    let shown_then_gone = first.items[3].image_id.clone();
    let got_ids = ids(&got);
    assert_eq!(
        got_ids.iter().filter(|i| **i == shown_then_gone).count(),
        1,
        "the photo shown on page one stays shown once"
    );
    assert!(
        !got_ids.contains(&"p-new".to_owned()),
        "a newer row is above the cursor"
    );
    assert_eq!(
        got_ids,
        ids(&expected),
        "every other favourite once, in order"
    );
}

fn plan(conn: &Connection, sql: &str, params: &[&dyn ToSql]) -> Vec<String> {
    let mut stmt = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
    stmt.query_map(params, |row| row.get::<_, String>(3))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn assert_plan(name: &str, plan: &[String], index: &str, temp_btree: bool) {
    let text = plan.join("\n");
    assert!(text.contains(index), "{name} does not use {index}:\n{text}");
    for line in plan {
        let scans_without_index = line.starts_with("SCAN") && !line.contains("USING");
        assert!(
            !scans_without_index,
            "{name} scans a table without an index:\n{text}"
        );
    }
    assert_eq!(
        text.contains("TEMP B-TREE"),
        temp_btree,
        "{name}: temp b-tree expected {temp_btree}:\n{text}"
    );
}

#[test]
fn every_statement_names_its_index_in_its_query_plan() {
    let w = world();
    let c = w.reader.conn();
    let (m, k, i, l) = ("2024-05", "2024-05-01T00:00:00", "p000001", 51_i64);
    let name = "alpha";
    let a = "a-zeta";
    let pos = 1.25_f64;
    assert_plan(
        "months",
        &plan(c, browse::MONTHS_SQL, &[]),
        "COVERING INDEX photos_months (in_timeline=?)",
        false,
    );
    assert_plan(
        "timeline first",
        &plan(c, browse::TIMELINE_FIRST_SQL, &[&m, &l]),
        "photos_timeline",
        false,
    );
    assert_plan(
        "timeline after",
        &plan(c, browse::TIMELINE_AFTER_SQL, &[&m, &k, &i, &l]),
        "photos_timeline",
        false,
    );
    assert_plan(
        "favourites first",
        &plan(c, browse::FAVOURITES_FIRST_SQL, &[&l]),
        "photos_favourite",
        false,
    );
    assert_plan(
        "favourites after",
        &plan(c, browse::FAVOURITES_AFTER_SQL, &[&k, &i, &l]),
        "photos_favourite",
        false,
    );
    assert_plan(
        "albums first",
        &plan(c, browse::ALBUMS_FIRST_SQL, &[&l]),
        "albums_by_name",
        false,
    );
    assert_plan(
        "albums after",
        &plan(c, browse::ALBUMS_AFTER_SQL, &[&name, &a, &l]),
        "albums_by_name",
        false,
    );
    assert_plan(
        "album position first",
        &plan(c, browse::ALBUM_POSITION_FIRST_SQL, &[&a, &l]),
        "album_members_by_position",
        false,
    );
    assert_plan(
        "album position after",
        &plan(c, browse::ALBUM_POSITION_AFTER_SQL, &[&a, &pos, &i, &l]),
        "album_members_by_position",
        false,
    );
    // The one allowed temp b-tree: one album's members sorted by capture time.
    for (what, sql, params) in [
        (
            "taken_asc first",
            browse::ALBUM_TAKEN_ASC_FIRST_SQL,
            vec![&a as &dyn ToSql, &l],
        ),
        (
            "taken_asc after",
            browse::ALBUM_TAKEN_ASC_AFTER_SQL,
            vec![&a, &k, &i, &l],
        ),
        (
            "taken_desc first",
            browse::ALBUM_TAKEN_DESC_FIRST_SQL,
            vec![&a, &l],
        ),
        (
            "taken_desc after",
            browse::ALBUM_TAKEN_DESC_AFTER_SQL,
            vec![&a, &k, &i, &l],
        ),
    ] {
        let found = plan(c, sql, &params);
        assert_plan(what, &found, "album_members_by_position", true);
        assert!(
            found
                .iter()
                .any(|line| line.contains("PRIMARY KEY (image_id=?)")),
            "{what} reads each photo by its key inside the one statement:\n{}",
            found.join("\n")
        );
    }
    let get = plan(c, "SELECT image_id FROM photos WHERE image_id = ?1", &[&i]);
    assert_plan("photo", &get, "PRIMARY KEY", false);
}

#[test]
fn a_read_through_the_reader_answers_while_a_write_transaction_is_open() {
    let mut w = world();
    let committed = browse::months(w.reader.conn()).unwrap();
    let (tx_done, rx) = mpsc::channel();
    // The read runs on its own thread so a read that waited for the writer fails the test after five
    // seconds instead of hanging it.
    let reader = Store::open_reader(&w.path).unwrap();
    let outcome = w
        .store
        .write::<_, StoreError>(|tx| {
            let mut extra = photo(1, MONTHS, UNDATED_FROM);
            extra.image_id = "p-open-write".into();
            extra.taken_local = Some("2031-01-01T00:00:00".into());
            photos::upsert(tx, &extra)?;
            let handle = std::thread::spawn(move || {
                let months = browse::months(reader.conn()).unwrap();
                let one = photos::get(reader.conn(), "p-open-write").unwrap();
                tx_done.send((months, one)).unwrap();
            });
            let got = rx.recv_timeout(Duration::from_secs(5));
            handle.join().unwrap();
            Ok(got)
        })
        .unwrap();
    let (months, one) = outcome.expect("the read finished while the write was open");
    assert_eq!(
        months, committed,
        "the reader sees the last committed state"
    );
    assert!(one.is_none(), "and not the open transaction's row");
    let after = browse::months(w.reader.conn()).unwrap();
    assert_eq!(
        after[0].month, "2031-01",
        "committed rows show at the next read"
    );
}

/// The two hot reads over a hundred thousand photos return what they should and stay interactive.
/// The bound is loose on purpose (it is not a benchmark; the reads take a few milliseconds): a read that fell back to scanning every
/// photo of the library would take far longer; the exact figures are printed for a commit message.
#[test]
#[ignore = "a hundred thousand photos: run with --ignored --nocapture"]
fn the_two_hot_reads_over_a_hundred_thousand_photos_return_the_rows_and_stay_interactive() {
    let bound = std::time::Duration::from_secs(1);
    let w = seed(100_000, 120, 99_970);
    let c = w.reader.conn();
    let started = Instant::now();
    let months = browse::months(c).unwrap();
    let months_ms = started.elapsed();
    let started = Instant::now();
    let page = browse::timeline_page(c, &months[10].month, None, 200).unwrap();
    let page_ms = started.elapsed();
    println!(
        "100000 photos: months ({} rows) {months_ms:?}, a 200-row page ({} rows) {page_ms:?}",
        months.len(),
        page.items.len(),
    );
    let counted: u64 = months.iter().map(|m| m.count).sum();
    assert_eq!(
        counted,
        100_000 - 2_000,
        "every timeline photo (all but each 50th) is in exactly one month or the undated bucket"
    );
    assert_eq!(page.items.len(), 200, "a full page of the month");
    assert!(months_ms < bound, "the months read took {months_ms:?}");
    assert!(page_ms < bound, "the page read took {page_ms:?}");
}
