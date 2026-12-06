//! The albums other people share with the person: the feed lines into the store, the read-only
//! pages, the snapshot that withdraws a share, and the query plan of every statement.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_phone_core::feed::apply_page;
use op_phone_core::store::shared::{self, unreferenced};
use op_phone_core::store::{Store, checkpoints};
use op_phone_core::wire_shared::ShareDetails;
use rusqlite::{Connection, ToSql};

fn album(share: &str, id: &str, name: &str, sort: &str, ack: &str) -> String {
    format!(
        r#"{{"type":"shared_album.v1","data":{{"share_id":"{share}","album_id":"{id}","name":"{name}","cover_image_id":null,"count":3,"sort":"{sort}","shared_by":"Ana","details":"coarse","allow_download":false,"updated":"u"}},"ack":"{ack}"}}"#
    )
}

fn member(
    share: &str,
    album: &str,
    image: &str,
    position: f64,
    taken: Option<&str>,
    ack: &str,
) -> String {
    let taken = taken.map_or("null".to_owned(), |t| format!(r#""{t}""#));
    format!(
        r#"{{"type":"shared_album_member.v1","data":{{"share_id":"{share}","album_id":"{album}","image_id":"{image}","position":{position},"aspect":1.5,"thumbhash":null,"taken_local":{taken},"taken_utc":null,"place":"Lisbon","file_name":null,"alt":"Photo"}},"ack":"{ack}"}}"#
    )
}

fn snapshot(shares: &[&str]) -> String {
    let ids: Vec<String> = shares.iter().map(|s| format!(r#""{s}""#)).collect();
    format!(
        r#"{{"type":"shared_album.set.v1","data":{{"share_ids":[{}]}}}}"#,
        ids.join(",")
    )
}

fn names(conn: &Connection) -> Vec<(String, String)> {
    let page = shared::albums_page(conn, None, 100).unwrap();
    page.items
        .into_iter()
        .map(|a| (a.share_id, a.album_id))
        .collect()
}

fn photos_of(conn: &Connection, share: &str, album: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut after = None;
    loop {
        let page = shared::album_page(conn, share, album, after.as_deref(), 2).unwrap();
        out.extend(page.items.into_iter().map(|m| m.image_id));
        match page.next {
            Some(next) => after = Some(next),
            None => return out,
        }
    }
}

fn two_shares() -> Store {
    let mut store = Store::open_in_memory().unwrap();
    let lines = [
        snapshot(&["s1", "s2"]),
        album("s1", "a1", "Trip", "position", "shared_album.v1:10:1:0"),
        album("s2", "a2", "alpha", "taken_desc", "shared_album.v1:10:2:0"),
        member("s1", "a1", "p1", 3.0, None, "shared_album_member.v1:11:1:1"),
        member("s1", "a1", "p2", 1.0, None, "shared_album_member.v1:11:1:2"),
        member("s1", "a1", "p3", 2.0, None, "shared_album_member.v1:11:1:3"),
        member(
            "s2",
            "a2",
            "p3",
            1.0,
            Some("2020-01-01T00:00:00"),
            "shared_album_member.v1:11:2:3",
        ),
        member(
            "s2",
            "a2",
            "p4",
            2.0,
            Some("2021-01-01T00:00:00"),
            "shared_album_member.v1:11:2:4",
        ),
        member(
            "s2",
            "a2",
            "p5",
            3.0,
            Some("2022-01-01T00:00:00"),
            "shared_album_member.v1:11:2:5",
        ),
    ];
    let outcome = apply_page(&mut store, &lines).unwrap();
    assert!(outcome.shared);
    store
}

#[test]
fn shared_albums_are_stored_in_their_own_tables_and_paged_by_name() {
    let store = two_shares();
    let conn = store.conn();
    let page = shared::albums_page(conn, None, 1).unwrap();
    assert_eq!(page.items[0].name, "alpha", "name order ignores case");
    assert_eq!(page.items[0].details, ShareDetails::Coarse);
    assert!(!page.items[0].allow_download);
    let next = shared::albums_page(conn, page.next.as_deref(), 1).unwrap();
    assert_eq!(next.items[0].album_id, "a1");
    assert_eq!(next.next, None);
    let own: i64 = conn
        .query_row("SELECT count(*) FROM albums", [], |r| r.get(0))
        .unwrap();
    assert_eq!(own, 0, "a shared album is not one of the person's own");
}

#[test]
fn an_album_pages_in_its_own_order_without_repeats() {
    let store = two_shares();
    let conn = store.conn();
    assert_eq!(
        photos_of(conn, "s1", "a1"),
        ["p2", "p3", "p1"],
        "by position"
    );
    assert_eq!(
        photos_of(conn, "s2", "a2"),
        ["p5", "p4", "p3"],
        "newest first"
    );
    assert!(
        shared::album_page(conn, "s1", "nope", None, 5)
            .unwrap()
            .items
            .is_empty()
    );
}

#[test]
fn a_withheld_field_stays_null() {
    let store = two_shares();
    let page = shared::album_page(store.conn(), "s1", "a1", None, 5).unwrap();
    assert!(
        page.items
            .iter()
            .all(|m| m.taken_local.is_none() && m.file_name.is_none())
    );
    assert!(
        page.items
            .iter()
            .all(|m| m.place.as_deref() == Some("Lisbon"))
    );
}

#[test]
fn the_acks_of_the_shared_kinds_are_checkpoints() {
    let mut store = Store::open_in_memory().unwrap();
    let outcome = apply_page(
        &mut store,
        &[
            album("s1", "a1", "Trip", "position", "shared_album.v1:10:1:0"),
            member("s1", "a1", "p1", 1.0, None, "shared_album_member.v1:11:1:1"),
        ],
    )
    .unwrap();
    let kinds: Vec<&str> = outcome.acks.iter().map(|a| a.kind.as_str()).collect();
    assert_eq!(kinds, ["shared_album.v1", "shared_album_member.v1"]);
    assert_eq!(checkpoints::all(store.conn()).unwrap().len(), 2);
}

#[test]
fn a_snapshot_withdraws_a_share_that_is_not_in_it_and_names_the_files_to_drop() {
    let mut store = two_shares();
    // p3 is in both shares: dropping s2 leaves it held by s1.
    let outcome = apply_page(&mut store, &[snapshot(&["s1"])]).unwrap();
    assert_eq!(names(store.conn()), [("s1".to_owned(), "a1".to_owned())]);
    let mut gone = outcome.shared_withdrawn.clone();
    gone.sort();
    assert_eq!(
        gone,
        ["p4", "p5"],
        "p3 is still in a share the person reads"
    );
    assert!(photos_of(store.conn(), "s2", "a2").is_empty());
    let outcome = apply_page(&mut store, &[snapshot(&[])]).unwrap();
    assert!(names(store.conn()).is_empty());
    assert_eq!(outcome.shared_withdrawn.len(), 3);
}

#[test]
fn a_snapshot_that_lists_every_share_changes_nothing() {
    let mut store = two_shares();
    let outcome = apply_page(&mut store, &[snapshot(&["s1", "s2", "s9"])]).unwrap();
    assert!(outcome.shared_withdrawn.is_empty());
    assert_eq!(names(store.conn()).len(), 2);
}

#[test]
fn deleting_a_member_or_an_album_names_the_pictures_left_unheld() {
    let mut store = two_shares();
    let line = r#"{"type":"shared_album_member.delete.v1","data":{"share_id":"s2","album_id":"a2","image_id":"p3"},"ack":"shared_album_member.v1:12:2:3"}"#;
    let outcome = apply_page(&mut store, &[line.to_owned()]).unwrap();
    assert!(outcome.shared_withdrawn.is_empty(), "s1 still holds p3");
    let line = r#"{"type":"shared_album.delete.v1","data":{"share_id":"s1","album_id":"a1"},"ack":"shared_album.v1:13:1:0"}"#;
    let outcome = apply_page(&mut store, &[line.to_owned()]).unwrap();
    let mut gone = outcome.shared_withdrawn;
    gone.sort();
    assert_eq!(gone, ["p1", "p2", "p3"]);
    assert_eq!(names(store.conn()), [("s2".to_owned(), "a2".to_owned())]);
}

#[test]
fn a_replayed_page_changes_nothing() {
    let mut store = two_shares();
    let before = photos_of(store.conn(), "s2", "a2");
    let line = member(
        "s2",
        "a2",
        "p4",
        2.0,
        Some("2021-01-01T00:00:00"),
        "shared_album_member.v1:11:2:4",
    );
    apply_page(&mut store, &[line]).unwrap();
    assert_eq!(photos_of(store.conn(), "s2", "a2"), before);
}

#[test]
fn a_reset_empties_the_shared_tables_too() {
    let mut store = two_shares();
    apply_page(
        &mut store,
        &[r#"{"type":"sync.reset.v1","data":{"reason":"pruned"}}"#.to_owned()],
    )
    .unwrap();
    assert!(names(store.conn()).is_empty());
    assert!(photos_of(store.conn(), "s1", "a1").is_empty());
}

#[test]
fn unreferenced_names_only_the_ids_no_share_holds() {
    let store = two_shares();
    let ask: Vec<String> = ["p1", "p9"].iter().map(|s| (*s).to_owned()).collect();
    assert_eq!(unreferenced(store.conn(), &ask).unwrap(), ["p9"]);
    assert!(unreferenced(store.conn(), &[]).unwrap().is_empty());
}

#[test]
fn a_cursor_of_another_read_is_refused() {
    let store = two_shares();
    assert!(shared::albums_page(store.conn(), Some("albums\u{1f}x\u{1f}y"), 5).is_err());
    assert!(shared::album_page(store.conn(), "s1", "a1", Some("garbage"), 5).is_err());
}

fn plan(conn: &Connection, sql: &str, params: &[&dyn ToSql]) -> String {
    let mut stmt = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
    let lines: Vec<String> = stmt
        .query_map(params, |row| row.get::<_, String>(3))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    lines.join("\n")
}

#[test]
fn every_statement_names_its_index_in_its_query_plan() {
    let store = two_shares();
    store.conn().execute_batch("ANALYZE").unwrap();
    let c = store.conn();
    let (n, s, a, k, i, l, p) = ("alpha", "s1", "a1", "2020", "p1", 51_i64, 1.5_f64);
    let cases: Vec<(&str, String, &str)> = vec![
        (
            "albums first",
            plan(c, shared::ALBUMS_FIRST_SQL, &[&l]),
            "shared_albums_by_name",
        ),
        (
            "albums after",
            plan(c, shared::ALBUMS_AFTER_SQL, &[&n, &s, &a, &l]),
            "shared_albums_by_name",
        ),
        (
            "position first",
            plan(c, shared::MEMBERS_POSITION_FIRST_SQL, &[&s, &a, &l]),
            "shared_members_by_position",
        ),
        (
            "position after",
            plan(c, shared::MEMBERS_POSITION_AFTER_SQL, &[&s, &a, &p, &i, &l]),
            "shared_members_by_position",
        ),
        (
            "taken asc first",
            plan(c, shared::MEMBERS_TAKEN_ASC_FIRST_SQL, &[&s, &a, &l]),
            "shared_members_by_taken",
        ),
        (
            "taken asc after",
            plan(
                c,
                shared::MEMBERS_TAKEN_ASC_AFTER_SQL,
                &[&s, &a, &k, &i, &l],
            ),
            "shared_members_by_taken",
        ),
        (
            "taken desc first",
            plan(c, shared::MEMBERS_TAKEN_DESC_FIRST_SQL, &[&s, &a, &l]),
            "shared_members_by_taken",
        ),
        (
            "taken desc after",
            plan(
                c,
                shared::MEMBERS_TAKEN_DESC_AFTER_SQL,
                &[&s, &a, &k, &i, &l],
            ),
            "shared_members_by_taken",
        ),
    ];
    for (name, text, index) in cases {
        assert!(text.contains(index), "{name} does not use {index}:\n{text}");
        assert!(!text.contains("TEMP B-TREE"), "{name} sorts:\n{text}");
        for line in text.lines() {
            assert!(
                !(line.starts_with("SCAN") && !line.contains("USING")),
                "{name} scans a table without an index:\n{text}"
            );
        }
    }
    let ids = std::rc::Rc::new(vec![rusqlite::types::Value::from("p1".to_owned())]);
    let held = plan(c, shared::STILL_HELD_SQL, &[&ids]);
    assert!(held.contains("shared_members_by_photo"), "{held}");
}
