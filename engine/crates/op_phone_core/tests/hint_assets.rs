//! The reader's list of backed-up assets and its mark, and the query plan of each statement.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{list_assets, record_hashes};
use op_phone_core::store::assets::{self, AssetKey, AssetState, LocalAsset, ResourceKind};
use op_phone_core::store::hint_assets::{
    self, MARK_HINTED_SQL, UNHINTED_AFTER_SQL, UNHINTED_FIRST_SQL, uploaded_assets,
};
use op_phone_core::store::{Store, StoreError};
use rusqlite::{Connection, ToSql};

fn key(local_ref: &str, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind,
    }
}

/// An asset of `kinds` created at `created_ms`, hashed, in `state`; a resource's image id is
/// `<local_ref>-<kind>` (and `<local_ref>-<kind>-<modified>` after a change).
fn asset(
    store: &mut Store,
    local_ref: &str,
    kinds: &[ResourceKind],
    created_ms: i64,
    modified_ms: i64,
    state: AssetState,
) {
    let listed: Vec<LocalAsset> = kinds
        .iter()
        .map(|kind| LocalAsset {
            key: key(local_ref, *kind),
            modified_ms,
            size: Some(10),
            created_ms,
            original_name: None,
        })
        .collect();
    list_assets(store, &listed).unwrap();
    for item in &listed {
        let id = format!("{}-{}-{modified_ms}", local_ref, item.key.kind.as_str());
        record_hashes(
            store,
            &item.key,
            &FileHashes {
                size: 10,
                sha256: format!("sha-{id}"),
                imohash: format!("imo-{id}"),
                image_id: id,
            },
        )
        .unwrap();
        assets::set_state(store.conn(), &item.key, state, None).unwrap();
    }
}

use ResourceKind::{Photo, Video};

fn refs(store: &Store, after: Option<&str>, limit: u32) -> (Vec<String>, Option<String>) {
    let page = uploaded_assets(store.conn(), after, limit).unwrap();
    (
        page.items.into_iter().map(|a| a.local_ref).collect(),
        page.next,
    )
}

#[test]
fn only_a_backed_up_original_still_on_the_phone_is_listed_oldest_first() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "b", &[Photo], 200, 1, AssetState::Uploaded);
    asset(&mut store, "a", &[Photo], 100, 1, AssetState::Verified);
    asset(&mut store, "c", &[Photo], 300, 1, AssetState::Present);
    asset(&mut store, "waiting", &[Photo], 110, 1, AssetState::Hashed);
    asset(&mut store, "film", &[Video], 120, 1, AssetState::Uploaded);
    asset(&mut store, "gone", &[Photo], 130, 1, AssetState::Uploaded);
    asset(
        &mut store,
        "erased",
        &[Photo],
        140,
        1,
        AssetState::ServerDeleted,
    );
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &["gone".to_owned()], 5))
        .unwrap();

    let (found, next) = refs(&store, None, 50);

    assert_eq!(
        found,
        ["a", "b", "c"],
        "a photo of the server, oldest first; not one waiting to upload, a video, one the phone deleted or one the server erased"
    );
    assert_eq!(next, None);
    let page = uploaded_assets(store.conn(), None, 1).unwrap();
    assert_eq!(
        page.items[0].image_id, "a-photo-1",
        "the id the server holds it under"
    );
}

#[test]
fn the_list_pages_by_keyset_without_repeats_while_assets_are_marked() {
    let mut store = Store::open_in_memory().unwrap();
    for n in 0..7_i64 {
        // Two share a creation time, so the reference breaks the tie.
        asset(
            &mut store,
            &format!("r{n}"),
            &[Photo],
            100 + n / 2,
            1,
            AssetState::Uploaded,
        );
    }
    let mut seen = Vec::new();
    let mut after = None;
    loop {
        let (page, next) = refs(&store, after.as_deref(), 3);
        store
            .write::<_, StoreError>(|tx| hint_assets::mark_hinted(tx, &page, 9))
            .unwrap();
        seen.extend(page);
        match next {
            Some(n) => after = Some(n),
            None => break,
        }
    }
    assert_eq!(seen, ["r0", "r1", "r2", "r3", "r4", "r5", "r6"]);
    assert!(refs(&store, None, 50).0.is_empty(), "every one is marked");
}

#[test]
fn an_asset_is_marked_once_and_a_marked_one_is_not_listed_again() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "a", &[Photo], 100, 1, AssetState::Uploaded);
    let both = ["a".to_owned(), "nope".to_owned()];
    let first = store
        .write::<_, StoreError>(|tx| hint_assets::mark_hinted(tx, &both, 9))
        .unwrap();
    let second = store
        .write::<_, StoreError>(|tx| hint_assets::mark_hinted(tx, &both, 10))
        .unwrap();
    assert_eq!((first, second), (1, 0));
    assert!(refs(&store, None, 5).0.is_empty());
    assert_eq!(
        store
            .write::<_, StoreError>(|tx| hint_assets::mark_hinted(tx, &[], 11))
            .unwrap(),
        0
    );
}

#[test]
fn a_changed_file_is_a_new_photo_and_is_read_again() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "a", &[Photo], 100, 1, AssetState::Uploaded);
    store
        .write::<_, StoreError>(|tx| hint_assets::mark_hinted(tx, &["a".to_owned()], 9))
        .unwrap();
    assert!(refs(&store, None, 5).0.is_empty());

    // The person edited the file: a later modification date, a new image id once hashed and uploaded.
    asset(&mut store, "a", &[Photo], 100, 2, AssetState::Uploaded);

    let page = uploaded_assets(store.conn(), None, 5).unwrap();
    assert_eq!(page.items.len(), 1, "read again");
    assert_eq!(page.items[0].image_id, "a-photo-2");
}

#[test]
fn a_cursor_of_another_read_is_refused() {
    let store = Store::open_in_memory().unwrap();
    assert!(uploaded_assets(store.conn(), Some("free_up:5\u{1f}1\u{1f}a"), 5).is_err());
    assert!(uploaded_assets(store.conn(), Some("unhinted\u{1f}x\u{1f}a"), 5).is_err());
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
    let mut store = Store::open_in_memory().unwrap();
    for n in 0..50_i64 {
        asset(
            &mut store,
            &format!("r{n}"),
            &[Photo],
            n,
            1,
            AssetState::Uploaded,
        );
    }
    store.conn().execute_batch("ANALYZE").unwrap();
    let c = store.conn();
    let (l, created, local, now) = (51_i64, 5_i64, "r5", 9_i64);
    let refs = std::rc::Rc::new(vec![rusqlite::types::Value::from("r5".to_owned())]);
    let cases = [
        (
            "first",
            plan(c, UNHINTED_FIRST_SQL, &[&l]),
            "local_assets_unhinted",
        ),
        (
            "after",
            plan(c, UNHINTED_AFTER_SQL, &[&created, &local, &l]),
            "local_assets_unhinted",
        ),
        (
            "mark",
            plan(c, MARK_HINTED_SQL, &[&refs, &now]),
            "PRIMARY KEY",
        ),
    ];
    for (name, text, index) in cases {
        assert!(text.contains(index), "{name} does not use {index}:\n{text}");
        assert!(!text.contains("TEMP B-TREE"), "{name} sorts:\n{text}");
        for line in text.lines() {
            assert!(
                // `rarray` is the bound list of references, one row per reference asked for.
                !(line.starts_with("SCAN") && !line.contains("USING") && !line.contains("rarray")),
                "{name} scans a table without an index:\n{text}"
            );
        }
    }
}
