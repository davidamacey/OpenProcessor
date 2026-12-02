//! The store's file: WAL, the schema version and the tables.

use op_phone_core::store::schema::{CURRENT_VERSION, MIGRATIONS};
use op_phone_core::store::{Store, StoreError};

fn tables(store: &Store) -> Vec<String> {
    let mut stmt = store
        .conn()
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .expect("prepare");
    stmt.query_map([], |row| row.get(0))
        .expect("query")
        .map(|name| name.expect("a name"))
        .collect()
}

#[test]
fn a_new_store_has_the_tables_and_the_current_version() {
    let store = Store::open_in_memory().unwrap();
    let version: u32 = store
        .conn()
        .pragma_query_value(None, "user_version", |r| r.get(0))
        .unwrap();
    assert_eq!(version, CURRENT_VERSION);
    assert_eq!(
        tables(&store),
        [
            "album_members",
            "albums",
            "checkpoints",
            "hint_queue",
            "local_assets",
            "photos",
            "sqlite_sequence",
            "uploads"
        ]
    );
}

#[test]
fn a_file_store_is_in_wal_mode_and_reopens_without_migrating_again() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite");
    drop(Store::open(&path).unwrap());
    let store = Store::open(&path).unwrap();
    let mode: String = store
        .conn()
        .pragma_query_value(None, "journal_mode", |r| r.get(0))
        .unwrap();
    assert_eq!(mode, "wal");
    let foreign: bool = store
        .conn()
        .pragma_query_value(None, "foreign_keys", |r| r.get(0))
        .unwrap();
    assert!(foreign);
}

#[test]
fn a_store_written_by_a_newer_app_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite");
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.pragma_update(None, "user_version", CURRENT_VERSION + 1)
        .unwrap();
    drop(conn);
    match Store::open(&path) {
        Err(StoreError::NewerThanApp { found, supported }) => {
            assert_eq!((found, supported), (CURRENT_VERSION + 1, CURRENT_VERSION));
        }
        other => panic!("expected NewerThanApp, got {other:?}"),
    }
}

const PHOTO_V1: &str = "INSERT INTO photos VALUES ('p1', 1.5, NULL, NULL, NULL, 0, 1, 'photo', NULL, NULL, NULL, '[]', 'Photo', 'u')";

fn count(store: &Store, table: &str) -> i64 {
    store
        .conn()
        .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
        .expect("a count")
}

#[test]
fn a_store_of_photo_v1_rows_is_emptied_and_filled_again_by_the_next_sync() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite");
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute_batch(MIGRATIONS[0]).unwrap();
    conn.execute(PHOTO_V1, []).unwrap();
    conn.execute(
        "INSERT INTO albums VALUES ('a1', 'Trip', NULL, 1, 'manual', 'u')",
        [],
    )
    .unwrap();
    conn.execute("INSERT INTO album_members VALUES ('a1', 'p1', 1.0)", [])
        .unwrap();
    conn.execute(
        "INSERT INTO checkpoints VALUES ('photo.v1', 'photo.v1:1:1:0')",
        [],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, size, created_ms, state)
         VALUES ('L1', 'photo', 1, 10, 1, 'new')",
        [],
    )
    .unwrap();
    conn.pragma_update(None, "user_version", 1).unwrap();
    drop(conn);

    let store = Store::open(&path).unwrap();

    for table in ["photos", "albums", "album_members", "checkpoints"] {
        assert_eq!(count(&store, table), 0, "{table} is emptied");
    }
    assert_eq!(
        count(&store, "local_assets"),
        1,
        "what the shell exported stays"
    );
    let version: u32 = store
        .conn()
        .pragma_query_value(None, "user_version", |r| r.get(0))
        .unwrap();
    assert_eq!(version, CURRENT_VERSION);
}

#[test]
fn a_hdr_word_the_contract_does_not_name_is_refused_by_the_table() {
    let store = Store::open_in_memory().unwrap();
    let bad = store.conn().execute(
        "INSERT INTO photos (image_id, aspect, favourite, in_timeline, media, badges, alt, updated, hdr_kind)
         VALUES ('p1', 1.0, 0, 1, 'photo', '[]', 'a', 'u', 'dolby')",
        [],
    );
    assert!(bad.is_err());
}
