//! The store's file: WAL, the schema version and the tables.

use op_phone_core::store::schema::CURRENT_VERSION;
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
            "local_assets",
            "photos",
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
