//! The store's file: WAL, the schema version and the tables.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers of the migration test panic on a broken fixture"
)]

use op_phone_core::store::assets::{self, AssetKey, AssetState, ResourceKind};
use op_phone_core::store::counts::backup_counts;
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
            "freeing",
            "hint_queue",
            "local_assets",
            "photos",
            "shared_album_members",
            "shared_albums",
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

/// A file at version 3 holding 50 hashed resources and 50 queued uploads.
fn version_3_file(path: &std::path::Path) {
    let conn = rusqlite::Connection::open(path).unwrap();
    for script in &MIGRATIONS[..3] {
        conn.execute_batch(script).unwrap();
    }
    for n in 0..50 {
        conn.execute(
            "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, size, created_ms,
                                       image_id, imohash, sha256, state, last_error)
             VALUES (?1, 'photo', ?2, ?3, ?2, ?4, ?5, ?6, 'absent', 'old')",
            rusqlite::params![
                format!("L{n:03}"),
                n,
                1000 + n,
                format!("id{n:03}"),
                format!("imo{n:03}"),
                format!("sha{n:03}")
            ],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO uploads (local_ref, resource_kind, state, attempts, next_attempt_at, last_error)
             VALUES (?1, 'photo', 'queued', ?2, ?3, 'later')",
            rusqlite::params![format!("L{n:03}"), n % 4, 100 + n],
        )
        .unwrap();
    }
    conn.pragma_update(None, "user_version", 3).unwrap();
    drop(conn);
}

#[test]
fn a_version_3_file_with_hashes_and_queued_uploads_migrates_with_every_row_kept() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite");
    version_3_file(&path);

    let store = Store::open(&path).unwrap();

    assert_eq!(count(&store, "local_assets"), 50, "no resource lost");
    assert_eq!(
        count(&store, "uploads"),
        50,
        "no queued upload lost to a cascade"
    );
    let (sha, size, deleted, attempts_exported): (String, Option<i64>, Option<i64>, i64) = store
        .conn()
        .query_row(
            "SELECT sha256, size, local_deleted_ms, export_attempts FROM local_assets
             WHERE local_ref = 'L007'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!(
        (sha.as_str(), size, deleted, attempts_exported),
        ("sha007", Some(1007), None, 0)
    );
    let queued: (i64, i64, String) = store
        .conn()
        .query_row(
            "SELECT attempts, next_attempt_at, last_error FROM uploads WHERE local_ref = 'L007'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap();
    assert_eq!(queued, (3, 107, "later".to_owned()));
    let broken: Vec<String> = store
        .conn()
        .prepare("PRAGMA foreign_key_check")
        .unwrap()
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert!(broken.is_empty(), "{broken:?}");
    let foreign: bool = store
        .conn()
        .pragma_query_value(None, "foreign_keys", |r| r.get(0))
        .unwrap();
    assert!(foreign, "foreign keys are back on after the migration");
    // The cascade of a deleted resource still removes its upload.
    store
        .conn()
        .execute("DELETE FROM local_assets WHERE local_ref = 'L007'", [])
        .unwrap();
    assert_eq!(count(&store, "uploads"), 49);
    assert_new_shape(&store);
}

/// What a migrated file allows and which indexes it has.
fn assert_new_shape(store: &Store) {
    // A size of NULL is allowed now, and the new columns and indexes exist.
    store
        .conn()
        .execute(
            "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, created_ms, state)
             VALUES ('NEW', 'video', 1, 1, 'new')",
            [],
        )
        .unwrap();
    let indexes: Vec<String> = store
        .conn()
        .prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL AND tbl_name IN ('local_assets', 'uploads') ORDER BY name")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(
        indexes,
        [
            "local_assets_by_image",
            "local_assets_by_state",
            "local_assets_deleted",
            "local_assets_export_failed",
            "local_assets_unhinted",
            "uploads_due",
            "uploads_failed",
        ]
    );
}

#[test]
fn a_version_6_file_gains_the_etag_column_with_every_photo_kept() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite");
    let conn = rusqlite::Connection::open(&path).unwrap();
    for script in &MIGRATIONS[..6] {
        conn.execute_batch(script).unwrap();
    }
    for n in 0..20 {
        conn.execute(
            "INSERT INTO photos (image_id, aspect, favourite, in_timeline, media, badges, alt, updated)
             VALUES (?1, 1.0, 1, 1, 'photo', '[]', 'a', 'u')",
            [format!("p{n}")],
        )
        .unwrap();
    }
    conn.pragma_update(None, "user_version", 6).unwrap();
    drop(conn);

    let store = Store::open(&path).unwrap();

    assert_eq!(count(&store, "photos"), 20, "no photo lost");
    let (fav, etag): (i64, Option<String>) = store
        .conn()
        .query_row(
            "SELECT favourite, content_etag FROM photos WHERE image_id = 'p7'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!((fav, etag), (1, None));
}

#[test]
fn a_version_8_file_gains_the_hinted_mark_with_every_asset_kept_unread() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v8.sqlite");
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        for script in &MIGRATIONS[..8] {
            conn.execute_batch(script).unwrap();
        }
        conn.pragma_update(None, "user_version", 8).unwrap();
        conn.execute(
            "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, size, created_ms, image_id,
                                       sha256, state)
             VALUES ('a', 'photo', 1, 10, 100, 'img-a', 'sha-a', 'uploaded')",
            [],
        )
        .unwrap();
    }
    let store = Store::open(&path).unwrap();
    let hinted: Option<i64> = store
        .conn()
        .query_row(
            "SELECT hinted_ms FROM local_assets WHERE local_ref = 'a'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(hinted, None, "an asset is unread until the reader marks it");
    let listed = op_phone_core::store::hint_assets::uploaded_assets(store.conn(), None, 5).unwrap();
    assert_eq!(listed.items.len(), 1);
}

#[test]
fn a_version_10_file_gains_the_list_of_photos_being_freed_with_every_asset_kept() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v10.sqlite");
    {
        let conn = rusqlite::Connection::open(&path).unwrap();
        for script in &MIGRATIONS[..10] {
            conn.execute_batch(script).unwrap();
        }
        conn.pragma_update(None, "user_version", 10).unwrap();
        conn.execute(
            "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, size, created_ms, image_id, state)
             VALUES ('a', 'photo', 1, 10, 100, 'img-a', 'verified')",
            [],
        )
        .unwrap();
    }
    let store = Store::open(&path).unwrap();
    assert_eq!(count(&store, "freeing"), 0);
    assert_eq!(count(&store, "local_assets"), 1);
}

/// A late answer to the file before an edit left the edited photo held and without a hash; a
/// store of any version before the repair can hold such rows.
#[test]
fn a_photo_whose_edit_was_taken_for_backed_up_is_read_and_sent_after_the_update() {
    for version in [9_usize, 10, 11] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stuck.sqlite");
        {
            let conn = rusqlite::Connection::open(&path).unwrap();
            for script in &MIGRATIONS[..version] {
                conn.execute_batch(script).unwrap();
            }
            conn.pragma_update(None, "user_version", i64::try_from(version).unwrap())
                .unwrap();
            for (name, state, sha256, deleted) in [
                ("present", "present", None, None),
                ("uploaded", "uploaded", None, None),
                ("verified", "verified", None, None),
                ("absent", "absent", None, None),
                ("hashed", "hashed", None, None),
                ("whole", "verified", Some("sha"), None),
                ("gone", "verified", None, Some(5)),
                ("erased", "server_deleted", None, None),
            ] {
                conn.execute(
                    "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, size, created_ms, image_id,
                                               imohash, sha256, state, local_deleted_ms, last_error)
                     VALUES (?1, 'photo', 2, 10, 100, 'img-' || ?1, 'imo', ?2, ?3, ?4, 'old')",
                    rusqlite::params![name, sha256, state, deleted],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO uploads (local_ref, resource_kind, state) VALUES (?1, 'photo', 'done')",
                    [name],
                )
                .unwrap();
            }
        }
        let store = Store::open(&path).unwrap();

        let to_read: Vec<_> = assets::to_export(store.conn(), 0, 50)
            .unwrap()
            .into_iter()
            .map(|row| {
                let bare = (row.image_id, row.imohash, row.last_error);
                assert_eq!(bare, (None, None, None), "{}", row.key.local_ref);
                row.key.local_ref
            })
            .collect();
        assert_eq!(
            to_read,
            ["verified", "uploaded", "present", "hashed", "absent"],
            "from version {version}"
        );
        assert_eq!(count(&store, "uploads"), 3, "only the others keep theirs");
        let counts = backup_counts(store.conn()).unwrap();
        assert_eq!((counts.waiting, counts.backed_up), (5, 2));
        let key = |name: &str| AssetKey {
            local_ref: name.into(),
            kind: ResourceKind::Photo,
        };
        for (name, state) in [
            ("whole", AssetState::Verified),
            ("gone", AssetState::Verified),
            ("erased", AssetState::ServerDeleted),
        ] {
            let kept = assets::get(store.conn(), &key(name)).unwrap().unwrap();
            assert_eq!(kept.state, state, "{name}");
            assert_eq!(kept.image_id, Some(format!("img-{name}")));
        }
    }
}
