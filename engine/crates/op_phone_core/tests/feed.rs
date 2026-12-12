//! The feed decoder: pages of lines into the store, the acks back, cut lines, replays and resets.

use op_phone_core::ack::Ack;
use op_phone_core::feed::{FeedError, LineSplitter, apply_page};
use op_phone_core::store::assets::{AssetKey, AssetState, LocalAsset, ResourceKind};
use op_phone_core::store::{Store, albums, assets, checkpoints, photos};

fn photo(id: &str, ack: &str) -> String {
    format!(
        r#"{{"type":"photo.v2","data":{{"image_id":"{id}","aspect":1.5,"thumbhash":null,"taken_local":null,"taken_utc":null,"favourite":false,"in_timeline":true,"media":"photo","duration_s":null,"stack_id":null,"stack_pick":null,"badges":[],"alt":"a","updated":"u"}},"ack":"{ack}"}}"#
    )
}

/// The photos an album holds, read from the membership rows themselves (the paged read joins the
/// photos, which cannot show that a membership row is gone).
#[expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; a broken fixture should panic"
)]
fn member_ids(conn: &rusqlite::Connection, album_id: &str) -> Vec<String> {
    let mut stmt = conn
        .prepare(
            "SELECT image_id FROM album_members WHERE album_id = ?1 ORDER BY position, image_id",
        )
        .unwrap();
    stmt.query_map([album_id], |row| row.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn album(id: &str, ack: &str) -> String {
    format!(
        r#"{{"type":"album.v1","data":{{"album_id":"{id}","name":"n","cover_image_id":null,"count":1,"sort":"manual","updated":"u"}},"ack":"{ack}"}}"#
    )
}

fn member(album_id: &str, image_id: &str, ack: &str) -> String {
    format!(
        r#"{{"type":"album_member.v1","data":{{"album_id":"{album_id}","image_id":"{image_id}","position":1.0}},"ack":"{ack}"}}"#
    )
}

fn delete_photo(id: &str, ack: &str) -> String {
    format!(r#"{{"type":"photo.delete.v2","data":{{"image_id":"{id}"}},"ack":"{ack}"}}"#)
}

const RESET: &str = r#"{"type":"sync.reset.v1","data":{"reason":"pruned"}}"#;

fn ack(text: &str) -> Ack {
    Ack::parse(text).expect("test store")
}

#[test]
fn a_photos_hdr_kind_is_stored_and_read_back() {
    let mut store = Store::open_in_memory().unwrap();
    let line = photo("p1", "photo.v2:10:1:0")
        .replace(r#""updated":"u""#, r#""updated":"u","hdr_kind":"hlg""#);
    apply_page(&mut store, &[line, photo("p2", "photo.v2:10:2:0")]).unwrap();
    let kind = |id: &str| photos::get(store.conn(), id).unwrap().unwrap().hdr_kind;
    assert_eq!(kind("p1"), Some(op_phone_core::wire::HdrKind::Hlg));
    assert_eq!(kind("p2"), None, "a row the server has not read stays null");
}

#[test]
fn a_page_is_stored_and_its_last_ack_per_kind_is_returned() {
    let mut store = Store::open_in_memory().unwrap();
    let page = [
        photo("p1", "photo.v2:10:1:0"),
        photo("p2", "photo.v2:10:2:0"),
        album("a1", "album.v1:11:1:0"),
        member("a1", "p1", "album_member.v1:12:1:1"),
    ];
    let outcome = apply_page(&mut store, &page).unwrap();
    assert_eq!(
        outcome.acks,
        [
            ack("album.v1:11:1:0"),
            ack("album_member.v1:12:1:1"),
            ack("photo.v2:10:2:0")
        ]
    );
    assert!(!outcome.reset && outcome.withdrawn.is_empty());
    assert_eq!(photos::count(store.conn()).unwrap(), 2);
    assert_eq!(member_ids(store.conn(), "a1").len(), 1);
    assert_eq!(
        checkpoints::get(store.conn(), "photo.v2").unwrap(),
        Some(ack("photo.v2:10:2:0"))
    );
}

#[test]
fn a_line_cut_by_the_connection_waits_for_its_rest() {
    let first = photo("p1", "photo.v2:10:1:0");
    let second = photo("p2", "photo.v2:10:2:0");
    let stream = format!("{first}\n{second}\n");
    let bytes = stream.as_bytes();
    let cut = first.len() + 1 + 20; // inside the second line
    let mut splitter = LineSplitter::new();
    let lines = splitter.push(&bytes[..cut]).unwrap();
    assert_eq!(lines, std::slice::from_ref(&first));
    assert!(splitter.has_partial_line());
    let rest = splitter.push(&bytes[cut..]).unwrap();
    assert_eq!(rest, [second]);
    assert!(!splitter.has_partial_line());

    let mut store = Store::open_in_memory().unwrap();
    apply_page(&mut store, &lines).unwrap();
    assert_eq!(photos::count(store.conn()).unwrap(), 1);
    // The stream was cut for good: the half line is dropped and the stream starts again from the ack.
    let mut splitter = LineSplitter::new();
    splitter.push(&bytes[..cut]).unwrap();
    splitter.discard_partial();
    assert!(!splitter.has_partial_line());
}

#[test]
fn a_cut_at_every_byte_gives_the_same_lines() {
    let stream = format!(
        "{}\n\r\n{}\n",
        photo("p1", "photo.v2:1:1:0"),
        album("a1", "album.v1:2:1:0")
    );
    let whole = LineSplitter::new().push(stream.as_bytes()).unwrap();
    assert_eq!(whole.len(), 2);
    for cut in 0..=stream.len() {
        let mut splitter = LineSplitter::new();
        let mut lines = splitter.push(&stream.as_bytes()[..cut]).unwrap();
        lines.extend(splitter.push(&stream.as_bytes()[cut..]).unwrap());
        assert_eq!(lines, whole, "cut at {cut}");
    }
}

#[test]
fn a_replayed_page_changes_nothing_and_never_moves_a_checkpoint_back() {
    let mut store = Store::open_in_memory().unwrap();
    let old = [photo("p1", "photo.v2:10:1:0")];
    let new = [photo("p2", "photo.v2:20:1:0")];
    apply_page(&mut store, &old).unwrap();
    apply_page(&mut store, &new).unwrap();
    let before = photos::count(store.conn()).unwrap();
    let replay = apply_page(&mut store, &old).unwrap();
    assert_eq!(photos::count(store.conn()).unwrap(), before);
    assert_eq!(
        replay.acks,
        [ack("photo.v2:20:1:0")],
        "the stored, newer checkpoint is returned"
    );
    assert_eq!(
        checkpoints::get(store.conn(), "photo.v2").unwrap(),
        Some(ack("photo.v2:20:1:0"))
    );
}

#[test]
fn a_page_with_a_bad_line_is_stored_as_nothing() {
    let mut store = Store::open_in_memory().unwrap();
    let page = [
        photo("p1", "photo.v2:10:1:0"),
        r#"{"type":"photo.v9","data":{},"ack":"x"}"#.to_owned(),
    ];
    match apply_page(&mut store, &page) {
        Err(FeedError::Line { index: 1, .. }) => {}
        other => panic!("{other:?}"),
    }
    let bad_ack = [photo("p1", "photo.v2:10:1:0"), photo("p2", "not an ack")];
    assert!(matches!(
        apply_page(&mut store, &bad_ack),
        Err(FeedError::Ack(_))
    ));
    assert_eq!(photos::count(store.conn()).unwrap(), 0);
    assert!(checkpoints::all(store.conn()).unwrap().is_empty());
}

#[test]
fn a_reset_empties_the_synced_tables_and_the_checkpoints_and_keeps_the_rest() {
    let mut store = Store::open_in_memory().unwrap();
    apply_page(
        &mut store,
        &[
            photo("p1", "photo.v2:10:1:0"),
            album("a1", "album.v1:11:1:0"),
            member("a1", "p1", "album_member.v1:12:1:1"),
        ],
    )
    .unwrap();
    let key = AssetKey {
        local_ref: "L1".into(),
        kind: ResourceKind::Photo,
    };
    assets::sync(
        store.conn(),
        &[LocalAsset {
            key: key.clone(),
            modified_ms: 1,
            size: Some(2),
            created_ms: 3,
            original_name: None,
        }],
    )
    .unwrap();

    let outcome = apply_page(&mut store, &[RESET.to_owned()]).unwrap();
    assert!(outcome.reset);
    assert!(outcome.acks.is_empty());
    assert_eq!(photos::count(store.conn()).unwrap(), 0);
    assert!(albums::get_album(store.conn(), "a1").unwrap().is_none());
    assert!(member_ids(store.conn(), "a1").is_empty());
    assert!(checkpoints::all(store.conn()).unwrap().is_empty());
    assert!(
        assets::get(store.conn(), &key).unwrap().is_some(),
        "the shell's assets stay"
    );

    // The re-sync after a reset stores again from the start.
    apply_page(&mut store, &[photo("p1", "photo.v2:5:1:0")]).unwrap();
    assert_eq!(photos::count(store.conn()).unwrap(), 1);
}

#[test]
fn a_delete_line_removes_the_photo_its_memberships_and_names_it_for_the_cache() {
    let mut store = Store::open_in_memory().unwrap();
    apply_page(
        &mut store,
        &[
            photo("p1", "photo.v2:10:1:0"),
            photo("p2", "photo.v2:10:2:0"),
            album("a1", "album.v1:11:1:0"),
            member("a1", "p1", "album_member.v1:12:1:1"),
            member("a1", "p2", "album_member.v1:12:1:2"),
        ],
    )
    .unwrap();
    let outcome = apply_page(&mut store, &[delete_photo("p1", "photo.v2:20:1:0")]).unwrap();
    assert_eq!(outcome.withdrawn, ["p1"]);
    assert!(photos::get(store.conn(), "p1").unwrap().is_none());
    assert!(photos::get(store.conn(), "p2").unwrap().is_some());
    assert_eq!(member_ids(store.conn(), "a1"), ["p2"]);
}

#[test]
fn album_and_membership_deletes_apply() {
    let mut store = Store::open_in_memory().unwrap();
    apply_page(
        &mut store,
        &[
            album("a1", "album.v1:1:1:0"),
            photo("p1", "photo.v2:1:1:0"),
            member("a1", "p1", "album_member.v1:1:1:1"),
        ],
    )
    .unwrap();
    let gone_member = r#"{"type":"album_member.delete.v1","data":{"album_id":"a1","image_id":"p1"},"ack":"album_member.v1:2:1:1"}"#;
    apply_page(&mut store, &[gone_member.to_owned()]).unwrap();
    assert!(member_ids(store.conn(), "a1").is_empty());
    apply_page(&mut store, &[member("a1", "p1", "album_member.v1:3:1:1")]).unwrap();
    let gone_album =
        r#"{"type":"album.delete.v1","data":{"album_id":"a1"},"ack":"album.v1:4:1:0"}"#;
    apply_page(&mut store, &[gone_album.to_owned()]).unwrap();
    assert!(albums::get_album(store.conn(), "a1").unwrap().is_none());
    assert!(member_ids(store.conn(), "a1").is_empty());
}

#[test]
fn a_delete_line_marks_the_local_asset_server_deleted() {
    let mut store = Store::open_in_memory().unwrap();
    let photo_key = AssetKey {
        local_ref: "L1".into(),
        kind: ResourceKind::Photo,
    };
    let clip_key = AssetKey {
        local_ref: "L1".into(),
        kind: ResourceKind::PairedVideo,
    };
    let other = AssetKey {
        local_ref: "L2".into(),
        kind: ResourceKind::Photo,
    };
    let listed: Vec<LocalAsset> = [&photo_key, &clip_key, &other]
        .into_iter()
        .map(|key| LocalAsset {
            key: key.clone(),
            modified_ms: 1,
            size: Some(2),
            created_ms: 3,
            original_name: None,
        })
        .collect();
    assets::sync(store.conn(), &listed).unwrap();
    for (key, id) in [(&photo_key, "p1"), (&clip_key, "clip"), (&other, "p2")] {
        let hashes = op_phone_core::content_key::FileHashes {
            size: 2,
            sha256: "s".into(),
            imohash: "i".into(),
            image_id: id.into(),
        };
        assets::record_hashes(store.conn(), key, &hashes).unwrap();
    }
    apply_page(&mut store, &[delete_photo("p1", "photo.v2:20:1:0")]).unwrap();
    let state = |key: &AssetKey| assets::get(store.conn(), key).unwrap().unwrap().state;
    assert_eq!(state(&photo_key), AssetState::ServerDeleted);
    assert_eq!(
        state(&clip_key),
        AssetState::ServerDeleted,
        "the asset's other resources follow"
    );
    assert_eq!(state(&other), AssetState::Hashed);
}

#[test]
fn sync_complete_moves_every_kind_to_the_horizon() {
    let mut store = Store::open_in_memory().unwrap();
    apply_page(&mut store, &[photo("p1", "photo.v2:10:1:0")]).unwrap();
    let complete = r#"{"type":"sync.complete.v1","data":{"horizon":"300","acks":["photo.v2:300:0:0","album.v1:300:0:0","album_member.v1:300:0:0"]},"ack":"photo.v2:300:0:0"}"#;
    let outcome = apply_page(&mut store, &[complete.to_owned()]).unwrap();
    assert_eq!(outcome.horizon.as_deref(), Some("300"));
    assert_eq!(
        outcome.acks,
        [
            ack("album.v1:300:0:0"),
            ack("album_member.v1:300:0:0"),
            ack("photo.v2:300:0:0")
        ]
    );
}

fn photo_with_etag(id: &str, etag: &str, ack: &str) -> String {
    photo(id, ack).replace(
        r#""updated":"u""#,
        &format!(r#""updated":"u","content_etag":"{etag}""#),
    )
}

#[test]
fn a_row_with_a_new_etag_marks_the_photo_refreshed_and_keeps_its_albums() {
    let mut store = Store::open_in_memory().unwrap();
    apply_page(
        &mut store,
        &[
            photo_with_etag("p1", "aaa", "photo.v2:10:1:0"),
            album("a1", "album.v1:10:2:0"),
            member("a1", "p1", "album_member.v1:10:3:0"),
        ],
    )
    .unwrap();
    let outcome = apply_page(
        &mut store,
        &[photo_with_etag("p1", "bbb", "photo.v2:10:4:0")],
    )
    .unwrap();
    assert_eq!(outcome.refreshed, vec!["p1".to_string()]);
    assert_eq!(
        photos::get(store.conn(), "p1")
            .unwrap()
            .unwrap()
            .content_etag
            .as_deref(),
        Some("bbb")
    );
    assert_eq!(member_ids(store.conn(), "a1"), vec!["p1".to_string()]);
}

#[test]
fn a_row_with_the_same_etag_or_a_first_etag_refreshes_nothing() {
    let mut store = Store::open_in_memory().unwrap();
    apply_page(&mut store, &[photo("p1", "photo.v2:10:1:0")]).unwrap();
    let first = apply_page(
        &mut store,
        &[photo_with_etag("p1", "aaa", "photo.v2:10:2:0")],
    )
    .unwrap();
    assert!(first.refreshed.is_empty(), "no stored etag, nothing stale");
    let same = apply_page(
        &mut store,
        &[photo_with_etag("p1", "aaa", "photo.v2:10:3:0")],
    )
    .unwrap();
    assert!(same.refreshed.is_empty());
    let new_photo = apply_page(
        &mut store,
        &[photo_with_etag("p2", "zzz", "photo.v2:10:4:0")],
    )
    .unwrap();
    assert!(new_photo.refreshed.is_empty());
}
