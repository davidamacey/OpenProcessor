//! The lookup of the phone's own copy of a photo, and its query plan.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{list_assets, record_hashes};
use op_phone_core::store::assets::{self, AssetKey, AssetState, LocalAsset, ResourceKind};
use op_phone_core::store::own_copy::{self, LOCAL_REF_OF_IMAGE_SQL};
use op_phone_core::store::{Store, StoreError};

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

#[test]
fn the_own_copy_of_a_photo_is_the_newest_asset_the_phone_still_has() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "old", &[Photo], 100, 1, AssetState::Uploaded);
    asset(&mut store, "film", &[Video], 110, 1, AssetState::Uploaded);
    asset(&mut store, "gone", &[Photo], 120, 1, AssetState::Verified);
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &["gone".to_owned()], 5))
        .unwrap();
    asset(&mut store, "waiting", &[Photo], 130, 1, AssetState::Hashed);
    let of = |id: &str| own_copy::local_ref_for_image(store.conn(), id).unwrap();
    assert_eq!(of("old-photo-1").as_deref(), Some("old"));
    assert_eq!(
        of("film-video-1"),
        None,
        "a video is not a photo's own copy"
    );
    assert_eq!(of("gone-photo-1"), None, "the phone deleted it");
    assert_eq!(
        of("waiting-photo-1"),
        None,
        "the server does not hold it yet"
    );
    assert_eq!(of("unknown"), None);
}

#[test]
fn the_lookup_names_its_index_in_its_query_plan() {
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
    let mut stmt = store
        .conn()
        .prepare(&format!("EXPLAIN QUERY PLAN {LOCAL_REF_OF_IMAGE_SQL}"))
        .unwrap();
    let id = "r5-photo-1";
    let lines: Vec<String> = stmt
        .query_map([id], |row| row.get::<_, String>(3))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let text = lines.join("\n");
    assert!(text.contains("local_assets_by_image"), "{text}");
    assert!(
        !text
            .lines()
            .any(|l| l.starts_with("SCAN") && !l.contains("USING")),
        "{text}"
    );
}
