//! The lists behind freeing up space and the delete syncs: which assets qualify, in what order, paged
//! how, and the plans of their statements.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{list_assets, record_hashes};
use op_phone_core::store::assets::{self, AssetKey, AssetState, LocalAsset, ResourceKind};
use op_phone_core::store::space::{
    DELETED_ON_SERVER_AFTER_SQL, DELETED_ON_SERVER_FIRST_SQL, DELETED_ORIGINALS_SQL,
    FREE_UP_AFTER_SQL, FREE_UP_FIRST_SQL, deleted_on_server, free_up_candidates,
};
use op_phone_core::store::{Store, StoreError};
use rusqlite::{Connection, ToSql};

fn key(local_ref: &str, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind,
    }
}

/// An asset of `kinds` created at `created_ms`, every resource 10 bytes, hashed, in `state`.
fn asset(
    store: &mut Store,
    local_ref: &str,
    kinds: &[ResourceKind],
    created_ms: i64,
    state: AssetState,
) {
    let listed: Vec<LocalAsset> = kinds
        .iter()
        .map(|kind| LocalAsset {
            key: key(local_ref, *kind),
            modified_ms: 1,
            size: Some(10),
            created_ms,
            original_name: None,
        })
        .collect();
    list_assets(store, &listed).unwrap();
    for item in &listed {
        let id = format!("{}-{}", local_ref, item.key.kind.as_str());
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

use ResourceKind::{AdjustmentData, PairedVideo, Photo};

#[test]
fn only_an_asset_all_of_whose_resources_are_verified_and_old_enough_is_a_candidate() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "old", &[Photo], 100, AssetState::Verified);
    asset(
        &mut store,
        "live",
        &[Photo, PairedVideo],
        200,
        AssetState::Verified,
    );
    asset(&mut store, "fresh", &[Photo], 900, AssetState::Verified);
    asset(&mut store, "waiting", &[Photo], 110, AssetState::Uploaded);
    asset(
        &mut store,
        "half",
        &[Photo, AdjustmentData],
        120,
        AssetState::Verified,
    );
    assets::set_state(
        store.conn(),
        &key("half", AdjustmentData),
        AssetState::Uploaded,
        None,
    )
    .unwrap();
    asset(&mut store, "gone", &[Photo], 130, AssetState::Verified);
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &["gone".to_owned()], 5))
        .unwrap();

    let page = free_up_candidates(store.conn(), 500, None, 50).unwrap();

    let found: Vec<(&str, u64)> = page
        .items
        .iter()
        .map(|a| (a.local_ref.as_str(), a.size_bytes))
        .collect();
    assert_eq!(
        found,
        [("old", 10), ("live", 20)],
        "oldest first, every resource's bytes counted; the unverified, the half verified, the fresh and the deleted are not offered"
    );
    assert_eq!(page.next, None);
}

#[test]
fn an_asset_with_no_original_is_never_a_candidate() {
    let mut store = Store::open_in_memory().unwrap();
    asset(
        &mut store,
        "recipe",
        &[AdjustmentData],
        1,
        AssetState::Verified,
    );
    assert!(
        free_up_candidates(store.conn(), 500, None, 50)
            .unwrap()
            .items
            .is_empty()
    );
}

#[test]
fn candidates_are_paged_by_a_cursor_that_belongs_to_the_cutoff() {
    let mut store = Store::open_in_memory().unwrap();
    for i in 0..5 {
        asset(
            &mut store,
            &format!("a{i}"),
            &[Photo, PairedVideo],
            i64::from(i),
            AssetState::Verified,
        );
    }
    let first = free_up_candidates(store.conn(), 500, None, 2).unwrap();
    let second = free_up_candidates(store.conn(), 500, first.next.as_deref(), 2).unwrap();
    let third = free_up_candidates(store.conn(), 500, second.next.as_deref(), 2).unwrap();

    let names = |page: &op_phone_core::store::browse::Page<_>| -> Vec<String> {
        page.items
            .iter()
            .map(|a: &op_phone_core::store::space::HeldAsset| a.local_ref.clone())
            .collect()
    };
    assert_eq!(names(&first), ["a0", "a1"]);
    assert_eq!(names(&second), ["a2", "a3"]);
    assert_eq!(names(&third), ["a4"]);
    assert_eq!(third.next, None);
    assert!(
        matches!(
            free_up_candidates(store.conn(), 400, first.next.as_deref(), 2),
            Err(StoreError::Invalid { .. })
        ),
        "a cursor made for another cutoff is refused"
    );
}

#[test]
fn the_assets_the_server_erased_are_listed_until_the_phone_loses_them_too() {
    let mut store = Store::open_in_memory().unwrap();
    asset(
        &mut store,
        "a",
        &[Photo, PairedVideo],
        10,
        AssetState::Verified,
    );
    asset(&mut store, "b", &[Photo], 20, AssetState::Verified);
    asset(&mut store, "c", &[Photo], 30, AssetState::Verified);
    for id in ["a-photo", "b-photo", "c-photo"] {
        assets::mark_server_deleted(store.conn(), id).unwrap();
    }
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &["c".to_owned()], 5))
        .unwrap();

    let first = deleted_on_server(store.conn(), None, 1).unwrap();
    let second = deleted_on_server(store.conn(), first.next.as_deref(), 1).unwrap();

    assert_eq!(first.items[0].local_ref, "a");
    assert_eq!(first.items[0].size_bytes, 20);
    assert_eq!(second.items[0].local_ref, "b");
    assert_eq!(second.next, None, "c left the phone: nothing to ask");
}

#[test]
fn what_the_phone_never_deleted_names_no_original() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "kept", &[Photo], 1, AssetState::Verified);
    asset(
        &mut store,
        "gone",
        &[Photo, PairedVideo],
        2,
        AssetState::Verified,
    );
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &["gone".to_owned()], 5))
        .unwrap();

    let found = op_phone_core::store::space::deleted_originals(
        store.conn(),
        &["kept".to_owned(), "gone".to_owned()],
    )
    .unwrap();

    assert_eq!(found, [("gone".to_owned(), "gone-photo".to_owned())]);
}

/// Give `local_ref`'s photo the image id `id`: two files with the same bytes.
fn same_bytes(store: &Store, local_ref: &str, id: &str) {
    store
        .conn()
        .execute(
            "UPDATE local_assets SET image_id = ?2 WHERE local_ref = ?1",
            [local_ref, id],
        )
        .unwrap();
}

#[test]
fn an_original_the_phone_still_holds_under_another_reference_is_not_offered() {
    // The other copy counts in every state it can be in with an image id: held by the server, or
    // read on the phone and not yet asked about (a moved file in the run that found the move).
    for other in [
        AssetState::Verified,
        AssetState::Present,
        AssetState::Hashed,
    ] {
        let mut store = Store::open_in_memory().unwrap();
        asset(&mut store, "first", &[Photo], 1, AssetState::Verified);
        asset(&mut store, "second", &[Photo], 2, other);
        same_bytes(&store, "first", "shared");
        same_bytes(&store, "second", "shared");
        let refs = ["first".to_owned(), "second".to_owned()];
        let delete = |store: &mut Store, local_ref: &str, at: i64| {
            store
                .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &[local_ref.to_owned()], at))
                .unwrap();
        };
        let offered = |store: &Store| {
            let listed: Vec<String> = assets::deleted_on_phone(store.conn(), None, 10)
                .unwrap()
                .items
                .into_iter()
                .map(|asset| asset.local_ref)
                .collect();
            let originals =
                op_phone_core::store::space::deleted_originals(store.conn(), &refs).unwrap();
            (listed, originals)
        };

        delete(&mut store, "first", 5);
        assert_eq!(
            offered(&store),
            (vec![], vec![]),
            "{other:?}: the phone still has the photo"
        );

        if other == AssetState::Hashed {
            continue;
        }
        delete(&mut store, "second", 6);
        let (listed, originals) = offered(&store);
        assert_eq!(listed, ["first", "second"], "{other:?}");
        assert_eq!(originals.len(), 2, "{other:?}");
    }
}

#[test]
fn freeing_up_the_remaining_copy_does_not_offer_the_earlier_deleted_one() {
    let mut store = Store::open_in_memory().unwrap();
    asset(&mut store, "first", &[Photo], 1, AssetState::Verified);
    asset(&mut store, "second", &[Photo], 2, AssetState::Verified);
    same_bytes(&store, "first", "shared");
    same_bytes(&store, "second", "shared");
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &["first".to_owned()], 5))
        .unwrap();

    // Free up space moved the other copy to the phone's trash and forgets it.
    let forgotten = store
        .write::<_, StoreError>(|tx| assets::forget(tx, &["second".to_owned()]))
        .unwrap();

    assert_eq!(forgotten, 1, "the resources of the references named");
    let offered = assets::deleted_on_phone(store.conn(), None, 10).unwrap();
    assert!(
        offered.items.is_empty(),
        "the library's copy is the only one left: {offered:?}"
    );
}

#[test]
fn back_up_again_returns_server_deleted_resources_to_the_queue() {
    let mut store = Store::open_in_memory().unwrap();
    asset(
        &mut store,
        "a",
        &[Photo, PairedVideo],
        1,
        AssetState::Verified,
    );
    assets::mark_server_deleted(store.conn(), "a-photo").unwrap();

    let n = store
        .write::<_, StoreError>(|tx| assets::requeue_server_deleted(tx, &["a".to_owned()]))
        .unwrap();

    assert_eq!(n, 2);
    let state = |k: ResourceKind| {
        assets::get(store.conn(), &key("a", k))
            .unwrap()
            .unwrap()
            .state
    };
    assert_eq!(state(Photo), AssetState::Hashed);
    assert!(
        deleted_on_server(store.conn(), None, 10)
            .unwrap()
            .items
            .is_empty()
    );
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
fn every_statement_of_the_lists_names_its_index_and_sorts_nothing() {
    let mut store = Store::open_in_memory().unwrap();
    for i in 0..3000 {
        let state = if i % 3 == 0 {
            AssetState::Verified
        } else {
            AssetState::Hashed
        };
        asset(
            &mut store,
            &format!("r{i:05}"),
            &[Photo],
            i64::from(i),
            state,
        );
    }
    store.conn().execute_batch("ANALYZE").unwrap();
    let c = store.conn();
    let (cutoff, created, local_ref, limit) = (2000_i64, 10_i64, "r00000", 50_i64);
    let list = std::rc::Rc::new(vec![rusqlite::types::Value::from("r00001".to_owned())]);

    for (name, found) in [
        (
            "free up, first page",
            plan(c, FREE_UP_FIRST_SQL, &[&cutoff, &limit]),
        ),
        (
            "free up, later page",
            plan(
                c,
                FREE_UP_AFTER_SQL,
                &[&cutoff, &created, &local_ref, &limit],
            ),
        ),
        (
            "server deleted, first page",
            plan(c, DELETED_ON_SERVER_FIRST_SQL, &[&limit]),
        ),
        (
            "server deleted, later page",
            plan(
                c,
                DELETED_ON_SERVER_AFTER_SQL,
                &[&created, &local_ref, &limit],
            ),
        ),
    ] {
        assert!(found.contains("local_assets_by_state"), "{name}:\n{found}");
        assert!(!found.contains("TEMP B-TREE"), "{name}:\n{found}");
    }
    let found = plan(c, DELETED_ORIGINALS_SQL, &[&list]);
    // The partial index holds only the rows the phone deleted: the rows of the list, not the table.
    assert!(
        found.contains("local_assets_deleted") && !found.contains("TEMP B-TREE"),
        "originals of the listed refs:\n{found}"
    );
    assert!(
        found.contains("local_assets_by_image"),
        "the other copies are found by image id:\n{found}"
    );
}
