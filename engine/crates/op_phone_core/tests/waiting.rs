//! What is left to back up, read from the local queue alone (no server): the totals the status card
//! shows and the files behind them, paged.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{
    apply_check, apply_verify, check_batch, list_assets, record_hashes, verify_batch,
};
use op_phone_core::store::assets::{AssetKey, LocalAsset, ResourceKind};
use op_phone_core::store::counts::{COUNTS_SQL, backup_counts};
use op_phone_core::store::waiting::{
    WAITING_FIRST_SQL, WAITING_TOTALS_SQL, waiting, waiting_totals,
};
use op_phone_core::store::{Store, StoreError};
use op_phone_core::wire::{BackupPresence, CheckResult, VerifyOutcome, VerifyResult};

fn key(local_ref: &str, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind,
    }
}

fn listed(local_ref: &str, kind: ResourceKind, created_ms: i64, size: Option<u64>) -> LocalAsset {
    LocalAsset {
        key: key(local_ref, kind),
        modified_ms: 1,
        size,
        created_ms,
        original_name: None,
    }
}

fn verified(store: &mut Store, local_ref: &str) {
    let k = key(local_ref, ResourceKind::Photo);
    let hashes = FileHashes {
        size: 10,
        sha256: format!("sha-{local_ref}"),
        imohash: format!("imo-{local_ref}"),
        image_id: format!("id-{local_ref}"),
    };
    record_hashes(store, &k, &hashes).unwrap();
    let present = [CheckResult {
        item_ref: format!("photo:{local_ref}"),
        state: BackupPresence::Present,
    }];
    let asked = check_batch(store).unwrap();
    apply_check(store, &asked, &present).unwrap();
    let kept = [VerifyOutcome {
        item_ref: format!("photo:{local_ref}"),
        result: VerifyResult::Kept,
        reason: None,
    }];
    let asked = verify_batch(store).unwrap();
    apply_verify(store, &asked, &kept).unwrap();
}

#[test]
fn the_totals_count_what_is_left_and_its_size_and_say_how_many_have_no_size_yet() {
    let mut store = Store::open_in_memory().unwrap();
    list_assets(
        &mut store,
        &[
            listed("a", ResourceKind::Photo, 1, Some(1_000)),
            listed("b", ResourceKind::Video, 2, Some(5_000)),
            listed("c", ResourceKind::Photo, 3, None),
            listed("d", ResourceKind::Photo, 4, Some(200)),
        ],
    )
    .unwrap();
    verified(&mut store, "d");

    let totals = waiting_totals(store.conn()).unwrap();
    assert_eq!(
        (totals.count, totals.bytes, totals.unsized_count),
        (3, 6_000, 1)
    );
    assert_eq!(
        totals.count,
        backup_counts(store.conn()).unwrap().waiting,
        "the card's count and the list are the same set"
    );
}

#[test]
fn nothing_left_is_zero_not_an_error() {
    let store = Store::open_in_memory().unwrap();
    let totals = waiting_totals(store.conn()).unwrap();
    assert_eq!(
        (totals.count, totals.bytes, totals.unsized_count),
        (0, 0, 0)
    );
    assert!(waiting(store.conn(), None, 10).unwrap().items.is_empty());
}

#[test]
fn the_files_left_are_paged_without_a_repeat_or_a_skip_and_leave_out_the_backed_up() {
    let mut store = Store::open_in_memory().unwrap();
    let all: Vec<LocalAsset> = (0..25)
        .map(|i| {
            listed(
                &format!("r{i:02}"),
                ResourceKind::Photo,
                i64::from(i) * 1000,
                Some(10),
            )
        })
        .collect();
    list_assets(&mut store, &all).unwrap();
    verified(&mut store, "r03");

    let mut walked = Vec::new();
    let mut after: Option<String> = None;
    for _ in 0..20 {
        let page = waiting(store.conn(), after.as_deref(), 4).unwrap();
        assert!(page.items.len() <= 4);
        walked.extend(
            page.items
                .into_iter()
                .map(|i| (i.local_ref, i.created_ms, i.size)),
        );
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    let expected: Vec<_> = (0..25)
        .filter(|i| *i != 3)
        .map(|i| (format!("r{i:02}"), i64::from(i) * 1000, Some(10)))
        .collect();
    assert_eq!(walked, expected);
    assert!(matches!(
        waiting(store.conn(), Some("nonsense"), 4),
        Err(StoreError::Invalid { .. })
    ));
}

#[test]
fn a_resource_the_phone_deleted_is_not_left_to_back_up() {
    let mut store = Store::open_in_memory().unwrap();
    list_assets(&mut store, &[listed("a", ResourceKind::Photo, 1, Some(5))]).unwrap();
    store
        .conn()
        .execute("UPDATE local_assets SET local_deleted_ms = 1", [])
        .unwrap();
    assert_eq!(waiting_totals(store.conn()).unwrap().count, 0);
    assert!(waiting(store.conn(), None, 10).unwrap().items.is_empty());
}

#[test]
fn the_first_page_is_read_in_key_order_without_a_sort() {
    let mut store = Store::open_in_memory().unwrap();
    list_assets(&mut store, &[listed("a", ResourceKind::Photo, 1, Some(5))]).unwrap();
    let mut stmt = store
        .conn()
        .prepare(&format!("EXPLAIN QUERY PLAN {WAITING_FIRST_SQL}"))
        .unwrap();
    let plan: Vec<String> = stmt
        .query_map([10_i64], |row| row.get::<_, String>(3))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let joined = plan.join(" | ");
    assert!(!joined.contains("TEMP B-TREE"), "no sort: {joined}");
}

/// An iPhone photo is one to four files: a still, a Live Photo's clip, an edit's render and its recipe.
#[test]
fn a_photo_of_several_files_is_counted_once_by_the_file_furthest_behind() {
    let mut store = Store::open_in_memory().unwrap();
    let live = [ResourceKind::Photo, ResourceKind::PairedVideo];
    let mut all = Vec::new();
    for name in ["waits", "half", "processing", "done", "erased_clip"] {
        all.extend(live.map(|kind| listed(name, kind, 1, Some(100))));
    }
    list_assets(&mut store, &all).unwrap();
    let state = |name: &str, kind: ResourceKind, state: &str| {
        let changed = store
            .conn()
            .execute(
                "UPDATE local_assets SET state = ?3 WHERE local_ref = ?1 AND resource_kind = ?2",
                rusqlite::params![name, kind.as_str(), state],
            )
            .unwrap();
        assert_eq!(changed, 1, "{name}");
    };
    state("half", ResourceKind::Photo, "verified");
    state("processing", ResourceKind::Photo, "verified");
    state("processing", ResourceKind::PairedVideo, "uploaded");
    for name in ["done", "erased_clip"] {
        state(name, ResourceKind::Photo, "verified");
    }
    state("done", ResourceKind::PairedVideo, "verified");
    state("erased_clip", ResourceKind::PairedVideo, "server_deleted");
    store
        .conn()
        .execute(
            "UPDATE local_assets SET export_attempts = 1 WHERE local_ref = 'waits'",
            [],
        )
        .unwrap();

    let counts = backup_counts(store.conn()).unwrap();
    assert_eq!(
        (
            counts.backed_up,
            counts.on_server,
            counts.waiting,
            counts.failed
        ),
        (2, 1, 2, 1)
    );
    let totals = waiting_totals(store.conn()).unwrap();
    assert_eq!(
        (totals.count, totals.bytes),
        (2, 300),
        "two photos, the bytes of the three files still to send"
    );
}

#[test]
fn the_counts_read_the_photos_in_key_order_without_a_sort() {
    let store = Store::open_in_memory().unwrap();
    for sql in [COUNTS_SQL, WAITING_TOTALS_SQL] {
        let mut stmt = store
            .conn()
            .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
            .unwrap();
        let plan: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(3))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        let joined = plan.join(" | ");
        assert!(!joined.contains("TEMP B-TREE"), "no sort: {joined}");
    }
}

fn set_state(store: &Store, local_ref: &str, state: &str) {
    store
        .conn()
        .execute(
            "UPDATE local_assets SET state = ?2 WHERE local_ref = ?1",
            rusqlite::params![local_ref, state],
        )
        .unwrap();
}

#[test]
fn what_the_server_holds_but_has_not_verified_is_on_the_server_not_left_to_back_up() {
    let mut store = Store::open_in_memory().unwrap();
    list_assets(
        &mut store,
        &[
            listed("new", ResourceKind::Photo, 1, Some(100)),
            listed("hashed", ResourceKind::Photo, 2, Some(200)),
            listed("up", ResourceKind::Photo, 3, Some(300)),
            listed("present", ResourceKind::Photo, 4, Some(400)),
            listed("done", ResourceKind::Photo, 5, Some(500)),
            listed("gone", ResourceKind::Photo, 6, Some(600)),
        ],
    )
    .unwrap();
    set_state(&store, "hashed", "hashed");
    set_state(&store, "up", "uploaded");
    set_state(&store, "present", "present");
    set_state(&store, "done", "verified");
    set_state(&store, "gone", "uploaded");
    store
        .conn()
        .execute(
            "UPDATE local_assets SET local_deleted_ms = 1 WHERE local_ref = 'gone'",
            [],
        )
        .unwrap();

    let counts = backup_counts(store.conn()).unwrap();
    assert_eq!(
        (counts.backed_up, counts.on_server, counts.waiting),
        (1, 2, 2),
        "verified; uploaded and present; not on the server yet"
    );
    let totals = waiting_totals(store.conn()).unwrap();
    assert_eq!((totals.count, totals.bytes), (2, 300));
    let left: Vec<String> = waiting(store.conn(), None, 10)
        .unwrap()
        .items
        .into_iter()
        .map(|item| item.local_ref)
        .collect();
    assert_eq!(left, ["hashed", "new"]);
    assert_eq!(
        totals.count, counts.waiting,
        "the card's count and the list stay one set"
    );
}
