//! The planner: what is hashed, checked, uploaded and verified, and in which order.

mod answers;

use answers::{apply_check, apply_verify, record_uploaded};
use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{
    self, check_batch, item_ref, list_assets, needs_hashing, parse_item_ref, plan_uploads,
    record_failure, record_hashes, record_started, reset_stale_in_flight, verify_batch,
};
use op_phone_core::store::Store;
use op_phone_core::store::assets::{
    self, AssetKey, AssetState, LocalAsset, ResourceKind, UploadRole,
};
use op_phone_core::store::uploads::{self, BACKOFF_CAP_SECS, UploadState, backoff_secs};
use op_phone_core::wire::{BackupPresence, CheckResult, VerifyOutcome, VerifyResult};

fn key(local_ref: &str, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind,
    }
}

fn asset(local_ref: &str, kind: ResourceKind, created_ms: i64) -> LocalAsset {
    LocalAsset {
        key: key(local_ref, kind),
        modified_ms: 100,
        size: Some(10),
        created_ms,
        original_name: None,
    }
}

fn hashes(id: &str) -> FileHashes {
    FileHashes {
        size: 10,
        sha256: format!("sha-{id}"),
        imohash: format!("imo-{id}"),
        image_id: id.into(),
    }
}

fn state(store: &Store, key: &AssetKey) -> AssetState {
    assets::get(store.conn(), key)
        .expect("test store")
        .expect("test store")
        .state
}

/// List, hash and check these resources; every one the library lacks is queued.
fn queued(store: &mut Store, listed: &[LocalAsset], present: &[&str]) {
    list_assets(store, listed).expect("test store");
    for a in listed {
        record_hashes(
            store,
            &a.key,
            &hashes(&format!("{}-{}", a.key.local_ref, a.key.kind.as_str())),
        )
        .expect("test store");
    }
    let answers: Vec<CheckResult> = check_batch(store)
        .expect("test store")
        .into_iter()
        .map(|item| {
            let held = present.iter().any(|p| item.image_id.starts_with(p));
            CheckResult {
                item_ref: item.item_ref,
                state: if held {
                    BackupPresence::Present
                } else {
                    BackupPresence::Absent
                },
            }
        })
        .collect();
    apply_check(store, &answers).expect("test store");
}

#[test]
fn the_item_reference_names_the_resource_and_parses_back() {
    let k = key("AB/L0/001", ResourceKind::PairedVideo);
    assert_eq!(item_ref(&k), "paired_video:AB/L0/001");
    assert_eq!(parse_item_ref(&item_ref(&k)), Some(k));
    assert_eq!(parse_item_ref("nonsense"), None);
    assert_eq!(parse_item_ref("gif:x"), None);
}

#[test]
fn an_asset_whose_ref_kind_date_and_size_are_known_is_never_hashed_again() {
    let mut store = Store::open_in_memory().unwrap();
    let a = asset("L1", ResourceKind::Photo, 1);
    let first = list_assets(&mut store, std::slice::from_ref(&a)).unwrap();
    assert_eq!((first.added, first.changed, first.unchanged), (1, 0, 0));
    assert_eq!(needs_hashing(&store, 0, 10).unwrap().len(), 1);
    record_hashes(&mut store, &a.key, &hashes("p1")).unwrap();
    assert!(needs_hashing(&store, 0, 10).unwrap().is_empty());

    // A full re-scan after an expired change token lists it again, unchanged.
    let again = list_assets(&mut store, std::slice::from_ref(&a)).unwrap();
    assert_eq!((again.added, again.changed, again.unchanged), (0, 0, 1));
    assert!(needs_hashing(&store, 0, 10).unwrap().is_empty());
    assert_eq!(state(&store, &a.key), AssetState::Hashed);

    // A changed date or size is a new file: hashed again.
    let mut edited = a.clone();
    edited.modified_ms += 1;
    let changed = list_assets(&mut store, &[edited]).unwrap();
    assert_eq!(changed.changed, 1);
    assert_eq!(needs_hashing(&store, 0, 10).unwrap().len(), 1);
    let row = assets::get(store.conn(), &a.key).unwrap().unwrap();
    assert!(row.image_id.is_none() && row.sha256.is_none());
}

#[test]
fn a_present_item_is_never_planned_and_an_absent_one_is() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("L1", ResourceKind::Photo, 1),
            asset("L2", ResourceKind::Photo, 2),
        ],
        &["L1-"],
    );
    assert_eq!(
        state(&store, &key("L1", ResourceKind::Photo)),
        AssetState::Present
    );
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].key, key("L2", ResourceKind::Photo));
    assert_eq!((plan[0].role, plan[0].size), (UploadRole::Original, 10));
    assert_eq!(plan[0].sha256, "sha-L2-photo");
    assert!(plan[0].of_image_id.is_none());
    // Asking again does not queue a present item either.
    assert!(check_batch(&store).unwrap().is_empty());
}

#[test]
fn the_newest_capture_is_exported_and_uploaded_first() {
    let mut store = Store::open_in_memory().unwrap();
    let listed = [
        asset("MID", ResourceKind::Photo, 500),
        asset("OLD", ResourceKind::Photo, 100),
        asset("NEW", ResourceKind::Photo, 900),
    ];
    list_assets(&mut store, &listed).unwrap();
    let refs = |rows: Vec<assets::AssetRow>| -> Vec<String> {
        rows.into_iter().map(|row| row.key.local_ref).collect()
    };
    assert_eq!(
        refs(needs_hashing(&store, 0, 10).unwrap()),
        ["NEW", "MID", "OLD"],
        "the shell exports the newest capture first"
    );
    queued(&mut store, &listed, &[]);
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(
        plan.iter()
            .map(|u| u.key.local_ref.as_str())
            .collect::<Vec<_>>(),
        ["NEW", "MID", "OLD"],
        "and sends it first"
    );
    // A failed one keeps its back-off: it is not planned until it passes, then it is in date order again.
    record_failure(
        &mut store,
        &key("NEW", ResourceKind::Photo),
        1_000,
        "offline",
        None,
    )
    .unwrap();
    let later = plan_uploads(&store, 1_000, 10).unwrap();
    assert_eq!(
        later
            .iter()
            .map(|u| u.key.local_ref.as_str())
            .collect::<Vec<_>>(),
        ["MID", "OLD"]
    );
    let after = plan_uploads(&store, 1_000 + backoff_secs(1), 10).unwrap();
    assert_eq!(after[0].key.local_ref, "NEW");
}

#[test]
fn originals_come_before_members_and_newest_first() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("OLD", ResourceKind::PairedVideo, 1),
            asset("OLD", ResourceKind::Photo, 1),
            asset("NEW", ResourceKind::Photo, 9),
            asset("MID", ResourceKind::Photo, 5),
            asset("OLD", ResourceKind::FullSizePhoto, 1),
            asset("OLD", ResourceKind::AdjustmentData, 1),
        ],
        &[],
    );
    // Before any original is on the server only the originals are due, newest capture first.
    let plan = plan_uploads(&store, 0, 10).unwrap();
    let order: Vec<(&str, UploadRole)> = plan
        .iter()
        .map(|u| (u.key.local_ref.as_str(), u.role))
        .collect();
    assert_eq!(
        order,
        [
            ("NEW", UploadRole::Original),
            ("MID", UploadRole::Original),
            ("OLD", UploadRole::Original)
        ]
    );
    // The server accepted OLD's original: its members are due now, with OP-Of.
    record_uploaded(&mut store, &key("OLD", ResourceKind::Photo), "OLD-photo").unwrap();
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(
        plan.iter()
            .map(|u| (u.key.local_ref.as_str(), u.role == UploadRole::Original))
            .collect::<Vec<_>>()[..2],
        [("NEW", true), ("MID", true)]
    );
    assert!(
        plan[2..]
            .iter()
            .all(|u| u.key.local_ref == "OLD" && u.role != UploadRole::Original)
    );
    let motion = plan.iter().find(|u| u.role == UploadRole::Motion).unwrap();
    assert_eq!(motion.of_image_id.as_deref(), Some("OLD-photo"));
    let edited = plan.iter().find(|u| u.role == UploadRole::Edited).unwrap();
    assert_eq!(edited.of_image_id.as_deref(), Some("OLD-photo"));
    assert!(plan.iter().any(|u| u.role == UploadRole::Recipe));
}

#[test]
fn a_member_waits_until_its_original_is_on_the_server() {
    let mut store = Store::open_in_memory().unwrap();
    let original = asset("L1", ResourceKind::Photo, 1);
    let clip = asset("L1", ResourceKind::PairedVideo, 1);
    list_assets(&mut store, &[original.clone(), clip.clone()]).unwrap();
    // Only the clip is hashed and found absent; its original is still `new`.
    record_hashes(&mut store, &clip.key, &hashes("clip")).unwrap();
    let items = check_batch(&store).unwrap();
    let answers: Vec<_> = items
        .into_iter()
        .map(|i| CheckResult {
            item_ref: i.item_ref,
            state: BackupPresence::Absent,
        })
        .collect();
    apply_check(&mut store, &answers).unwrap();
    assert!(
        plan_uploads(&store, 0, 10).unwrap().is_empty(),
        "no original id yet"
    );

    // The original is hashed (it has an image id) and queued, but the server does not hold it: a
    // clip sent now is refused with `upload_original_unknown`.
    record_hashes(&mut store, &original.key, &hashes("orig")).unwrap();
    let answers: Vec<_> = check_batch(&store)
        .unwrap()
        .into_iter()
        .map(|i| CheckResult {
            item_ref: i.item_ref,
            state: BackupPresence::Absent,
        })
        .collect();
    apply_check(&mut store, &answers).unwrap();
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(
        plan.iter().map(|u| u.role).collect::<Vec<_>>(),
        [UploadRole::Original],
        "the original goes first, alone"
    );

    // Its upload is in flight: the clip still waits for the server's 201.
    record_started(&mut store, &original.key).unwrap();
    assert!(plan_uploads(&store, 0, 10).unwrap().is_empty());

    record_uploaded(&mut store, &original.key, "orig").unwrap();
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(plan.len(), 1, "the 201 came: the clip may go, with OP-Of");
    assert_eq!(plan[0].role, UploadRole::Motion);
    assert_eq!(plan[0].of_image_id.as_deref(), Some("orig"));
}

#[test]
fn a_member_goes_at_once_when_the_server_already_holds_its_original() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("L1", ResourceKind::Photo, 1),
            asset("L1", ResourceKind::PairedVideo, 1),
        ],
        &["L1-photo"],
    );
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].role, UploadRole::Motion);
    assert_eq!(plan[0].of_image_id.as_deref(), Some("L1-photo"));
}

#[test]
fn a_server_deleted_asset_is_never_queued_and_stays_through_a_rescan() {
    let mut store = Store::open_in_memory().unwrap();
    let a = asset("L1", ResourceKind::Photo, 1);
    queued(&mut store, std::slice::from_ref(&a), &[]);
    assert_eq!(plan_uploads(&store, 0, 10).unwrap().len(), 1);
    assets::mark_server_deleted(store.conn(), "L1-photo").unwrap();
    assert_eq!(state(&store, &a.key), AssetState::ServerDeleted);
    assert!(plan_uploads(&store, 0, 10).unwrap().is_empty());
    assert!(uploads::get(store.conn(), &a.key).unwrap().is_none());

    // Listed again, even changed, it is not re-planned; the check never offers it.
    let mut edited = a.clone();
    edited.size = Some(99);
    list_assets(&mut store, &[edited]).unwrap();
    assert_eq!(state(&store, &a.key), AssetState::ServerDeleted);
    assert!(check_batch(&store).unwrap().is_empty());
    assert!(needs_hashing(&store, 0, 10).unwrap().is_empty());

    // Only the person's ask brings it back, as a hashed item to check again.
    assets::requeue_server_deleted(store.conn(), &["L1".to_owned()]).unwrap();
    assert_eq!(state(&store, &a.key), AssetState::Hashed);
    assert_eq!(check_batch(&store).unwrap().len(), 1);
}

#[test]
fn a_member_of_a_server_deleted_original_is_not_queued() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("L1", ResourceKind::Photo, 1),
            asset("L1", ResourceKind::PairedVideo, 1),
        ],
        &[],
    );
    assets::mark_server_deleted(store.conn(), "L1-photo").unwrap();
    assert!(plan_uploads(&store, 0, 10).unwrap().is_empty());
}

#[test]
fn a_failed_upload_waits_a_capped_backoff_and_the_wait_is_recorded() {
    let mut store = Store::open_in_memory().unwrap();
    let a = asset("L1", ResourceKind::Photo, 1);
    queued(&mut store, std::slice::from_ref(&a), &[]);
    record_started(&mut store, &a.key).unwrap();
    assert_eq!(
        uploads::get(store.conn(), &a.key).unwrap().unwrap().state,
        UploadState::InFlight
    );
    assert!(
        plan_uploads(&store, 0, 10).unwrap().is_empty(),
        "in flight is not planned again"
    );

    let due = record_failure(&mut store, &a.key, 1000, "offline", Some("timeout")).unwrap();
    assert_eq!(due, 1000 + 30);
    let row = uploads::get(store.conn(), &a.key).unwrap().unwrap();
    assert_eq!(
        (row.attempts, row.next_attempt_at, row.last_error.as_deref()),
        (1, 1030, Some("timeout"))
    );
    assert!(plan_uploads(&store, 1029, 10).unwrap().is_empty());
    assert_eq!(plan_uploads(&store, 1030, 10).unwrap().len(), 1);
    let due = record_failure(&mut store, &a.key, 1030, "offline", Some("timeout")).unwrap();
    assert_eq!(due, 1030 + 60);

    assert_eq!(
        [backoff_secs(1), backoff_secs(2), backoff_secs(3)],
        [30, 60, 120]
    );
    assert_eq!(backoff_secs(50), BACKOFF_CAP_SECS);
    assert_eq!(backoff_secs(u32::MAX), BACKOFF_CAP_SECS);
}

#[test]
fn an_uploaded_item_is_verified_and_a_different_one_is_queued_again() {
    let mut store = Store::open_in_memory().unwrap();
    let a = asset("L1", ResourceKind::Photo, 1);
    let b = asset("L2", ResourceKind::Photo, 2);
    let c = asset("L3", ResourceKind::Photo, 3);
    queued(&mut store, &[a.clone(), b.clone(), c.clone()], &["L3-"]);
    for k in [&a.key, &b.key] {
        record_started(&mut store, k).unwrap();
        // The server may file it under another id (a collision): verify asks about that id.
        record_uploaded(&mut store, k, &format!("srv-{}", k.local_ref)).unwrap();
    }
    assert!(plan_uploads(&store, 0, 10).unwrap().is_empty());

    let items = verify_batch(&store).unwrap();
    assert_eq!(items.len(), 3, "uploaded and present items");
    let a_item = items
        .iter()
        .find(|i| i.item_ref == item_ref(&a.key))
        .unwrap();
    assert_eq!(
        (a_item.image_id.as_str(), a_item.sha256.as_str()),
        ("srv-L1", "sha-L1-photo")
    );

    apply_verify(
        &mut store,
        &[
            VerifyOutcome {
                item_ref: item_ref(&a.key),
                result: VerifyResult::Kept,
                reason: None,
            },
            VerifyOutcome {
                item_ref: item_ref(&b.key),
                result: VerifyResult::Different,
                reason: None,
            },
            VerifyOutcome {
                item_ref: item_ref(&c.key),
                result: VerifyResult::NotStored,
                reason: None,
            },
        ],
    )
    .unwrap();
    assert_eq!(state(&store, &a.key), AssetState::Verified);
    assert_eq!(
        state(&store, &c.key),
        AssetState::Present,
        "not stored: never verified, never deletable"
    );
    assert!(
        assets::get(store.conn(), &c.key)
            .unwrap()
            .unwrap()
            .last_error
            .is_some()
    );
    // `different` goes through the normal path again, with a fresh upload row.
    assert_eq!(state(&store, &b.key), AssetState::Absent);
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].key, b.key);
    assert_eq!(plan[0].attempts, 0);
    // Verified items are not asked about again.

    assert!(
        !verify_batch(&store)
            .unwrap()
            .into_iter()
            .map(|i| i.item_ref)
            .any(|x| x == item_ref(&a.key))
    );
}

#[test]
fn a_copy_the_server_lost_is_queued_again_like_a_different_one() {
    let mut store = Store::open_in_memory().unwrap();
    let a = asset("L1", ResourceKind::Photo, 1);
    queued(&mut store, std::slice::from_ref(&a), &[]);
    record_started(&mut store, &a.key).unwrap();
    record_uploaded(&mut store, &a.key, "srv-L1").unwrap();
    apply_verify(
        &mut store,
        &[VerifyOutcome {
            item_ref: item_ref(&a.key),
            result: VerifyResult::Missing,
            reason: None,
        }],
    )
    .unwrap();
    assert_eq!(state(&store, &a.key), AssetState::Absent);
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(plan.len(), 1, "the lost copy goes up again");
    assert_eq!(plan[0].key, a.key);
    assert_eq!(plan[0].attempts, 0);
    assert!(
        assets::get(store.conn(), &a.key)
            .unwrap()
            .unwrap()
            .last_error
            .is_some(),
        "the reason is recorded"
    );
}

#[test]
fn the_plan_reads_the_upload_queue_through_its_index() {
    let store = Store::open_in_memory().unwrap();
    let mut stmt = store
        .conn()
        .prepare(&format!("EXPLAIN QUERY PLAN {}", uploads::DUE_SQL))
        .unwrap();
    let details: Vec<String> = stmt
        .query_map(rusqlite::params![0_i64, 10_i64], |row| {
            row.get::<_, String>(3)
        })
        .unwrap()
        .map(|d| d.unwrap())
        .collect();
    let plan = details.join("\n");
    assert!(plan.contains("uploads_due"), "{plan}");
    assert!(!plan.contains("SCAN u"), "{plan}");
}

#[test]
fn the_check_and_verify_batches_respect_the_server_limits() {
    let mut store = Store::open_in_memory().unwrap();
    let listed: Vec<LocalAsset> = (0..1200)
        .map(|i| asset(&format!("L{i:04}"), ResourceKind::Photo, i))
        .collect();
    list_assets(&mut store, &listed).unwrap();
    for a in &listed {
        record_hashes(&mut store, &a.key, &hashes(&a.key.local_ref)).unwrap();
    }
    assert_eq!(check_batch(&store).unwrap().len(), 1000);
    store
        .write::<_, op_phone_core::store::StoreError>(|tx| {
            tx.execute("UPDATE local_assets SET state = 'present'", [])?;
            Ok(())
        })
        .unwrap();
    assert_eq!(verify_batch(&store).unwrap().len(), 500);
}

#[test]
fn a_resource_listed_without_a_size_is_not_hashed_again_when_listed_with_the_hashed_size_or_without_one()
 {
    let mut store = Store::open_in_memory().unwrap();
    let mut a = asset("L1", ResourceKind::Photo, 1);
    a.size = None;
    list_assets(&mut store, std::slice::from_ref(&a)).unwrap();
    record_hashes(&mut store, &a.key, &hashes("p1")).unwrap();
    let stored = assets::get(store.conn(), &a.key).unwrap().unwrap();
    assert_eq!(stored.size, Some(10), "the hash records the size it read");

    let mut with_size = a.clone();
    with_size.size = Some(10);
    for listed in [&with_size, &a] {
        let again = list_assets(&mut store, std::slice::from_ref(listed)).unwrap();
        assert_eq!((again.changed, again.unchanged), (0, 1));
        assert_eq!(state(&store, &a.key), AssetState::Hashed);
        assert!(needs_hashing(&store, 0, 10).unwrap().is_empty());
    }
    let mut other = a.clone();
    other.size = Some(11);
    assert_eq!(list_assets(&mut store, &[other]).unwrap().changed, 1);
}

#[test]
fn a_stored_null_size_is_filled_by_a_later_listing_and_is_not_a_change() {
    let mut store = Store::open_in_memory().unwrap();
    let mut a = asset("L1", ResourceKind::Video, 1);
    a.size = None;
    list_assets(&mut store, std::slice::from_ref(&a)).unwrap();
    a.size = Some(7);
    let again = list_assets(&mut store, std::slice::from_ref(&a)).unwrap();
    assert_eq!((again.changed, again.unchanged), (0, 1));
    let row = assets::get(store.conn(), &a.key).unwrap().unwrap();
    assert_eq!((row.size, row.state), (Some(7), AssetState::New));
}
#[test]
fn listing_a_phone_deleted_resource_clears_the_mark() {
    let mut store = Store::open_in_memory().unwrap();
    let a = asset("L1", ResourceKind::Photo, 1);
    let b = asset("L2", ResourceKind::Photo, 2);
    list_assets(&mut store, &[a.clone(), b]).unwrap();
    store
        .conn()
        .execute("UPDATE local_assets SET local_deleted_ms = 5", [])
        .unwrap();
    list_assets(&mut store, std::slice::from_ref(&a)).unwrap();
    let marks: Vec<(String, Option<i64>)> = store
        .conn()
        .prepare("SELECT local_ref, local_deleted_ms FROM local_assets ORDER BY local_ref")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(
        marks,
        [("L1".into(), None), ("L2".into(), Some(5))],
        "the photo that came back is unmarked, the one still gone stays marked"
    );
}

fn upload_state(store: &Store, key: &AssetKey) -> UploadState {
    uploads::get(store.conn(), key)
        .expect("test store")
        .expect("the resource is queued")
        .state
}

#[test]
fn after_a_force_quit_the_uploads_the_session_lost_are_planned_again() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("L1", ResourceKind::Photo, 1),
            asset("L2", ResourceKind::Photo, 2),
            asset("L3", ResourceKind::Photo, 3),
        ],
        &[],
    );
    let (one, two, three) = (
        key("L1", ResourceKind::Photo),
        key("L2", ResourceKind::Photo),
        key("L3", ResourceKind::Photo),
    );
    for k in [&one, &two, &three] {
        record_started(&mut store, k).unwrap();
    }
    // Nothing is due: all three look as if a session is sending them.
    assert!(plan_uploads(&store, 0, 10).unwrap().is_empty());

    // The system cancelled the session's tasks; only the second is still held.
    let reset = reset_stale_in_flight(&mut store, std::slice::from_ref(&two)).unwrap();
    assert_eq!(reset, 2);
    assert_eq!(upload_state(&store, &two), UploadState::InFlight);
    let due: Vec<AssetKey> = plan_uploads(&store, 0, 10)
        .unwrap()
        .into_iter()
        .map(|d| d.key)
        .collect();
    assert_eq!(
        due,
        vec![three.clone(), one.clone()],
        "the newest capture first"
    );
    // Not a failure: no attempt is counted and nothing waits.
    let row = uploads::get(store.conn(), &one).unwrap().unwrap();
    assert_eq!((row.attempts, row.next_attempt_at), (0, 0));
    // Asking again changes nothing.
    assert_eq!(
        reset_stale_in_flight(&mut store, std::slice::from_ref(&two)).unwrap(),
        0
    );
}

#[test]
fn an_empty_live_list_queues_every_in_flight_upload_again_without_a_failure() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("L1", ResourceKind::Photo, 1),
            asset("L2", ResourceKind::Photo, 2),
        ],
        &[],
    );
    let (one, two) = (
        key("L1", ResourceKind::Photo),
        key("L2", ResourceKind::Photo),
    );
    record_started(&mut store, &one).unwrap();
    record_started(&mut store, &two).unwrap();

    assert_eq!(reset_stale_in_flight(&mut store, &[]).unwrap(), 2);
    assert_eq!(plan_uploads(&store, 0, 10).unwrap().len(), 2);
    let row = uploads::get(store.conn(), &one).unwrap().unwrap();
    assert_eq!((row.attempts, row.next_attempt_at), (0, 0));
}

#[test]
fn a_member_in_flight_is_kept_apart_from_its_original_by_kind() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[
            asset("L1", ResourceKind::Photo, 1),
            asset("L1", ResourceKind::PairedVideo, 1),
        ],
        &[],
    );
    let photo = key("L1", ResourceKind::Photo);
    let video = key("L1", ResourceKind::PairedVideo);
    record_started(&mut store, &photo).unwrap();
    record_started(&mut store, &video).unwrap();
    assert_eq!(
        reset_stale_in_flight(&mut store, std::slice::from_ref(&photo)).unwrap(),
        1
    );
    assert_eq!(upload_state(&store, &photo), UploadState::InFlight);
    assert_eq!(upload_state(&store, &video), UploadState::Queued);
}

#[test]
fn the_reset_of_a_lost_session_reads_the_in_flight_rows_through_the_index() {
    let store = Store::open_in_memory().unwrap();
    let list = std::rc::Rc::new(vec![rusqlite::types::Value::from("photo:L1".to_owned())]);
    let mut stmt = store
        .conn()
        .prepare(&format!(
            "EXPLAIN QUERY PLAN {}",
            uploads::RESET_STALE_IN_FLIGHT_SQL
        ))
        .unwrap();
    let details: Vec<String> = stmt
        .query_map([list], |row| row.get::<_, String>(3))
        .unwrap()
        .map(|d| d.unwrap())
        .collect();
    let plan = details.join("\n");
    assert!(plan.contains("uploads_due"), "{plan}");
    assert!(!plan.contains("SCAN uploads"), "{plan}");
}

fn uploaded_photo(store: &mut Store, name: &str) -> AssetKey {
    let k = key(name, ResourceKind::Photo);
    queued(store, &[asset(name, ResourceKind::Photo, 1)], &[]);
    record_started(store, &k).expect("test store");
    record_uploaded(store, &k, &format!("srv-{name}")).expect("test store");
    k
}

fn verdict(k: &AssetKey, result: VerifyResult, reason: Option<&str>) -> VerifyOutcome {
    VerifyOutcome {
        item_ref: item_ref(k),
        result,
        reason: reason.map(str::to_owned),
    }
}

fn last_error(store: &Store, k: &AssetKey) -> Option<String> {
    assets::get(store.conn(), k)
        .expect("test store")
        .expect("test store")
        .last_error
}

#[test]
fn a_processing_verdict_keeps_an_uploaded_resource_uploaded_and_out_of_the_plan() {
    let mut store = Store::open_in_memory().unwrap();
    let k = uploaded_photo(&mut store, "L1");
    apply_verify(&mut store, &[verdict(&k, VerifyResult::Processing, None)]).unwrap();
    assert_eq!(state(&store, &k), AssetState::Uploaded);
    assert!(
        plan_uploads(&store, i64::MAX, 10).unwrap().is_empty(),
        "the server holds the bytes: nothing is sent again"
    );
    assert_eq!(
        verify_batch(&store).unwrap().len(),
        1,
        "it is asked about again at the next verify"
    );
}

#[test]
fn a_processing_verdict_keeps_a_present_resource_present() {
    let mut store = Store::open_in_memory().unwrap();
    queued(
        &mut store,
        &[asset("L1", ResourceKind::Photo, 1)],
        &["L1-photo"],
    );
    let k = key("L1", ResourceKind::Photo);
    apply_verify(&mut store, &[verdict(&k, VerifyResult::Processing, None)]).unwrap();
    assert_eq!(state(&store, &k), AssetState::Present);
    assert!(plan_uploads(&store, i64::MAX, 10).unwrap().is_empty());
}

#[test]
fn the_reason_of_a_held_up_resource_is_recorded_and_dropped_when_it_moves_or_is_kept() {
    let mut store = Store::open_in_memory().unwrap();
    let k = uploaded_photo(&mut store, "L1");
    let held = "The photo engine is not running.";
    apply_verify(
        &mut store,
        &[verdict(&k, VerifyResult::Processing, Some(held))],
    )
    .unwrap();
    assert_eq!(last_error(&store, &k).as_deref(), Some(held));

    apply_verify(&mut store, &[verdict(&k, VerifyResult::Processing, None)]).unwrap();
    assert_eq!(
        last_error(&store, &k),
        None,
        "the work moves again: the old note would be a lie"
    );

    apply_verify(
        &mut store,
        &[verdict(&k, VerifyResult::Processing, Some(held))],
    )
    .unwrap();
    apply_verify(&mut store, &[verdict(&k, VerifyResult::Kept, None)]).unwrap();
    assert_eq!(state(&store, &k), AssetState::Verified);
    assert_eq!(last_error(&store, &k), None);
}

#[test]
fn a_not_stored_verdict_records_the_servers_reason_not_a_fixed_sentence() {
    let mut store = Store::open_in_memory().unwrap();
    let k = uploaded_photo(&mut store, "L1");
    let why = "The server could not read this file.";
    apply_verify(
        &mut store,
        &[verdict(&k, VerifyResult::NotStored, Some(why))],
    )
    .unwrap();
    assert_eq!(state(&store, &k), AssetState::Uploaded);
    assert_eq!(last_error(&store, &k).as_deref(), Some(why));
    assert!(plan_uploads(&store, i64::MAX, 10).unwrap().is_empty());
}

/// The person edited the photo and the shell listed it again.
fn edited(store: &mut Store, name: &str) {
    let mut now = asset(name, ResourceKind::Photo, 1);
    now.modified_ms += 1;
    assert_eq!(list_assets(store, &[now]).expect("test store").changed, 1);
}

#[test]
fn an_upload_answered_after_its_photo_was_edited_leaves_the_edit_to_be_sent() {
    let mut store = Store::open_in_memory().unwrap();
    let k = key("L1", ResourceKind::Photo);
    queued(&mut store, &[asset("L1", ResourceKind::Photo, 1)], &[]);
    record_started(&mut store, &k).unwrap();

    edited(&mut store, "L1");
    let recorded = planner::record_uploaded(&mut store, &k, "sha-L1-photo", "srv-L1").unwrap();

    assert!(!recorded);
    assert_eq!(state(&store, &k), AssetState::New);
    assert_eq!(needs_hashing(&store, 0, 10).unwrap().len(), 1);

    // The same answer once the edit was read and queued: the queue still holds the edit.
    record_hashes(&mut store, &k, &hashes("edit")).unwrap();
    let asked = check_batch(&store).unwrap();
    let absent = [CheckResult {
        item_ref: item_ref(&k),
        state: BackupPresence::Absent,
    }];
    planner::apply_check(&mut store, &asked, &absent).unwrap();
    assert!(!planner::record_uploaded(&mut store, &k, "sha-L1-photo", "srv-L1").unwrap());
    let plan = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].sha256, "sha-edit");

    assert!(planner::record_uploaded(&mut store, &k, "sha-edit", "srv-edit").unwrap());
    assert_eq!(state(&store, &k), AssetState::Uploaded);
}

#[test]
fn a_verdict_on_the_file_before_an_edit_changes_nothing_of_the_edited_photo() {
    for result in [
        VerifyResult::Kept,
        VerifyResult::Missing,
        VerifyResult::NotStored,
        VerifyResult::Processing,
    ] {
        let mut store = Store::open_in_memory().unwrap();
        let k = uploaded_photo(&mut store, "L1");
        let asked = verify_batch(&store).unwrap();

        edited(&mut store, "L1");
        let answer = [verdict(&k, result, Some("why"))];
        planner::apply_verify(&mut store, &asked, &answer).unwrap();
        assert_eq!(state(&store, &k), AssetState::New, "{result:?}");
        assert_eq!(last_error(&store, &k), None, "{result:?}");

        record_hashes(&mut store, &k, &hashes("edit")).unwrap();
        planner::apply_verify(&mut store, &asked, &answer).unwrap();
        assert_eq!(state(&store, &k), AssetState::Hashed, "{result:?}");
        assert!(uploads::get(store.conn(), &k).unwrap().is_none());
    }
}

#[test]
fn a_copy_missing_because_the_person_erased_it_meanwhile_is_not_sent_again() {
    let mut store = Store::open_in_memory().unwrap();
    let k = uploaded_photo(&mut store, "L1");
    let asked = verify_batch(&store).unwrap();
    assets::mark_server_deleted(store.conn(), "srv-L1").unwrap();

    planner::apply_verify(
        &mut store,
        &asked,
        &[verdict(&k, VerifyResult::Missing, None)],
    )
    .unwrap();

    assert_eq!(state(&store, &k), AssetState::ServerDeleted);
    assert!(plan_uploads(&store, i64::MAX, 10).unwrap().is_empty());
}

#[test]
fn a_check_of_the_id_before_an_edit_says_nothing_of_the_edited_photo() {
    let mut store = Store::open_in_memory().unwrap();
    let k = key("L1", ResourceKind::Photo);
    list_assets(&mut store, &[asset("L1", ResourceKind::Photo, 1)]).unwrap();
    record_hashes(&mut store, &k, &hashes("first")).unwrap();
    let asked = check_batch(&store).unwrap();

    edited(&mut store, "L1");
    record_hashes(&mut store, &k, &hashes("edit")).unwrap();
    let present = [CheckResult {
        item_ref: item_ref(&k),
        state: BackupPresence::Present,
    }];
    planner::apply_check(&mut store, &asked, &present).unwrap();

    assert_eq!(
        state(&store, &k),
        AssetState::Hashed,
        "the edit is still to be asked about"
    );
}
