//! What the phone's deletions and failures do to the resources of the backup: the marks, the due
//! list, the counts and the plans of the statements behind them.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

mod answers;

use answers::{apply_check, apply_verify, record_uploaded};
use op_phone_core::content_key::FileHashes;
use std::rc::Rc;

use op_phone_core::planner;
use op_phone_core::planner::{
    drop_outside_scope, list_assets, plan_uploads, record_hashes, record_started,
};
use op_phone_core::store::assets::{
    self, AssetKey, AssetState, DELETED_ON_PHONE_AFTER_SQL, DELETED_ON_PHONE_FIRST_SQL,
    DROP_OUTSIDE_SCOPE_SQL, FORGET_DELETED_SQL, FORGET_MISSING_SQL, LocalAsset, MARK_DELETED_SQL,
    MARK_MISSING_SQL, ResourceKind,
};
use op_phone_core::store::counts::backup_counts;
use op_phone_core::store::failures::{self, FailureStage};
use op_phone_core::store::uploads;
use op_phone_core::store::{Store, StoreError};
use op_phone_core::wire::{BackupPresence, CheckResult, VerifyOutcome, VerifyResult};
use rusqlite::types::Value;
use rusqlite::{Connection, ToSql};

fn key(local_ref: &str, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind,
    }
}

fn listed(local_ref: &str, kind: ResourceKind, created_ms: i64) -> LocalAsset {
    LocalAsset {
        key: key(local_ref, kind),
        modified_ms: 1,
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

/// List and hash `refs` (photos), then put each in `state`.
fn seed(store: &mut Store, refs: &[(&str, AssetState)]) {
    let all: Vec<LocalAsset> = refs
        .iter()
        .enumerate()
        .map(|(i, (r, _))| listed(r, ResourceKind::Photo, i64::try_from(i).unwrap()))
        .collect();
    list_assets(store, &all).unwrap();
    for (r, state) in refs {
        let k = key(r, ResourceKind::Photo);
        if *state != AssetState::New {
            record_hashes(store, &k, &hashes(&format!("id-{r}"))).unwrap();
        }
        match state {
            AssetState::New | AssetState::Hashed => {}
            AssetState::Absent => {
                let answers = [CheckResult {
                    item_ref: format!("photo:{r}"),
                    state: BackupPresence::Absent,
                }];
                apply_check(store, &answers).unwrap();
            }
            AssetState::Present => {
                let answers = [CheckResult {
                    item_ref: format!("photo:{r}"),
                    state: BackupPresence::Present,
                }];
                apply_check(store, &answers).unwrap();
            }
            AssetState::Uploaded => {
                let answers = [CheckResult {
                    item_ref: format!("photo:{r}"),
                    state: BackupPresence::Absent,
                }];
                apply_check(store, &answers).unwrap();
                record_uploaded(store, &k, &format!("id-{r}")).unwrap();
            }
            AssetState::Verified => {
                let answers = [CheckResult {
                    item_ref: format!("photo:{r}"),
                    state: BackupPresence::Present,
                }];
                apply_check(store, &answers).unwrap();
                let kept = [VerifyOutcome {
                    item_ref: format!("photo:{r}"),
                    result: VerifyResult::Kept,
                    reason: None,
                }];
                apply_verify(store, &kept).unwrap();
            }
            AssetState::ServerDeleted => {
                assets::mark_server_deleted(store.conn(), &format!("id-{r}")).unwrap();
            }
        }
    }
}

fn row(store: &Store, r: &str) -> Option<assets::AssetRow> {
    assets::get(store.conn(), &key(r, ResourceKind::Photo)).unwrap()
}

fn refs(of: &[&str]) -> Vec<String> {
    of.iter().map(|r| (*r).to_owned()).collect()
}

fn deleted(store: &mut Store, of: &[&str], at_ms: i64) -> u64 {
    store
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &refs(of), at_ms))
        .unwrap()
}

fn reconciled(store: &mut Store, of: &[&str], at_ms: i64) -> u64 {
    store
        .write::<_, StoreError>(|tx| assets::reconcile_present(tx, &refs(of), at_ms))
        .unwrap()
}

fn forgotten(store: &mut Store, of: &[&str]) -> u64 {
    store
        .write::<_, StoreError>(|tx| assets::forget(tx, &refs(of)))
        .unwrap()
}

#[test]
fn a_deleted_asset_the_server_does_not_hold_is_forgotten_with_its_queued_upload() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[
            ("new", AssetState::New),
            ("hashed", AssetState::Hashed),
            ("absent", AssetState::Absent),
            ("gone", AssetState::ServerDeleted),
            ("keep", AssetState::Absent),
        ],
    );
    assert_eq!(plan_uploads(&store, 0, 10).unwrap().len(), 2);
    let marked = deleted(&mut store, &["new", "hashed", "absent", "gone"], 7);
    assert_eq!(
        marked, 0,
        "none of them is held by the server: nothing is marked"
    );
    for r in ["new", "hashed", "absent", "gone"] {
        assert!(row(&store, r).is_none(), "{r} is forgotten");
    }
    assert!(
        uploads::get(store.conn(), &key("absent", ResourceKind::Photo))
            .unwrap()
            .is_none()
    );
    assert!(row(&store, "keep").is_some());
    let due = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(due.len(), 1, "a deleted asset leaves the due list");
    assert_eq!(due[0].key.local_ref, "keep");
}

#[test]
fn a_deleted_asset_the_server_holds_keeps_its_state_and_id_and_is_marked() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[
            ("present", AssetState::Present),
            ("uploaded", AssetState::Uploaded),
            ("verified", AssetState::Verified),
            ("other", AssetState::Verified),
        ],
    );
    let counts_before = backup_counts(store.conn()).unwrap();
    assert_eq!(
        (counts_before.on_server, counts_before.waiting),
        (2, 0),
        "present and uploaded are on the server, not left to send"
    );
    let marked = deleted(&mut store, &["present", "uploaded", "verified"], 7);
    assert_eq!(marked, 3);
    for (r, state) in [
        ("present", AssetState::Present),
        ("uploaded", AssetState::Uploaded),
        ("verified", AssetState::Verified),
    ] {
        let got = row(&store, r).unwrap();
        assert_eq!(got.state, state);
        assert_eq!(got.image_id.as_deref(), Some(format!("id-{r}").as_str()));
        assert_eq!(got.local_deleted_ms, Some(7));
    }
    assert_eq!(row(&store, "other").unwrap().local_deleted_ms, None);
    let after = backup_counts(store.conn()).unwrap();
    assert_eq!(
        after.backed_up, counts_before.backed_up,
        "a verified copy still counts"
    );
    assert_eq!(
        (after.on_server, after.waiting),
        (0, 0),
        "present and uploaded leave the on-the-server count"
    );
    // A mark is set once: a second call does not move it.
    deleted(&mut store, &["present"], 99);
    assert_eq!(row(&store, "present").unwrap().local_deleted_ms, Some(7));
}

#[test]
fn a_deleted_resource_that_the_library_then_calls_missing_is_never_due() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[("v", AssetState::Verified), ("w", AssetState::Verified)],
    );
    deleted(&mut store, &["v"], 7);
    // The server lost its copy: both go back to absent and queued; only the one still on the phone
    // may be uploaded.
    let lost = ["v", "w"].map(|r| VerifyOutcome {
        item_ref: format!("photo:{r}"),
        result: VerifyResult::Missing,
        reason: None,
    });
    apply_verify(&mut store, &lost).unwrap();
    let due = plan_uploads(&store, 0, 10).unwrap();
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].key.local_ref, "w");
    assert_eq!(backup_counts(store.conn()).unwrap().waiting, 1);
}

#[test]
fn reconcile_present_marks_exactly_the_refs_the_phone_no_longer_lists() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[
            ("a", AssetState::Verified),
            ("b", AssetState::Verified),
            ("c", AssetState::Hashed),
            ("d", AssetState::Uploaded),
        ],
    );
    let marked = reconciled(&mut store, &["a", "x"], 9);
    assert_eq!(
        marked, 2,
        "b and d were held by the server and are gone from the phone"
    );
    assert_eq!(row(&store, "a").unwrap().local_deleted_ms, None);
    assert_eq!(row(&store, "b").unwrap().local_deleted_ms, Some(9));
    assert_eq!(row(&store, "d").unwrap().local_deleted_ms, Some(9));
    assert!(
        row(&store, "c").is_none(),
        "an unhashed-by-server asset is forgotten"
    );
}

#[test]
fn a_relisted_asset_comes_back() {
    let mut store = Store::open_in_memory().unwrap();
    seed(&mut store, &[("a", AssetState::Verified)]);
    deleted(&mut store, &["a"], 3);
    assert!(row(&store, "a").unwrap().local_deleted_ms.is_some());
    list_assets(&mut store, &[listed("a", ResourceKind::Photo, 0)]).unwrap();
    assert_eq!(row(&store, "a").unwrap().local_deleted_ms, None);
    assert_eq!(backup_counts(store.conn()).unwrap().backed_up, 1);
}

#[test]
fn the_assets_deleted_on_the_phone_are_listed_by_deletion_time_with_whether_they_are_verified() {
    let mut store = Store::open_in_memory().unwrap();
    let mut all: Vec<(String, AssetState)> = Vec::new();
    for i in 0..7 {
        let state = if i % 2 == 0 {
            AssetState::Verified
        } else {
            AssetState::Uploaded
        };
        all.push((format!("r{i}"), state));
    }
    let seeds: Vec<(&str, AssetState)> = all.iter().map(|(r, s)| (r.as_str(), *s)).collect();
    seed(&mut store, &seeds);
    // Deleted at different times; r2 and r3 at the same time (the ref breaks the tie).
    for (r, at) in [("r5", 1), ("r0", 2), ("r3", 3), ("r2", 3), ("r6", 4)] {
        deleted(&mut store, &[r], at);
    }
    // A member resource of an asset is not listed: only originals are.
    store
        .conn()
        .execute(
            "INSERT INTO local_assets (local_ref, resource_kind, modified_ms, created_ms, state,
                                       image_id, local_deleted_ms)
             VALUES ('r0', 'paired_video', 1, 0, 'verified', 'clip', 2)",
            [],
        )
        .unwrap();

    let mut walked = Vec::new();
    let mut after: Option<String> = None;
    for _ in 0..10 {
        let page = assets::deleted_on_phone(store.conn(), after.as_deref(), 2).unwrap();
        assert!(page.items.len() <= 2);
        walked.extend(page.items);
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    let got: Vec<(String, i64, bool)> = walked
        .iter()
        .map(|d| (d.local_ref.clone(), d.deleted_at_ms, d.verified))
        .collect();
    assert_eq!(
        got,
        [
            ("r5".into(), 1, false),
            ("r0".into(), 2, true),
            ("r2".into(), 3, true),
            ("r3".into(), 3, false),
            ("r6".into(), 4, true),
        ]
    );
    assert_eq!(walked[0].image_id, "id-r5");
    let bad = assets::deleted_on_phone(store.conn(), Some("garbage"), 5);
    assert!(bad.is_err(), "a cursor of no read of this store is refused");
}

#[test]
fn forget_deletes_the_named_assets_in_one_statement_with_their_uploads() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[
            ("a", AssetState::Absent),
            ("b", AssetState::Verified),
            ("c", AssetState::Verified),
        ],
    );
    let gone = forgotten(&mut store, &["a", "b", "nope"]);
    assert_eq!(gone, 2);
    assert!(row(&store, "a").is_none() && row(&store, "b").is_none());
    assert!(row(&store, "c").is_some());
    assert!(
        uploads::get(store.conn(), &key("a", ResourceKind::Photo))
            .unwrap()
            .is_none()
    );
    let empty = forgotten(&mut store, &[]);
    assert_eq!(empty, 0);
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
fn every_statement_of_the_deletions_names_its_index() {
    let mut store = Store::open_in_memory().unwrap();
    let many: Vec<(String, AssetState)> = (0..3000)
        .map(|i| {
            let state = if i % 3 == 0 {
                AssetState::Verified
            } else {
                AssetState::Hashed
            };
            (format!("r{i:05}"), state)
        })
        .collect();
    let seeds: Vec<(&str, AssetState)> = many.iter().map(|(r, s)| (r.as_str(), *s)).collect();
    seed(&mut store, &seeds);
    deleted(&mut store, &["r00000", "r00003"], 5);
    store.conn().execute_batch("ANALYZE").unwrap();
    let c = store.conn();
    let list = Rc::new(vec![Value::from("r00001".to_owned())]);
    let (ms, local_ref, kind, limit) = (5_i64, "r00000", "photo", 10_i64);

    for (name, sql) in [
        ("forget a listed ref", FORGET_DELETED_SQL),
        ("forget the listed refs", assets::FORGET_SQL),
    ] {
        let found = plan(c, sql, &[&list]);
        assert!(
            found.contains("PRIMARY KEY (local_ref=?)"),
            "{name}:\n{found}"
        );
    }
    let freed = plan(c, assets::FREED_DELETED_SQL, &[&list]);
    assert!(
        freed.contains("PRIMARY KEY (local_ref=?)"),
        "the listed refs being freed:\n{freed}"
    );
    let freed = plan(c, assets::FREED_MISSING_SQL, &[&list]);
    assert!(
        freed.contains("LIST SUBQUERY") && !freed.contains("CORRELATED"),
        "the missing refs being freed:\n{freed}"
    );
    let found = plan(c, assets::FORGET_OTHER_MARKS_SQL, &[&list]);
    assert!(
        (found.contains("local_assets_deleted") || found.contains("local_assets_by_image"))
            && found.contains("PRIMARY KEY (local_ref=?)")
            && !found.contains("SCAN local_assets"),
        "the other marks of the forgotten photos:\n{found}"
    );
    let found = plan(c, MARK_DELETED_SQL, &[&list, &ms]);
    assert!(
        found.contains("PRIMARY KEY (local_ref=?)"),
        "mark a listed ref:\n{found}"
    );
    // What the phone no longer lists is the rest of the table: one pass over the table by state and
    // one pass over the list, no query per row.
    for (name, sql, params) in [
        (
            "forget the missing",
            FORGET_MISSING_SQL,
            vec![&list as &dyn ToSql],
        ),
        ("mark the missing", MARK_MISSING_SQL, vec![&list, &ms]),
    ] {
        let found = plan(c, sql, &params);
        assert!(found.contains("local_assets_by_state"), "{name}:\n{found}");
        assert!(found.contains("LIST SUBQUERY"), "{name}:\n{found}");
        assert!(!found.contains("CORRELATED"), "{name}:\n{found}");
    }
    let first = plan(c, DELETED_ON_PHONE_FIRST_SQL, &[&limit]);
    let after = plan(
        c,
        DELETED_ON_PHONE_AFTER_SQL,
        &[&ms, &local_ref, &kind, &limit],
    );
    for (name, found) in [("first page", first), ("later page", after)] {
        assert!(found.contains("local_assets_deleted"), "{name}:\n{found}");
        assert!(found.contains("local_assets_by_image"), "{name}:\n{found}");
        assert!(!found.contains("TEMP B-TREE"), "{name}:\n{found}");
    }
}

#[test]
fn narrowing_the_scope_drops_what_waits_for_upload_outside_it() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[
            ("in", AssetState::Absent),
            ("out_new", AssetState::New),
            ("out_hashed", AssetState::Hashed),
            ("out_absent", AssetState::Absent),
            ("out_sending", AssetState::Absent),
            ("out_present", AssetState::Present),
            ("out_uploaded", AssetState::Uploaded),
            ("out_verified", AssetState::Verified),
            ("out_erased", AssetState::ServerDeleted),
        ],
    );
    record_started(&mut store, &key("out_sending", ResourceKind::Photo)).unwrap();

    let dropped = drop_outside_scope(&mut store, &refs(&["in"])).unwrap();
    assert_eq!(
        dropped, 3,
        "the new, hashed and queued ones outside the scope"
    );
    for gone in ["out_new", "out_hashed", "out_absent"] {
        assert!(row(&store, gone).is_none(), "{gone} is dropped");
    }
    assert!(
        uploads::get(store.conn(), &key("out_absent", ResourceKind::Photo))
            .unwrap()
            .is_none(),
        "its queued upload went with it"
    );
    // A file a session is sending finishes; what the server holds, and the person's erase, stay.
    for kept in [
        "in",
        "out_sending",
        "out_present",
        "out_uploaded",
        "out_verified",
        "out_erased",
    ] {
        assert!(row(&store, kept).is_some(), "{kept} stays");
    }
    let due: Vec<String> = plan_uploads(&store, 0, 10)
        .unwrap()
        .into_iter()
        .map(|d| d.key.local_ref)
        .collect();
    assert_eq!(due, vec!["in".to_owned()]);

    // Widening the scope lists a dropped asset again like a new one.
    list_assets(&mut store, &[listed("out_new", ResourceKind::Photo, 1)]).unwrap();
    assert_eq!(row(&store, "out_new").unwrap().state, AssetState::New);
}

#[test]
fn dropping_outside_the_scope_is_one_pass_over_the_waiting_assets() {
    let mut store = Store::open_in_memory().unwrap();
    let many: Vec<(String, AssetState)> = (0..3000)
        .map(|i| {
            let state = if i % 3 == 0 {
                AssetState::Verified
            } else {
                AssetState::Hashed
            };
            (format!("r{i:05}"), state)
        })
        .collect();
    let seeds: Vec<(&str, AssetState)> = many.iter().map(|(r, s)| (r.as_str(), *s)).collect();
    seed(&mut store, &seeds);
    store.conn().execute_batch("ANALYZE").unwrap();
    let list = Rc::new(vec![Value::from("r00001".to_owned())]);
    let found = plan(store.conn(), DROP_OUTSIDE_SCOPE_SQL, &[&list]);
    assert!(found.contains("local_assets_by_state"), "{found}");
    assert!(found.contains("LIST SUBQUERY"), "{found}");
    assert!(!found.contains("CORRELATED"), "{found}");
}

fn exported(store: &Store, now: i64) -> Vec<String> {
    planner::needs_hashing(store, now, 100)
        .unwrap()
        .into_iter()
        .map(|row| row.key.local_ref)
        .collect()
}

fn export_failed(store: &mut Store, r: &str, now: i64, code: &str, sentence: Option<&str>) -> i64 {
    store
        .write::<_, StoreError>(|tx| {
            assets::export_failed(tx, &key(r, ResourceKind::Photo), now, code, sentence)
        })
        .unwrap()
}

#[test]
fn a_failed_export_is_not_handed_out_again_before_its_time_and_is_after_it() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[("a", AssetState::New), ("b", AssetState::New)],
    );
    assert_eq!(
        exported(&store, 1000),
        ["b", "a"],
        "the newest capture first"
    );

    let first = export_failed(
        &mut store,
        "a",
        1000,
        "icloud",
        Some("Not downloaded from iCloud."),
    );
    assert_eq!(
        first,
        1000 + uploads::backoff_secs(1),
        "the one back-off of the upload queue"
    );
    assert_eq!(exported(&store, 1000), ["b"]);
    assert_eq!(exported(&store, first - 1), ["b"]);
    assert_eq!(exported(&store, first), ["b", "a"]);

    let second = export_failed(&mut store, "a", first, "icloud", None);
    assert_eq!(second, first + uploads::backoff_secs(2));
    assert!(uploads::backoff_secs(2) > uploads::backoff_secs(1));
    let got = row(&store, "a").unwrap();
    assert_eq!((got.export_attempts, got.export_due_at), (2, second));
    assert_eq!(got.last_code.as_deref(), Some("icloud"));
    assert_eq!(
        got.last_error, None,
        "a failure without a sentence clears the old one"
    );
    // Waiting for its time is still waiting, and it is a failure to show.
    let counts = backup_counts(store.conn()).unwrap();
    assert_eq!((counts.waiting, counts.failed), (2, 1));
}

#[test]
fn a_successful_hash_resets_the_export_failures() {
    let mut store = Store::open_in_memory().unwrap();
    seed(&mut store, &[("a", AssetState::New)]);
    export_failed(
        &mut store,
        "a",
        10,
        "write",
        Some("The file could not be written."),
    );
    record_hashes(&mut store, &key("a", ResourceKind::Photo), &hashes("id-a")).unwrap();
    let got = row(&store, "a").unwrap();
    assert_eq!(got.state, AssetState::Hashed);
    assert_eq!(
        (
            got.export_attempts,
            got.export_due_at,
            got.last_code,
            got.last_error
        ),
        (0, 0, None, None)
    );
    assert_eq!(backup_counts(store.conn()).unwrap().failed, 0);
}

#[test]
fn an_export_failure_of_a_resource_that_is_not_waiting_for_export_is_refused() {
    let mut store = Store::open_in_memory().unwrap();
    seed(&mut store, &[("a", AssetState::Hashed)]);
    let result = store.write::<_, StoreError>(|tx| {
        assets::export_failed(tx, &key("a", ResourceKind::Photo), 1, "x", None)
    });
    assert!(result.is_err());
    assert!(
        store
            .write::<_, StoreError>(|tx| {
                assets::export_failed(tx, &key("zzz", ResourceKind::Photo), 1, "x", None)
            })
            .is_err()
    );
}

#[test]
fn the_export_list_names_its_index_and_leaves_out_the_deleted() {
    let mut store = Store::open_in_memory().unwrap();
    let many: Vec<(String, AssetState)> = (0..500)
        .map(|i| (format!("r{i:04}"), AssetState::New))
        .collect();
    let seeds: Vec<(&str, AssetState)> = many.iter().map(|(r, s)| (r.as_str(), *s)).collect();
    seed(&mut store, &seeds);
    store.conn().execute_batch("ANALYZE").unwrap();
    let found = plan(store.conn(), assets::TO_EXPORT_SQL, &[&0_i64, &10_i64]);
    assert!(found.contains("local_assets_by_state"), "{found}");
    assert!(!found.contains("TEMP B-TREE"), "{found}");
    store
        .conn()
        .execute(
            "UPDATE local_assets SET local_deleted_ms = 1 WHERE local_ref = 'r0000'",
            [],
        )
        .unwrap();
    assert!(!exported(&store, 0).contains(&"r0000".to_owned()));
}

fn failed_upload(store: &mut Store, r: &str, now: i64, code: &str, sentence: Option<&str>) {
    planner::record_failure(store, &key(r, ResourceKind::Photo), now, code, sentence).unwrap();
}

#[test]
fn both_stages_are_listed_with_code_sentence_attempts_and_retry_time() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[
            ("a", AssetState::New),
            ("b", AssetState::Absent),
            ("c", AssetState::Absent),
            ("d", AssetState::New),
            ("e", AssetState::Absent),
            ("f", AssetState::Verified),
        ],
    );
    export_failed(
        &mut store,
        "a",
        1000,
        "icloud",
        Some("Not downloaded from iCloud."),
    );
    let again = export_failed(
        &mut store,
        "a",
        2000,
        "icloud",
        Some("Still not downloaded."),
    );
    failed_upload(&mut store, "b", 1000, "offline", Some("connection reset"));
    failed_upload(
        &mut store,
        "c",
        1000,
        "quota_exceeded",
        Some("Your library is full."),
    );
    failed_upload(&mut store, "e", 1000, "server", None);
    // `e` then succeeded: an upload that is done is not a failure any more.
    record_uploaded(&mut store, &key("e", ResourceKind::Photo), "id-e").unwrap();

    let page = failures::failures(store.conn(), None, 10).unwrap();
    assert_eq!(page.next, None);
    let got: Vec<_> = page
        .items
        .iter()
        .map(|f| {
            (
                f.local_ref.as_str(),
                f.stage,
                f.code.as_str(),
                f.sentence.as_deref(),
                f.attempts,
                f.retry_at,
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            (
                "a",
                FailureStage::Export,
                "icloud",
                Some("Still not downloaded."),
                2,
                again
            ),
            (
                "b",
                FailureStage::Upload,
                "offline",
                None,
                1,
                1000 + uploads::backoff_secs(1)
            ),
            (
                "c",
                FailureStage::Upload,
                "quota_exceeded",
                Some("Your library is full."),
                1,
                1000 + uploads::backoff_secs(1)
            ),
        ],
        "the sentence of an offline failure is the shell's chrome, not the transport's text"
    );
    assert_eq!(backup_counts(store.conn()).unwrap().failed, 3);
}

#[test]
fn the_failures_are_paged_by_resource_without_a_repeat_or_a_skip() {
    let mut store = Store::open_in_memory().unwrap();
    let many: Vec<(String, AssetState)> = (0..25)
        .map(|i| {
            let state = if i % 2 == 0 {
                AssetState::New
            } else {
                AssetState::Absent
            };
            (format!("r{i:02}"), state)
        })
        .collect();
    let seeds: Vec<(&str, AssetState)> = many.iter().map(|(r, s)| (r.as_str(), *s)).collect();
    seed(&mut store, &seeds);
    for (i, (r, _)) in many.iter().enumerate() {
        if i % 2 == 0 {
            export_failed(&mut store, r, 10, "write", None);
        } else {
            failed_upload(&mut store, r, 10, "server", None);
        }
    }
    let mut walked = Vec::new();
    let mut after: Option<String> = None;
    for _ in 0..20 {
        let page = failures::failures(store.conn(), after.as_deref(), 4).unwrap();
        assert!(page.items.len() <= 4);
        walked.extend(page.items.into_iter().map(|f| f.local_ref));
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    let expected: Vec<String> = many.iter().map(|(r, _)| r.clone()).collect();
    assert_eq!(walked, expected);
    assert!(failures::failures(store.conn(), Some("nonsense"), 4).is_err());
}

#[test]
fn the_union_of_failures_names_both_partial_indexes() {
    let mut store = Store::open_in_memory().unwrap();
    let many: Vec<(String, AssetState)> = (0..2000)
        .map(|i| {
            let state = if i % 2 == 0 {
                AssetState::New
            } else {
                AssetState::Absent
            };
            (format!("r{i:04}"), state)
        })
        .collect();
    let seeds: Vec<(&str, AssetState)> = many.iter().map(|(r, s)| (r.as_str(), *s)).collect();
    seed(&mut store, &seeds);
    export_failed(&mut store, "r0000", 10, "write", None);
    failed_upload(&mut store, "r0001", 10, "server", None);
    store.conn().execute_batch("ANALYZE").unwrap();
    let first = plan(store.conn(), failures::FAILURES_FIRST_SQL, &[&10_i64]);
    let after = plan(
        store.conn(),
        failures::FAILURES_AFTER_SQL,
        &[&"r0000", &"photo", &10_i64],
    );
    for (name, found) in [("first page", first), ("later page", after)] {
        assert!(
            found.contains("local_assets_export_failed"),
            "{name}:\n{found}"
        );
        assert!(found.contains("uploads_failed"), "{name}:\n{found}");
        assert!(
            !found.contains("TEMP B-TREE"),
            "{name}: merged in order:\n{found}"
        );
        for line in found.lines() {
            assert!(
                !line.starts_with("SCAN") || line.contains("USING"),
                "{name} scans a table without an index:\n{found}"
            );
        }
    }
}

fn freeing(store: &mut Store, of: &[&str]) {
    store
        .write::<_, StoreError>(|tx| assets::start_freeing(tx, &refs(of)))
        .unwrap();
}

fn settled(store: &mut Store, still_here: &[&str]) {
    store
        .write::<_, StoreError>(|tx| assets::settle_freeing(tx, &refs(still_here)))
        .unwrap();
    assert!(assets::freeing(store.conn()).unwrap().is_empty());
}

/// The photos the person is asked about: deleted on the phone, still in the library.
fn asked_about(store: &Store) -> Vec<String> {
    assets::deleted_on_phone(store.conn(), None, 50)
        .unwrap()
        .items
        .into_iter()
        .map(|a| a.local_ref)
        .collect()
}

#[test]
fn a_photo_the_app_removed_to_free_space_is_never_taken_for_one_the_person_deleted() {
    // The app was killed after the system deleted the batch and before it could say so.
    let four = ["a", "b", "c", "d"].map(|r| (r, AssetState::Verified));
    let mut store = Store::open_in_memory().unwrap();
    seed(&mut store, &four);
    freeing(&mut store, &["a", "b"]);
    deleted(&mut store, &["a", "c"], 7);
    assert_eq!(asked_about(&store), ["c"], "the change history told");
    assert!(row(&store, "a").is_none(), "forgotten");

    store
        .write::<_, StoreError>(|tx| assets::reconcile_present(tx, &refs(&["c"]), 8))
        .unwrap();
    assert_eq!(
        asked_about(&store),
        ["c", "d"],
        "a listing of the library told"
    );
    assert!(row(&store, "b").is_none(), "forgotten");
}

#[test]
fn a_photo_the_app_did_not_remove_after_all_is_the_persons_to_delete() {
    let mut store = Store::open_in_memory().unwrap();
    seed(
        &mut store,
        &[("a", AssetState::Verified), ("b", AssetState::Verified)],
    );
    // The person said no to the system's question for a: the app's removal is over.
    freeing(&mut store, &["a", "b"]);
    settled(&mut store, &["a"]);
    assert!(row(&store, "b").is_none(), "gone, and by the app's hand");
    deleted(&mut store, &["a"], 7);
    assert_eq!(asked_about(&store), ["a"]);
}

#[test]
fn a_removal_the_app_was_killed_in_stays_known_when_the_next_one_starts() {
    let mut store = Store::open_in_memory().unwrap();
    let three = ["a", "b", "c"].map(|r| (r, AssetState::Verified));
    seed(&mut store, &three);
    // Killed after the system deleted a; no backup pass came before the next removal.
    freeing(&mut store, &["a"]);
    freeing(&mut store, &["b"]);
    assert_eq!(assets::freeing(store.conn()).unwrap(), ["a", "b"]);
    deleted(&mut store, &["a", "b", "c"], 7);
    assert_eq!(asked_about(&store), ["c"], "only what the person deleted");
}

#[test]
fn a_photo_that_comes_back_without_its_hash_is_read_again() {
    // An older version could leave a held photo without a hash; the repair of the update leaves out one the
    // person deleted, and this one is back from Recently Deleted.
    let mut store = Store::open_in_memory().unwrap();
    seed(&mut store, &[("a", AssetState::Verified)]);
    let same = LocalAsset {
        key: key("a", ResourceKind::Photo),
        modified_ms: row(&store, "a").unwrap().modified_ms,
        size: row(&store, "a").unwrap().size,
        created_ms: 1,
        original_name: None,
    };
    let listed = |store: &mut Store| {
        store
            .write::<_, StoreError>(|tx| assets::sync(tx, std::slice::from_ref(&same)))
            .unwrap()
    };
    set_sha256(&store, Some("sha"));
    assert_eq!(listed(&mut store).unchanged, 1);
    deleted(&mut store, &["a"], 7);
    set_sha256(&store, None);

    assert_eq!(listed(&mut store).changed, 1);
    let back = row(&store, "a").unwrap();
    assert_eq!((back.state, back.image_id), (AssetState::New, None));
    assert_eq!(listed(&mut store).unchanged, 1, "once: it waits as new");
}

#[test]
fn an_erased_photo_without_its_hash_is_read_again_when_the_person_wants_it_back() {
    let mut store = Store::open_in_memory().unwrap();
    seed(&mut store, &[("a", AssetState::ServerDeleted)]);
    set_sha256(&store, None);
    store
        .write::<_, StoreError>(|tx| assets::requeue_server_deleted(tx, &refs(&["a"])))
        .unwrap();
    assert_eq!(row(&store, "a").unwrap().state, AssetState::New);
}

fn set_sha256(store: &Store, to: Option<&str>) {
    store
        .conn()
        .execute("UPDATE local_assets SET sha256 = ?1", [to])
        .unwrap();
}
