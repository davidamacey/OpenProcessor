//! The backup loop against a local server: checks and verifies in the served batch sizes, what a
//! verdict does to the queue, the device report's counts and the import batch.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::{post, put};
use op_phone_core::backup::{Backup, Description};
use op_phone_core::client::CancelToken;
use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{item_ref, list_assets, plan_uploads, record_hashes, record_uploaded};
use op_phone_core::store::Store;
use op_phone_core::store::assets::{self, AssetKey, AssetState, LocalAsset, ResourceKind};
use op_phone_core::wire::{DeviceReport, PassState, PhoneConfig, Platform};
use serde_json::{Value, json};
use tempfile::TempDir;

use super::common::{DEVICE, client_for, route, serve, shared_store};

fn config(check: u32, verify: u32) -> PhoneConfig {
    PhoneConfig {
        upload_base_url: "https://h.example/phone/v1/uploads/".into(),
        upload_max_bytes: 1 << 30,
        check_max_items: check,
        verify_max_items: verify,
        feed_kinds: vec!["photo.v2".into()],
        page_size: 1000,
        cache_cap_default_bytes: 1 << 30,
        refusals: BTreeMap::new(),
        hints: true,
        hint_kinds: vec![],
        title_drafts: false,
    }
}

fn key(local_ref: &str) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind: ResourceKind::Photo,
    }
}

/// `n` hashed photos `L0000..`, oldest first.
fn hashed(store: &Arc<Mutex<Store>>, n: usize) {
    let mut store = store.lock().unwrap();
    let listed: Vec<LocalAsset> = (0..n)
        .map(|i| LocalAsset {
            key: key(&format!("L{i:04}")),
            modified_ms: 1,
            size: Some(10),
            created_ms: i64::try_from(i).unwrap(),
            original_name: None,
        })
        .collect();
    list_assets(&mut store, &listed).unwrap();
    for asset in &listed {
        let id = format!("{:0>32}", asset.key.local_ref);
        record_hashes(
            &mut store,
            &asset.key,
            &FileHashes {
                size: 10,
                sha256: "ab".repeat(32),
                imohash: "cd".repeat(16),
                image_id: id,
            },
        )
        .unwrap();
    }
}

#[derive(Clone, Default)]
struct Calls {
    sizes: Arc<Mutex<Vec<usize>>>,
    bodies: Arc<Mutex<Vec<Value>>>,
}

async fn echo(
    State((calls, field, word)): State<(Calls, &'static str, &'static str)>,
    body: Bytes,
) -> impl IntoResponse {
    let request: Value = serde_json::from_slice(&body).unwrap();
    let items = request["items"].as_array().unwrap();
    calls.sizes.lock().unwrap().push(items.len());
    let out: Vec<Value> = items
        .iter()
        .map(|item| json!({"ref": item["ref"], field: word}))
        .collect();
    axum::Json(json!({ "items": out }))
}

#[tokio::test]
async fn a_check_asks_in_the_served_batch_size_and_queues_what_the_library_lacks() {
    let store = shared_store();
    hashed(&store, 1200);
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/check"), post(echo))
            .with_state((calls.clone(), "state", "absent")),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let summary = backup
        .check(&config(1000, 500), &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(*calls.sizes.lock().unwrap(), [1000, 200]);
    assert_eq!(
        (summary.asked, summary.absent, summary.present),
        (1200, 1200, 0)
    );
    let due = plan_uploads(&store.lock().unwrap(), 0, 5000).unwrap();
    assert_eq!(due.len(), 1200, "every absent photo is queued");
}

#[tokio::test]
async fn a_verdict_of_lost_or_different_bytes_queues_the_upload_again_and_kept_is_verified() {
    let store = shared_store();
    hashed(&store, 3);
    {
        let mut guard = store.lock().unwrap();
        for i in 0..3 {
            let k = key(&format!("L{i:04}"));
            let id = format!("{:0>32}", k.local_ref);
            record_uploaded(&mut guard, &k, &"ab".repeat(32), &id).unwrap();
        }
    }
    async fn verdicts(State(calls): State<Calls>, body: Bytes) -> impl IntoResponse {
        let request: Value = serde_json::from_slice(&body).unwrap();
        calls
            .sizes
            .lock()
            .unwrap()
            .push(request["items"].as_array().unwrap().len());
        let out: Vec<Value> = request["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| {
                let word = match item["ref"].as_str().unwrap() {
                    "photo:L0000" => "kept",
                    "photo:L0001" => "missing",
                    _ => "not_stored",
                };
                json!({"ref": item["ref"], "result": word})
            })
            .collect();
        axum::Json(json!({"items": out}))
    }
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(verdicts))
            .with_state(calls.clone()),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let summary = backup
        .verify(&config(1000, 2), &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(
        *calls.sizes.lock().unwrap(),
        [2, 1],
        "the served size of 2 is respected"
    );
    assert_eq!(
        (summary.kept, summary.requeued, summary.not_stored),
        (1, 1, 1)
    );
    let guard = store.lock().unwrap();
    let state = |i: usize| {
        assets::get(guard.conn(), &key(&format!("L{i:04}")))
            .unwrap()
            .unwrap()
            .state
    };
    assert_eq!(state(0), AssetState::Verified);
    assert_eq!(
        state(1),
        AssetState::Absent,
        "the server lost its copy: upload again"
    );
    assert_eq!(
        state(2),
        AssetState::Uploaded,
        "declined on purpose: the state is kept"
    );
    assert_eq!(
        plan_uploads(&guard, 0, 10).unwrap().len(),
        1,
        "only the lost copy is queued"
    );
    let _ = item_ref(&key("L0000"));
}

#[tokio::test]
async fn a_processing_verdict_is_counted_keeps_the_upload_and_says_when_to_ask_again() {
    let store = shared_store();
    hashed(&store, 3);
    {
        let mut guard = store.lock().unwrap();
        for i in 0..3 {
            let k = key(&format!("L{i:04}"));
            let id = format!("{:0>32}", k.local_ref);
            record_uploaded(&mut guard, &k, &"ab".repeat(32), &id).unwrap();
        }
    }
    async fn verdicts(State(calls): State<Calls>, body: Bytes) -> impl IntoResponse {
        let request: Value = serde_json::from_slice(&body).unwrap();
        let items = request["items"].as_array().unwrap();
        let call = {
            let mut sizes = calls.sizes.lock().unwrap();
            sizes.push(items.len());
            sizes.len()
        };
        let out: Vec<Value> = items
            .iter()
            .map(|item| match item["ref"].as_str().unwrap() {
                "photo:L0000" => json!({"ref": item["ref"], "result": "processing", "reason": "The photo engine is not running."}),
                "photo:L0001" => json!({"ref": item["ref"], "result": "processing", "reason": null}),
                _ => json!({"ref": item["ref"], "result": "kept", "reason": null}),
            })
            .collect();
        // The first call finds everything moving, the second finds a held-up one.
        let recheck = if call == 1 { json!(10) } else { json!(60) };
        axum::Json(json!({"items": out, "recheck_after_s": recheck}))
    }
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(verdicts))
            .with_state(calls.clone()),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let summary = backup
        .verify(&config(1000, 2), &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(
        (
            summary.kept,
            summary.processing,
            summary.requeued,
            summary.not_stored
        ),
        (1, 2, 0, 0)
    );
    assert_eq!(
        summary.recheck_after_s,
        Some(60),
        "the longest wait any call asked for"
    );
    assert_eq!(
        summary.processing_reason.as_deref(),
        Some("The photo engine is not running.")
    );
    let guard = store.lock().unwrap();
    let state = |i: usize| {
        assets::get(guard.conn(), &key(&format!("L{i:04}")))
            .unwrap()
            .unwrap()
            .state
    };
    assert_eq!(
        (state(0), state(1), state(2)),
        (
            AssetState::Uploaded,
            AssetState::Uploaded,
            AssetState::Verified
        )
    );
    assert!(
        plan_uploads(&guard, i64::MAX, 10).unwrap().is_empty(),
        "nothing is sent again while the server works"
    );
}

#[tokio::test]
async fn a_verify_with_nothing_processing_has_no_recheck_time() {
    let store = shared_store();
    hashed(&store, 1);
    record_uploaded(
        &mut store.lock().unwrap(),
        &key("L0000"),
        &"ab".repeat(32),
        &format!("{:0>32}", "L0000"),
    )
    .unwrap();
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(echo))
            .with_state((calls.clone(), "result", "kept")),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));
    let summary = backup
        .verify(&config(1000, 500), &CancelToken::new())
        .await
        .unwrap();
    assert_eq!((summary.kept, summary.processing), (1, 0));
    assert_eq!(summary.recheck_after_s, None);
    assert_eq!(summary.processing_reason, None);
}

#[tokio::test]
async fn the_device_report_carries_the_counts_of_the_store() {
    let store = shared_store();
    hashed(&store, 3);
    store
        .lock()
        .unwrap()
        .write::<_, op_phone_core::store::StoreError>(|tx| {
            tx.execute(
                "UPDATE local_assets SET state = 'verified' WHERE local_ref = 'L0000'",
                [],
            )?;
            Ok(())
        })
        .unwrap();
    let seen: Arc<Mutex<Option<Value>>> = Arc::default();
    async fn put_device(
        State(seen): State<Arc<Mutex<Option<Value>>>>,
        body: Bytes,
    ) -> impl IntoResponse {
        *seen.lock().unwrap() = Some(serde_json::from_slice(&body).unwrap());
        axum::Json(json!({
            "device_id": DEVICE, "name": "n", "platform": "ios", "os_version": "18", "app_version": "1",
            "created_at": "c", "last_seen_at": "s", "last_backup_at": null, "backed_up": 1, "waiting": 2,
            "failed": 0, "processing": 0, "processing_note": null, "not_stored": 0, "not_stored_note": null,
            "last_error": null, "settings": {}, "state": "waiting", "state_label": "Waiting",
            "pass_state": "running", "in_flight": 3, "pass_total": 10, "pass_started_at": "2026-12-12T20:00:00Z"
        }))
    }
    let server = serve(
        Router::new()
            .route(&route("phone/devices/{id}"), put(put_device))
            .with_state(Arc::clone(&seen)),
    )
    .await;
    let backup = Backup::new(store, client_for(&server.url));
    let report = DeviceReport {
        name: "Anna's iPhone".into(),
        platform: Platform::Ios,
        os_version: "18.2".into(),
        app_version: "1.0.0".into(),
        backed_up: 999,
        waiting: 999,
        failed: 999,
        last_backup_at: None,
        last_error: None,
        settings: BTreeMap::new(),
        in_flight: 3,
        pass_total: 10,
        pass_state: PassState::Running,
        pass_started_at: Some("2026-12-12T20:00:00Z".into()),
    };

    backup.report(report, &CancelToken::new()).await.unwrap();

    let sent = seen.lock().unwrap().clone().unwrap();
    assert_eq!(sent["backed_up"], 1);
    assert_eq!(sent["waiting"], 2);
    assert_eq!(sent["failed"], 0);
    assert_eq!(sent["name"], "Anna's iPhone");
    // The live state of the pass goes up with the counts, so the Phones page can say "Backing up 7 of 10".
    assert_eq!(sent["in_flight"], 3);
    assert_eq!(sent["pass_total"], 10);
    assert_eq!(sent["pass_state"], "running");
    assert_eq!(sent["pass_started_at"], "2026-12-12T20:00:00Z");
}

#[tokio::test]
async fn the_import_batch_names_each_photo_by_device_and_ref_and_leaves_unproven_ones_for_the_next_pass()
 {
    let store = shared_store();
    hashed(&store, 4);
    for (name, state) in [
        ("L0000", "verified"),
        ("L0001", "present"),
        ("L0002", "uploaded"),
    ] {
        store
            .lock()
            .unwrap()
            .conn()
            .execute(
                "UPDATE local_assets SET state = ?2 WHERE local_ref = ?1",
                rusqlite::params![name, state],
            )
            .unwrap();
    }
    let calls = Calls::default();
    async fn batch(State(calls): State<Calls>, body: Bytes) -> impl IntoResponse {
        calls
            .bodies
            .lock()
            .unwrap()
            .push(serde_json::from_slice(&body).unwrap());
        axum::Json(json!({
            "n_items": 1, "written": 1, "unchanged": 0, "kept_person_change": 0, "refused": 0,
            "no_zone": 0, "refusals": [], "op_id": null, "sentence": "1 changed."
        }))
    }
    let server = serve(
        Router::new()
            .route(&route("imports/phone/batch"), post(batch))
            .with_state(calls.clone()),
    )
    .await;
    let backup = Backup::new(store, client_for(&server.url));
    let described = |local_ref: &str| Description {
        local_ref: local_ref.into(),
        taken_local: Some("2019-06-14T18:22:05".into()),
        offset_minutes: Some(60),
        taken_utc: None,
        latitude: Some(38.7),
        longitude: Some(-9.1),
        altitude_m: None,
        favourite: Some(true),
        albums: vec!["Trip".into()],
        caption: Some("pastel de nata".into()),
    };

    let summary = backup
        .describe(
            &[
                described("L0000"),
                described("L0001"),
                described("L0002"),
                described("L0003"),
                described("nobody"),
            ],
            &CancelToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(
        summary.skipped,
        ["L0002", "L0003", "nobody"],
        "an upload the server accepted but has not verified would be refused as not in the library"
    );
    let bodies = calls.bodies.lock().unwrap();
    // The album record opens the batch; the photo that names it follows.
    let album = &bodies[0]["items"][0];
    assert_eq!(album["subject_kind"], "album");
    assert_eq!(album["source_ref"], "Trip");
    assert_eq!(album["title"], "Trip");
    let item = &bodies[0]["items"][1];
    assert_eq!(item["albums"], json!(["Trip"]));
    assert_eq!(item["source_ref"], format!("{DEVICE}/L0000"));
    assert_eq!(item["image_id"], format!("{:0>32}", "L0000"));
    assert_eq!(item["subject_kind"], "photo");
    assert_eq!(item["favourite"], true);
    // The album, then the verified photo and the one the library already held.
    assert_eq!(bodies[0]["items"].as_array().unwrap().len(), 3);
    assert_eq!(
        bodies[0]["items"][2]["source_ref"],
        format!("{DEVICE}/L0001")
    );
}

#[tokio::test]
async fn an_exported_file_is_hashed_once_and_recorded() {
    let store = shared_store();
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("IMG_1.jpg");
    std::fs::write(&file, vec![9_u8; 5000]).unwrap();
    let backup = Backup::new(Arc::clone(&store), client_for("http://127.0.0.1:9"));
    backup
        .list(&[LocalAsset {
            key: key("L1"),
            modified_ms: 1,
            size: Some(5000),
            created_ms: 1,
            original_name: None,
        }])
        .unwrap();
    assert_eq!(backup.to_hash(0, 10).unwrap().len(), 1);

    let hashes = backup.hash(&key("L1"), &file).await.unwrap();

    assert_eq!(hashes.image_id.len(), 32);
    assert!(backup.to_hash(0, 10).unwrap().is_empty());
    let guard = store.lock().unwrap();
    let row = assets::get(guard.conn(), &key("L1")).unwrap().unwrap();
    assert_eq!(row.state, AssetState::Hashed);
    assert_eq!(row.image_id.as_deref(), Some(hashes.image_id.as_str()));
}
