//! Freeing up space and the delete syncs against a local server: what is offered after a proof, what
//! the verdicts do to the queue, and the trash and restore calls with their count rule.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::post;
use op_phone_core::backup::{Backup, BackupError};
use op_phone_core::client::CancelToken;
use op_phone_core::content_key::FileHashes;
use op_phone_core::planner::{list_assets, plan_uploads, record_hashes};
use op_phone_core::space::DeletionVerdict;
use op_phone_core::store::assets::{self, AssetKey, AssetState, LocalAsset, ResourceKind};
use op_phone_core::store::{Store, StoreError};
use op_phone_core::wire::PhoneConfig;
use serde_json::{Value, json};

use super::common::{client_for, route, serve, shared_store};

fn config(verify: u32) -> PhoneConfig {
    PhoneConfig {
        upload_base_url: "https://h.example/phone/v1/uploads/".into(),
        upload_max_bytes: 1 << 30,
        check_max_items: 1000,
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

/// The photo and the clip of each asset as the phone's library lists them, unchanged since [`verified`].
fn listing(names: &[&str]) -> Vec<LocalAsset> {
    names
        .iter()
        .flat_map(|name| {
            [ResourceKind::Photo, ResourceKind::PairedVideo].map(|kind| LocalAsset {
                key: AssetKey {
                    local_ref: (*name).into(),
                    kind,
                },
                modified_ms: 1,
                size: Some(10),
                created_ms: 1,
                original_name: None,
            })
        })
        .collect()
}

/// Assets `A0..` each with a photo and a paired video, 10 bytes each, verified.
fn verified(store: &Arc<Mutex<Store>>, names: &[&str]) {
    let mut store = store.lock().unwrap();
    for name in names {
        let listed = listing(&[name]);
        list_assets(&mut store, &listed).unwrap();
        for item in &listed {
            let id = format!("{}-{}", name, item.key.kind.as_str());
            record_hashes(
                &mut store,
                &item.key,
                &FileHashes {
                    size: 10,
                    sha256: "ab".repeat(32),
                    imohash: "cd".repeat(16),
                    image_id: id,
                },
            )
            .unwrap();
            assets::set_state(store.conn(), &item.key, AssetState::Verified, None).unwrap();
        }
    }
}

fn state(store: &Arc<Mutex<Store>>, name: &str, kind: ResourceKind) -> AssetState {
    let key = AssetKey {
        local_ref: name.into(),
        kind,
    };
    assets::get(store.lock().unwrap().conn(), &key)
        .unwrap()
        .unwrap()
        .state
}

fn strings(of: &[&str]) -> Vec<String> {
    of.iter().map(|s| (*s).to_owned()).collect()
}

#[derive(Clone, Default)]
struct Calls {
    sizes: Arc<Mutex<Vec<usize>>>,
    ids: Arc<Mutex<Vec<String>>>,
}

/// What the server says of one item reference.
type Verdict = fn(&str) -> &'static str;

/// The verify route: `word_of(ref)` is the verdict for each item.
async fn verdicts(
    State((calls, word_of)): State<(Calls, Verdict)>,
    body: Bytes,
) -> impl IntoResponse {
    let request: Value = serde_json::from_slice(&body).unwrap();
    let items = request["items"].as_array().unwrap();
    calls.sizes.lock().unwrap().push(items.len());
    let out: Vec<Value> = items
        .iter()
        .map(|item| json!({"ref": item["ref"], "result": word_of(item["ref"].as_str().unwrap())}))
        .collect();
    axum::Json(json!({ "items": out }))
}

fn mixed(item: &str) -> &'static str {
    match item {
        "photo:B" => "different",
        "paired_video:C" => "missing",
        "photo:D" => "not_stored",
        _ => "kept",
    }
}

#[tokio::test]
async fn only_an_asset_every_resource_of_which_the_server_proves_is_offered() {
    let store = shared_store();
    verified(&store, &["A", "B", "C", "D"]);
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(verdicts))
            .with_state((calls.clone(), mixed as Verdict)),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let verdict = backup
        .verify_for_deletion(
            &config(3),
            &strings(&["A", "B", "C", "D"]),
            &listing(&["A", "B", "C", "D"]),
            &CancelToken::new(),
        )
        .await
        .unwrap();

    let offered: Vec<(&str, u64)> = verdict
        .offered
        .iter()
        .map(|a| (a.local_ref.as_str(), a.size_bytes))
        .collect();
    assert_eq!(
        offered,
        [("A", 20)],
        "a differing, a missing and a declined resource each keep their asset back"
    );
    assert_eq!((verdict.refused, verdict.requeued), (3, 2));
    assert_eq!(
        *calls.sizes.lock().unwrap(),
        [3, 3, 2],
        "eight resources in the served size of 3"
    );
    assert_eq!(
        state(&store, "B", ResourceKind::Photo),
        AssetState::Absent,
        "different bytes: queued for upload again"
    );
    assert_eq!(
        state(&store, "C", ResourceKind::PairedVideo),
        AssetState::Absent,
        "missing: queued for upload again"
    );
    assert_eq!(
        state(&store, "D", ResourceKind::Photo),
        AssetState::Verified,
        "declined on purpose: the state is kept, the asset is not offered"
    );
    assert_eq!(
        plan_uploads(&store.lock().unwrap(), 0, 10).unwrap().len(),
        2
    );
}

fn processing_d(item: &str) -> &'static str {
    match item {
        "photo:D" => "processing",
        _ => "kept",
    }
}

#[tokio::test]
async fn an_asset_the_server_still_processes_is_not_offered_and_nothing_is_queued() {
    let store = shared_store();
    verified(&store, &["A", "D"]);
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(verdicts))
            .with_state((calls.clone(), processing_d as Verdict)),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let verdict = backup
        .verify_for_deletion(
            &config(500),
            &strings(&["A", "D"]),
            &listing(&["A", "D"]),
            &CancelToken::new(),
        )
        .await
        .unwrap();

    let offered: Vec<&str> = verdict
        .offered
        .iter()
        .map(|a| a.local_ref.as_str())
        .collect();
    assert_eq!(
        offered,
        ["A"],
        "bytes held but not finished prove nothing yet"
    );
    assert_eq!((verdict.refused, verdict.requeued), (1, 0));
    assert_eq!(
        plan_uploads(&store.lock().unwrap(), 0, 10).unwrap().len(),
        0,
        "the server holds the bytes: nothing is sent again"
    );
}

#[tokio::test]
async fn a_resource_never_hashed_keeps_its_asset_out_without_a_call_for_it() {
    let store = shared_store();
    verified(&store, &["A"]);
    store
        .lock()
        .unwrap()
        .write::<_, StoreError>(|tx| {
            tx.execute(
                "UPDATE local_assets SET sha256 = NULL WHERE resource_kind = 'paired_video'",
                [],
            )?;
            Ok(())
        })
        .unwrap();
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(verdicts))
            .with_state((calls.clone(), (|_| "kept") as Verdict)),
    )
    .await;
    let backup = Backup::new(store, client_for(&server.url));

    let verdict = backup
        .verify_for_deletion(
            &config(500),
            &strings(&["A"]),
            &listing(&["A"]),
            &CancelToken::new(),
        )
        .await
        .unwrap();

    assert!(verdict.offered.is_empty());
    assert_eq!(verdict.refused, 1);
}

#[tokio::test]
async fn a_batch_over_the_limit_is_refused_before_any_call() {
    let store = shared_store();
    let backup = Backup::new(store, client_for("http://127.0.0.1:9"));
    let too_many: Vec<String> = (0..501).map(|i| format!("r{i}")).collect();

    let outcome = backup
        .verify_for_deletion(&config(500), &too_many, &[], &CancelToken::new())
        .await;

    assert!(matches!(
        outcome,
        Err(BackupError::Store(StoreError::Invalid { .. }))
    ));
}

fn offered(verdict: &DeletionVerdict) -> Vec<&str> {
    verdict
        .offered
        .iter()
        .map(|a| a.local_ref.as_str())
        .collect()
}

#[tokio::test]
async fn an_asset_edited_on_the_phone_since_it_was_backed_up_is_not_offered() {
    let store = shared_store();
    let names = [
        "same", "edited", "resized", "gained", "unlisted", "reverted",
    ];
    verified(&store, &names);
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(verdicts))
            .with_state((Calls::default(), (|_| "kept") as Verdict)),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));
    let mut now = listing(&["same", "edited", "resized", "gained", "reverted"]);
    now[2].modified_ms = 2;
    now[5].size = Some(11);
    // The person cropped it: the library lists a rendered edit the core has never seen.
    now.push(LocalAsset {
        key: AssetKey {
            local_ref: "gained".into(),
            kind: ResourceKind::FullSizePhoto,
        },
        ..now[6].clone()
    });
    // A resource the library no longer lists is held by the server all the same: nothing is lost with it.
    now.retain(|r| r.key.local_ref != "reverted" || r.key.kind == ResourceKind::Photo);

    let verdict = backup
        .verify_for_deletion(&config(500), &strings(&names), &now, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(offered(&verdict), ["same", "reverted"]);
    assert_eq!(verdict.refused, 4);
}

/// A server that says `kept`, after the backup's listing found the photo edited while it was asked.
async fn edited_meanwhile(
    State(store): State<Arc<Mutex<Store>>>,
    body: Bytes,
) -> impl IntoResponse {
    let mut edited = listing(&["A"]);
    edited[0].modified_ms = 2;
    list_assets(&mut store.lock().unwrap(), &edited).unwrap();
    verdicts(State((Calls::default(), (|_| "kept") as Verdict)), body).await
}

#[tokio::test]
async fn an_asset_listed_as_edited_while_the_server_was_asked_is_not_offered() {
    let store = shared_store();
    verified(&store, &["A", "B"]);
    let server = serve(
        Router::new()
            .route(&route("phone/backup/verify"), post(edited_meanwhile))
            .with_state(Arc::clone(&store)),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let verdict = backup
        .verify_for_deletion(
            &config(500),
            &strings(&["A", "B"]),
            &listing(&["A", "B"]),
            &CancelToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(offered(&verdict), ["B"]);
    assert_eq!(
        state(&store, "A", ResourceKind::Photo),
        AssetState::New,
        "the edit is still to be read and sent"
    );
}

/// The trash route: answers `changed(n)` photos for a call naming `n`; records the ids.
async fn trash(State((calls, short)): State<(Calls, u32)>, body: Bytes) -> impl IntoResponse {
    let request: Value = serde_json::from_slice(&body).unwrap();
    let ids: Vec<String> = request["selection"]["image_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap().to_owned())
        .collect();
    calls.sizes.lock().unwrap().push(ids.len());
    let n = u32::try_from(ids.len()).unwrap() - short;
    calls.ids.lock().unwrap().extend(ids);
    axum::Json(json!({
        "dry_run": false, "n_photos": n, "changes": {"trashed": n}, "op_id": "op1", "job_id": null
    }))
}

fn deleted(store: &Arc<Mutex<Store>>, names: &[&str]) {
    store
        .lock()
        .unwrap()
        .write::<_, StoreError>(|tx| assets::phone_deleted(tx, &strings(names), 5))
        .unwrap();
}

#[tokio::test]
async fn what_the_phone_deleted_is_trashed_in_calls_of_200_and_then_forgotten() {
    let store = shared_store();
    let names: Vec<String> = (0..450).map(|i| format!("A{i:03}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    verified(&store, &refs);
    verified(&store, &["KEEP"]);
    deleted(&store, &refs);
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("photos/trash"), post(trash))
            .with_state((calls.clone(), 0)),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));
    let mut asked = strings(&refs);
    asked.push("KEEP".into());

    let trashed = backup
        .trash_deleted(&asked, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(*calls.sizes.lock().unwrap(), [200, 200, 50]);
    assert_eq!(trashed.image_ids.len(), 450, "one original per asset");
    let sent: BTreeSet<String> = calls.ids.lock().unwrap().iter().cloned().collect();
    assert!(
        !sent.contains("KEEP-photo"),
        "what is still on the phone is never sent"
    );
    assert!(sent.contains("A000-photo"));
    assert!(
        assets::get(
            store.lock().unwrap().conn(),
            &AssetKey {
                local_ref: "A000".into(),
                kind: ResourceKind::Photo
            }
        )
        .unwrap()
        .is_none(),
        "trashed assets are forgotten"
    );
    assert_eq!(
        state(&store, "KEEP", ResourceKind::Photo),
        AssetState::Verified
    );
}

#[tokio::test]
async fn a_server_that_changes_another_number_of_photos_forgets_nothing() {
    let store = shared_store();
    verified(&store, &["A", "B"]);
    deleted(&store, &["A", "B"]);
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("photos/trash"), post(trash))
            .with_state((calls, 1)),
    )
    .await;
    let backup = Backup::new(Arc::clone(&store), client_for(&server.url));

    let outcome = backup
        .trash_deleted(&strings(&["A", "B"]), &CancelToken::new())
        .await;

    assert!(
        matches!(
            outcome,
            Err(BackupError::ServerCount {
                asked: 2,
                changed: 1
            })
        ),
        "{outcome:?}"
    );
    assert_eq!(
        backup.deleted_on_phone(None, 10).unwrap().items.len(),
        2,
        "both are still offered"
    );
}

#[tokio::test]
async fn restore_is_the_undo_and_follows_the_same_count_rule() {
    let store = shared_store();
    let calls = Calls::default();
    let server = serve(
        Router::new()
            .route(&route("photos/restore"), post(trash))
            .with_state((calls.clone(), 0)),
    )
    .await;
    let backup = Backup::new(store, client_for(&server.url));

    let restored = backup
        .restore_on_server(&strings(&["x", "y"]), &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(restored, 2);
    assert_eq!(*calls.ids.lock().unwrap(), ["x", "y"]);
}
