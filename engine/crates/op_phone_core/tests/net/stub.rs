//! The stub transport: every route the app calls answers with the example of its model in the
//! generated contract, and the scenarios give the screens their four states.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use op_phone_core::cache::{Cache, Variant};
use op_phone_core::client::{
    ApiClient, CancelToken, ClientError, Credential, RetryPolicy, Route, Transport,
};
use op_phone_core::engine::SyncEngine;
use op_phone_core::store::{Store, albums, checkpoints, photos, shared};
use op_phone_core::stub::{Scenario, StubTransport};
use op_phone_core::wire::{
    APP_KINDS, CheckItem, DevicePairingCode, DeviceReport, DeviceTokenRequest, ImportBatchRequest,
    ImportItem, PassState, Platform, VerifyItem,
};
use serde_json::Value;
use tempfile::TempDir;

use super::common::{DEVICE, LIBRARY, kinds, shared_store};

fn contract(file: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(file);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn example(model: &str) -> Value {
    contract("contracts/openapi/library_models.json")["components"]["schemas"][model]["examples"][0]
        .clone()
}

fn stub(scenario: Scenario) -> ApiClient {
    ApiClient::new(
        Transport::Stub(Arc::new(StubTransport::new(scenario))),
        LIBRARY,
        DEVICE,
        Credential::new(None),
    )
    .with_retry(RetryPolicy {
        attempts: 4,
        base: std::time::Duration::from_millis(2),
        cap: std::time::Duration::from_millis(10),
    })
}

/// Adding a route to the client without teaching the stub is a compile error here.
fn every_route_is_known(route: Route<'_>) -> bool {
    match route {
        Route::SyncStream
        | Route::SyncAck
        | Route::SyncReset
        | Route::Config
        | Route::PutDevice
        | Route::BackupCheck
        | Route::BackupVerify
        | Route::ImportBatch
        | Route::Thumbnail(_)
        | Route::Preview(_)
        | Route::SharedThumbnail(..)
        | Route::SharedPreview(..)
        | Route::PhotoDetail(_)
        | Route::Annotate
        | Route::Trash
        | Route::Restore
        | Route::Original(_)
        | Route::Member(..)
        | Route::DeviceToken
        | Route::PairingPreview
        | Route::PairingClaim
        | Route::PairingToken
        | Route::AuthStatus
        | Route::ListProjects(_)
        | Route::ForgetDevice { .. }
        | Route::EndOwnKey
        | Route::Hints
        | Route::PhotoCovers
        | Route::TitleRequests { .. }
        | Route::TitleDrafts => true,
    }
}

#[tokio::test]
async fn every_route_the_app_calls_answers_with_its_contract_example() {
    let client = stub(Scenario::Full);
    let none = CancelToken::new();
    assert!(Route::FIXED.iter().all(|r| every_route_is_known(*r)));

    let config = client.config(&none).await.unwrap();
    assert_eq!(
        serde_json::to_value(&config).unwrap(),
        example("PhoneConfig")
    );

    let report = DeviceReport {
        name: "n".into(),
        platform: Platform::Ios,
        os_version: "18".into(),
        app_version: "1".into(),
        backed_up: 0,
        waiting: 0,
        failed: 0,
        last_backup_at: None,
        last_error: None,
        settings: BTreeMap::default(),
        in_flight: 0,
        pass_total: 0,
        pass_state: PassState::Idle,
        pass_started_at: None,
    };
    let device = client.put_device(&report, &none).await.unwrap();
    assert_eq!(
        serde_json::to_value(&device).unwrap(),
        example("PhoneDevice")
    );

    let code = DevicePairingCode {
        code: "stub-pairing-code".into(),
    };
    let preview = client.pairing_preview(&code, &none).await.unwrap();
    assert_eq!(
        serde_json::to_value(&preview).unwrap(),
        example("DevicePairingPreview")
    );

    let asked = [CheckItem {
        item_ref: "photo:L1".into(),
        image_id: "i".into(),
    }];
    let checked = client.check(&asked, 1000, &none).await.unwrap();
    assert_eq!(
        checked[0].item_ref, "photo:L1",
        "the answer follows the request"
    );
    assert_eq!(
        serde_json::to_value(checked[0].state).unwrap(),
        example("CheckResult")["state"]
    );

    let proved = client
        .verify(
            &[VerifyItem {
                item_ref: "photo:L1".into(),
                image_id: "i".into(),
                sha256: "a".repeat(64),
            }],
            500,
            &none,
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(proved.items[0].result).unwrap(),
        example("VerifyOutcome")["result"]
    );

    let imported = client
        .import_batch(
            &ImportBatchRequest {
                items: vec![ImportItem {
                    subject_kind: "photo".into(),
                    source_ref: "d/L1".into(),
                    image_id: Some("i".into()),
                    title: None,
                    taken_local: None,
                    offset_minutes: None,
                    taken_utc: None,
                    albums: None,
                    favourite: None,
                    archived: None,
                    description: None,
                    latitude: None,
                    longitude: None,
                    altitude_m: None,
                    place_is_estimate: false,
                }],
            },
            &none,
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(&imported).unwrap(),
        example("ImportBatchResult")
    );
}

#[tokio::test]
async fn the_acks_the_code_exchange_and_the_pictures_are_served_too() {
    let client = stub(Scenario::Full);
    let none = CancelToken::new();
    client
        .post_acks(
            &[op_phone_core::ack::Ack::parse("photo.v2:1:2:3").unwrap()],
            &none,
        )
        .await
        .unwrap();
    client.drop_checkpoints(&kinds(), &none).await.unwrap();
    let key = client
        .exchange_code(
            &DeviceTokenRequest {
                code: "c".repeat(20),
                code_verifier: "v".repeat(43),
            },
            &none,
        )
        .await
        .unwrap();
    assert!(key.secret.starts_with("op_"));
    let named = ["p1".to_owned(), "p2".to_owned(), "p3".to_owned()];
    assert_eq!(
        client.trash(&named, &none).await.unwrap(),
        3,
        "the stub trashes what is named"
    );
    assert_eq!(client.restore(&named, &none).await.unwrap(), 3);
    for route in [
        Route::Thumbnail("p1"),
        Route::Preview("p1"),
        Route::SharedThumbnail("s1", "p1"),
        Route::SharedPreview("s1", "p1"),
    ] {
        let picture = client.call_bytes(route, &none).await.unwrap();
        assert_eq!(&picture[1..4], b"PNG");
    }
}

fn engine(scenario: Scenario) -> (SyncEngine, Arc<std::sync::Mutex<Store>>, TempDir) {
    let store = shared_store();
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(Cache::open(dir.path(), 1 << 20).unwrap());
    (
        SyncEngine::new(
            Arc::clone(&store),
            stub(scenario),
            vec![cache],
            op_phone_core::changes::Changes::new(),
            kinds(),
        ),
        store,
        dir,
    )
}

#[tokio::test]
async fn the_full_scenario_fills_the_store_with_the_examples_and_ends_at_the_horizon() {
    let (engine, store, _dir) = engine(Scenario::Full);
    let report = engine.sync(&CancelToken::new()).await.unwrap();
    assert_eq!(report.horizon.as_deref(), Some("7330300"));
    let store = store.lock().unwrap();
    assert_eq!(photos::count(store.conn()).unwrap(), 1);
    let photo = &contract("contracts/json/phone_lines.json")["$defs"]["PhotoV2Line"]["examples"][0];
    let id = photo["data"]["image_id"].as_str().unwrap();
    assert!(photos::get(store.conn(), id).unwrap().is_some());
    let album_id = contract("contracts/json/phone_lines.json")["$defs"]["AlbumLine"]["examples"][0]
        ["data"]["album_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        albums::get_album(store.conn(), &album_id)
            .unwrap()
            .is_some()
    );
    assert!(
        checkpoints::all(store.conn())
            .unwrap()
            .iter()
            .all(|a| a.xid == 7_330_300)
    );
}

#[tokio::test]
async fn the_full_scenario_fills_the_shared_tables_when_the_shared_kinds_are_asked() {
    let store = shared_store();
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(Cache::open(dir.path(), 1 << 20).unwrap());
    let all: Vec<String> = APP_KINDS.iter().map(|k| (*k).to_owned()).collect();
    let engine = SyncEngine::new(
        Arc::clone(&store),
        stub(Scenario::Full),
        vec![Arc::clone(&cache)],
        op_phone_core::changes::Changes::new(),
        all,
    );
    engine.sync(&CancelToken::new()).await.unwrap();
    let line =
        &contract("contracts/json/phone_lines.json")["$defs"]["SharedAlbumLine"]["examples"][0];
    let share = line["data"]["share_id"].as_str().unwrap();
    let album = line["data"]["album_id"].as_str().unwrap();
    let image = {
        let guard = store.lock().unwrap();
        let shared_albums = shared::albums_page(guard.conn(), None, 10).unwrap();
        assert_eq!(shared_albums.items.len(), 1);
        assert_eq!(shared_albums.items[0].share_id, share);
        let member = shared::album_page(guard.conn(), share, album, None, 10).unwrap();
        assert_eq!(member.items.len(), 1, "the example's member");
        member.items[0].image_id.clone()
    };
    // A shared picture is fetched through the share's route and cached once.
    let path = stub(Scenario::Full)
        .shared_picture(
            &cache,
            Variant::Thumbnail,
            share,
            &image,
            &CancelToken::new(),
        )
        .await
        .unwrap();
    assert!(path.exists());
    // The next stream's snapshot no longer lists the share: the album and the file go.
    let mut guard = store.lock().unwrap();
    let outcome = op_phone_core::feed::apply_page(
        &mut guard,
        &[r#"{"type":"shared_album.set.v1","data":{"share_ids":[]}}"#.to_owned()],
    )
    .unwrap();
    assert_eq!(outcome.shared_withdrawn, std::slice::from_ref(&image));
    drop(guard);
    cache.remove_photo(&image).unwrap();
    assert!(cache.get(Variant::Thumbnail, &image).unwrap().is_none());
}

#[tokio::test]
async fn a_stream_that_does_not_ask_for_the_shared_kinds_carries_no_shared_line() {
    let (engine, store, _dir) = engine(Scenario::Full);
    engine.sync(&CancelToken::new()).await.unwrap();
    let guard = store.lock().unwrap();
    assert!(
        shared::albums_page(guard.conn(), None, 10)
            .unwrap()
            .items
            .is_empty()
    );
}

#[tokio::test]
async fn the_empty_scenario_completes_with_nothing_stored() {
    let (engine, store, _dir) = engine(Scenario::Empty);
    let report = engine.sync(&CancelToken::new()).await.unwrap();
    assert_eq!(report.horizon.as_deref(), Some("7330300"));
    assert_eq!(photos::count(store.lock().unwrap().conn()).unwrap(), 0);
}

#[tokio::test]
async fn the_refusing_and_offline_scenarios_give_the_failed_states() {
    let sentence = example("PhoneConfig")["refusals"]["photo_withheld"]
        .as_str()
        .unwrap()
        .to_owned();
    let error = stub(Scenario::Refusing)
        .config(&CancelToken::new())
        .await
        .unwrap_err();
    assert_eq!(
        error,
        ClientError::Refused {
            status: 410,
            code: "photo_withheld".into(),
            message: sentence
        }
    );
    let (engine, _, _dir) = engine(Scenario::Refusing);
    assert!(matches!(
        engine.sync(&CancelToken::new()).await.unwrap_err(),
        op_phone_core::engine::SyncError::Client(ClientError::Refused { .. })
    ));
    let offline = stub(Scenario::Offline)
        .config(&CancelToken::new())
        .await
        .unwrap_err();
    assert!(matches!(offline, ClientError::Offline(_)));
}

#[tokio::test]
async fn the_directory_calls_answer_in_every_scenario() {
    let none = CancelToken::new();

    let full = stub(Scenario::Full);
    let status = full.auth_status(&none).await.unwrap();
    assert!(!status.setup_required);
    assert!(status.methods.iter().any(|m| m.offered));
    assert!(
        status
            .methods
            .iter()
            .any(|m| !m.offered && m.reason.is_some()),
        "a method that is not offered carries its served reason"
    );
    let libraries = full.list_libraries(&none).await.unwrap();
    assert_eq!(
        libraries.len(),
        1,
        "the stub holds a workspace and a read-only library too, and the filter drops them"
    );
    full.revoke_own_key(&none).await.unwrap();
    let gone = full
        .forget_device(LIBRARY, DEVICE, false, &none)
        .await
        .unwrap();
    assert_eq!(serde_json::to_value(&gone).unwrap(), example("PhoneDevice"));

    let empty = stub(Scenario::Empty);
    let status = empty.auth_status(&none).await.unwrap();
    assert!(status.setup_required && status.setup_message.is_some() && status.methods.is_empty());
    assert!(empty.list_libraries(&none).await.unwrap().is_empty());

    let refusing = stub(Scenario::Refusing);
    for error in [
        refusing.auth_status(&none).await.unwrap_err(),
        refusing.list_libraries(&none).await.unwrap_err(),
        refusing
            .forget_device(LIBRARY, DEVICE, false, &none)
            .await
            .unwrap_err(),
    ] {
        assert!(
            matches!(&error, ClientError::Refused { message, .. } if !message.is_empty()),
            "{error:?}"
        );
    }

    let offline = stub(Scenario::Offline);
    assert!(matches!(
        offline.auth_status(&none).await,
        Err(ClientError::Offline(_))
    ));
    assert!(matches!(
        offline.list_libraries(&none).await,
        Err(ClientError::Offline(_))
    ));
    assert!(matches!(
        offline.forget_device(LIBRARY, DEVICE, false, &none).await,
        Err(ClientError::Offline(_))
    ));
}

#[tokio::test]
async fn the_hint_and_title_routes_answer_with_their_examples() {
    use op_phone_core::wire_hints::{HintItem, TitleDraftItem};
    let client = stub(Scenario::Full);
    let none = CancelToken::new();

    let item: HintItem = serde_json::from_value(example("HintItem")).unwrap();
    let answer = client.send_hints(&[item], &none).await.unwrap();
    assert_eq!(
        serde_json::to_value(&answer).unwrap(),
        example("HintBatchAnswer")
    );

    let requests = client.title_requests(None, &none).await.unwrap();
    assert_eq!(
        serde_json::to_value(&requests).unwrap(),
        example("TitleRequests")
    );

    let draft: TitleDraftItem = serde_json::from_value(example("TitleDraftItem")).unwrap();
    let stored = client.send_title_drafts(&[draft], &none).await.unwrap();
    assert_eq!(
        serde_json::to_value(&stored).unwrap(),
        example("TitleDraftAnswer")
    );
}
