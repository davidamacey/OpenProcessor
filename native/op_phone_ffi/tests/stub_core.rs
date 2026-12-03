//! The interface as a shell uses it, over the stub server: open, sync, read, fetch a picture,
//! cancel, and the errors in the shell's words.

#![expect(
    clippy::unwrap_used,
    reason = "the helper panics on a broken fixture; clippy.toml allows unwrap only inside #[test] functions"
)]

use op_phone_ffi::{
    AssetDescription, CancelToken, Core, Directory, HintKind, HintPayload, HintReading, LabelScore,
    LocalResource, PhoneError, PictureKind, ResourceKind, StubScenario, TitleDraft,
};
use tempfile::TempDir;

const DEVICE: &str = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";

fn open(scenario: StubScenario, dir: &TempDir) -> std::sync::Arc<Core> {
    Core::open_stub(
        dir.path().join("data").to_string_lossy().into_owned(),
        dir.path().join("caches").to_string_lossy().into_owned(),
        DEVICE.into(),
        scenario,
    )
    .unwrap()
}

#[tokio::test]
async fn the_stub_core_syncs_the_examples_and_serves_a_picture_from_the_cache() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    assert_eq!(core.photo_count().unwrap(), 0);

    let summary = core.sync_engine().sync(CancelToken::new()).await.unwrap();

    assert_eq!(summary.horizon.as_deref(), Some("7330300"));
    assert_eq!(core.photo_count().unwrap(), 1);
    let cache = core.cache();
    let path = cache
        .picture("p1".into(), PictureKind::Thumbnail, CancelToken::new())
        .await
        .unwrap();
    assert!(std::path::Path::new(&path).is_file());
    assert!(cache.used_bytes() > 0 && cache.used_bytes() <= cache.cap_bytes());
    cache.clear().unwrap();
    assert_eq!(cache.used_bytes(), 0);
}

#[tokio::test]
async fn a_cancelled_token_ends_a_call_and_the_refusing_server_is_a_served_sentence() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let token = CancelToken::new();
    token.cancel();
    assert!(token.is_cancelled());
    let error = core.sync_engine().sync(token).await.unwrap_err();
    assert!(matches!(error, PhoneError::Cancelled), "{error:?}");

    let refusing = open(StubScenario::Refusing, &TempDir::new().unwrap());
    let error = refusing
        .server_config(CancelToken::new())
        .await
        .unwrap_err();
    match error {
        PhoneError::Refused {
            status,
            code,
            message,
        } => {
            assert_eq!((status, code.as_str()), (410, "photo_withheld"));
            assert!(!message.is_empty(), "the sentence is the server's");
        }
        other => panic!("{other:?}"),
    }
    let offline = open(StubScenario::Offline, &TempDir::new().unwrap());
    assert!(matches!(
        offline.sync_engine().sync(CancelToken::new()).await,
        Err(PhoneError::Offline { .. })
    ));
}

#[tokio::test]
async fn the_backup_calls_run_end_to_end_over_the_stub() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let backup = core.backup();
    let exported = dir.path().join("IMG_1.jpg");
    std::fs::write(&exported, vec![5_u8; 4096]).unwrap();

    let listed = backup
        .list(vec![LocalResource {
            local_ref: "L1".into(),
            kind: ResourceKind::Photo,
            modified_ms: 1,
            size: Some(4096),
            created_ms: 1,
        }])
        .unwrap();
    assert_eq!(listed.added, 1);
    assert_eq!(backup.to_export(10).unwrap().len(), 1);
    let hashes = backup
        .hash(
            "L1".into(),
            ResourceKind::Photo,
            exported.to_string_lossy().into_owned(),
        )
        .await
        .unwrap();
    assert_eq!(hashes.image_id.len(), 32);

    let checked = backup.check(CancelToken::new()).await.unwrap();
    assert_eq!((checked.asked, checked.absent), (1, 1));
    let due = backup.due_uploads(0, 10).unwrap();
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].image_id, hashes.image_id);

    let uploaded = backup
        .tus_upload(
            "L1".into(),
            ResourceKind::Photo,
            exported.to_string_lossy().into_owned(),
            0,
            CancelToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(uploaded.image_id, hashes.image_id);
    let verified = backup.verify(CancelToken::new()).await.unwrap();
    assert_eq!((verified.asked, verified.kept), (1, 1));
    assert_eq!(backup.status().unwrap().backed_up, 1);

    let described = backup
        .describe(
            vec![AssetDescription {
                local_ref: "L1".into(),
                taken_local: None,
                offset_minutes: None,
                taken_utc: None,
                latitude: None,
                longitude: None,
                altitude_m: None,
                favourite: Some(true),
                albums: vec![],
                caption: None,
            }],
            CancelToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(described.written, 1);
    let key = core
        .exchange_code("c".repeat(20), "v".repeat(43), CancelToken::new())
        .await
        .unwrap();
    assert!(key.starts_with("op_"));
}

#[tokio::test]
async fn the_directory_answers_before_any_library_is_open_and_in_every_scenario() {
    let full = Directory::open_stub(StubScenario::Full);
    let status = full.auth_status(CancelToken::new()).await.unwrap();
    assert!(!status.setup_required);
    assert!(status.methods.iter().any(|m| m.offered));
    let libraries = full.list_libraries(CancelToken::new()).await.unwrap();
    assert_eq!(libraries.len(), 1);
    assert!(!libraries[0].slug.is_empty() && !libraries[0].display_name.is_empty());
    let gone = full
        .forget_device(libraries[0].slug.clone(), DEVICE.into(), CancelToken::new())
        .await
        .unwrap();
    assert!(!gone.state_label.is_empty());

    let empty = Directory::open_stub(StubScenario::Empty);
    assert!(
        empty
            .auth_status(CancelToken::new())
            .await
            .unwrap()
            .setup_required
    );
    assert!(
        empty
            .list_libraries(CancelToken::new())
            .await
            .unwrap()
            .is_empty()
    );

    let refusing = Directory::open_stub(StubScenario::Refusing);
    assert!(matches!(
        refusing.list_libraries(CancelToken::new()).await,
        Err(PhoneError::Refused { status: 410, .. })
    ));
    let offline = Directory::open_stub(StubScenario::Offline);
    assert!(matches!(
        offline.auth_status(CancelToken::new()).await,
        Err(PhoneError::Offline { .. })
    ));
    let token = CancelToken::new();
    token.cancel();
    assert!(matches!(
        full.auth_status(token).await,
        Err(PhoneError::Cancelled)
    ));
}

#[test]
fn a_directory_for_a_server_address_that_is_not_one_is_a_local_failure() {
    assert!(Directory::open("not a url".into(), None).is_err());
}

fn labels(image_id: &str) -> HintReading {
    HintReading {
        image_id: image_id.into(),
        kind: HintKind::Labels,
        model: "Vision, iOS 26.1".into(),
        payload: HintPayload::Labels {
            labels: vec![LabelScore {
                label: "beach".into(),
                confidence: 0.9,
            }],
        },
    }
}

#[tokio::test]
async fn the_hint_queue_and_the_title_calls_run_end_to_end_over_the_stub() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let hints = core.hints();
    assert_eq!(hints.enqueue(vec![labels("p1"), labels("p2")]).unwrap(), 2);
    assert_eq!(hints.pending().unwrap(), 2);

    let flush = hints.flush(CancelToken::new()).await.unwrap();

    assert_eq!((flush.sent, flush.remaining), (2, 0));
    assert_eq!(hints.pending().unwrap(), 0);

    let titles = core.titles();
    let requests = titles.requests(CancelToken::new()).await.unwrap();
    assert!(!requests.is_empty());
    assert!(!requests[0].facts.places.is_empty());
    let drafts: Vec<TitleDraft> = requests
        .iter()
        .map(|r| TitleDraft {
            memory_id: r.memory_id.clone(),
            facts_revision: r.facts_revision,
            draft: "Five days in Lisbon".into(),
        })
        .collect();
    let result = titles
        .send_drafts(drafts, CancelToken::new())
        .await
        .unwrap();
    assert_eq!(result.stored, 0);
    assert_eq!(result.refused[0].code, "title_facts_changed");
    assert!(!result.refused[0].sentence.is_empty());
}

#[tokio::test]
async fn a_reading_the_server_would_refuse_and_a_draft_of_two_lines_are_refused_in_the_core() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let mut bad = labels("p1");
    bad.payload = HintPayload::Score {
        name: "overallScore".into(),
        value: 0.5,
    };
    let error = core.hints().enqueue(vec![bad]).unwrap_err();
    assert!(matches!(error, PhoneError::Failed { .. }), "{error:?}");
    assert_eq!(core.hints().pending().unwrap(), 0);

    let error = core
        .titles()
        .send_drafts(
            vec![TitleDraft {
                memory_id: "m".into(),
                facts_revision: 1,
                draft: "one\ntwo".into(),
            }],
            CancelToken::new(),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, PhoneError::Failed { .. }), "{error:?}");
}
