//! The interface as a shell uses it, over the stub server: open, sync, read, fetch a picture,
//! cancel, and the errors in the shell's words.

#![expect(
    clippy::unwrap_used,
    reason = "the helper panics on a broken fixture; clippy.toml allows unwrap only inside #[test] functions"
)]

use op_phone_ffi::{
    AssetDescription, CancelToken, Core, Directory, FailureStage, HintKind, HintPayload,
    HintReading, HttpHeader, LabelScore, LocalResource, PhoneError, PictureKind, ResourceKind,
    ServerReply, StubScenario, TitleDraft, UploadAnswer, UploadKey,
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
            original_name: None,
        }])
        .unwrap();
    assert_eq!(listed.added, 1);
    assert_eq!(backup.to_export(0, 10).unwrap().len(), 1);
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
    let held = backup.status().unwrap();
    assert_eq!(
        (held.on_server, held.waiting, held.backed_up),
        (1, 0, 0),
        "accepted by the server, not yet verified"
    );
    let verified = backup.verify(CancelToken::new()).await.unwrap();
    assert_eq!((verified.asked, verified.kept), (1, 1));
    assert_eq!(
        (
            verified.processing,
            verified.recheck_after_s,
            verified.processing_reason.as_deref()
        ),
        (0, None, None)
    );
    let proved = backup.status().unwrap();
    assert_eq!((proved.backed_up, proved.on_server), (1, 0));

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
    full.revoke_own_key(CancelToken::new()).await.unwrap();
    let gone = full
        .forget_device(
            libraries[0].slug.clone(),
            DEVICE.into(),
            false,
            CancelToken::new(),
        )
        .await
        .unwrap();
    assert_ne!(gone.state_label, "");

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
    assert!(Directory::open("not a url".into(), None, None).is_err());
}

#[test]
fn a_directory_with_a_pin_that_is_not_a_sha256_or_for_a_plain_address_is_a_local_failure() {
    assert!(
        Directory::open(
            "https://photos.example.org".into(),
            None,
            Some("AAAA".into())
        )
        .is_err()
    );
    let pin = "BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc=".to_owned();
    assert!(Directory::open("http://photos.example.org".into(), None, Some(pin.clone())).is_err());
    assert!(Directory::open("https://photos.example.org".into(), None, Some(pin)).is_ok());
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
    assert_ne!(result.refused[0].sentence, "");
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

#[tokio::test]
async fn deletions_on_the_phone_are_marked_listed_and_forgotten_over_the_stub() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let backup = core.backup();
    let mut resources = Vec::new();
    for (n, local_ref) in ["L1", "L2"].into_iter().enumerate() {
        let file = dir.path().join(format!("{local_ref}.jpg"));
        std::fs::write(&file, vec![u8::try_from(n).unwrap() + 3; 4096]).unwrap();
        resources.push(LocalResource {
            local_ref: local_ref.into(),
            kind: ResourceKind::Photo,
            modified_ms: 1,
            size: None,
            created_ms: i64::try_from(n).unwrap(),
            original_name: None,
        });
    }
    backup.list(resources).unwrap();
    for local_ref in ["L1", "L2"] {
        let file = dir.path().join(format!("{local_ref}.jpg"));
        backup
            .hash(
                local_ref.into(),
                ResourceKind::Photo,
                file.to_string_lossy().into_owned(),
            )
            .await
            .unwrap();
    }
    backup.check(CancelToken::new()).await.unwrap();
    let file = dir.path().join("L1.jpg");
    backup
        .tus_upload(
            "L1".into(),
            ResourceKind::Photo,
            file.to_string_lossy().into_owned(),
            0,
            CancelToken::new(),
        )
        .await
        .unwrap();
    backup.verify(CancelToken::new()).await.unwrap();
    assert_eq!(backup.status().unwrap().backed_up, 1);

    // L1 is held and verified on the server; L2 was never uploaded.
    let marked = backup
        .phone_deleted(vec!["L1".into(), "L2".into()], 5)
        .unwrap();
    assert_eq!(marked, 1);
    let page = backup.deleted_on_phone(None, 10).unwrap();
    assert_eq!(page.next, None);
    assert_eq!(page.items.len(), 1);
    assert_eq!(
        (
            page.items[0].local_ref.as_str(),
            page.items[0].deleted_at_ms,
            page.items[0].verified
        ),
        ("L1", 5, true)
    );
    let status = backup.status().unwrap();
    assert_eq!((status.backed_up, status.waiting), (1, 0));
    assert!(backup.due_uploads(0, 10).unwrap().is_empty());
    assert_eq!(
        backup.reconcile_present(vec![], 9).unwrap(),
        0,
        "L1 is marked already"
    );

    assert_eq!(backup.forget(vec!["L1".into()]).unwrap(), 1);
    assert!(backup.deleted_on_phone(None, 10).unwrap().items.is_empty());
}

fn reply(status: u16, headers: &[(&str, &str)], body: &str) -> ServerReply {
    ServerReply {
        status,
        headers: headers
            .iter()
            .map(|(name, value)| HttpHeader {
                name: (*name).into(),
                value: (*value).into(),
            })
            .collect(),
        body: body.into(),
    }
}

#[tokio::test]
async fn the_shells_own_upload_session_asks_the_core_for_the_request_and_hands_back_the_answer() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    core.set_credential(Some("op_test_0000_key".into()));
    let backup = core.backup();
    let file = dir.path().join("L1.jpg");
    std::fs::write(&file, vec![5_u8; 2048]).unwrap();
    backup
        .list(vec![LocalResource {
            local_ref: "L1".into(),
            kind: ResourceKind::Photo,
            modified_ms: 1,
            size: None,
            created_ms: 1,
            original_name: None,
        }])
        .unwrap();
    let hashes = backup
        .hash(
            "L1".into(),
            ResourceKind::Photo,
            file.to_string_lossy().into_owned(),
        )
        .await
        .unwrap();
    backup.check(CancelToken::new()).await.unwrap();

    let request = backup
        .upload_request("L1".into(), ResourceKind::Photo, CancelToken::new())
        .await
        .unwrap();
    assert_eq!(request.method, "POST");
    let header = |name: &str| {
        request
            .headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .map(|h| h.value.clone())
    };
    assert_eq!(header("OP-Role").as_deref(), Some("original"));
    assert_eq!(header("OP-Sha256"), Some(hashes.sha256.clone()));
    assert_eq!(request.sha256, hashes.sha256);
    assert_eq!(header("OP-Local-Ref").as_deref(), Some("L1"));
    assert_eq!(
        header("Authorization").as_deref(),
        Some("Bearer op_test_0000_key")
    );

    backup
        .upload_started("L1".into(), ResourceKind::Photo)
        .unwrap();
    let refused = backup
        .upload_answered(
            "L1".into(),
            ResourceKind::Photo,
            hashes.sha256.clone(),
            reply(
                413,
                &[],
                r#"{"detail":{"error":"quota_exceeded","message":"Your library is full."}}"#,
            ),
            100,
        )
        .unwrap();
    let UploadAnswer::Refused {
        code,
        sentence,
        retry_at,
    } = refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!(code, "quota_exceeded");
    assert_eq!(sentence.as_deref(), Some("Your library is full."));
    assert!(retry_at > 100);
    assert_eq!(backup.status().unwrap().failed, 1);

    let accepted = backup
        .upload_answered(
            "L1".into(),
            ResourceKind::Photo,
            request.sha256,
            reply(204, &[("OP-Image-Id", "srv-1")], ""),
            200,
        )
        .unwrap();
    assert_eq!(
        accepted,
        UploadAnswer::Accepted {
            image_id: "srv-1".into(),
            result: String::new()
        }
    );
    let error = backup
        .upload_request("L2".into(), ResourceKind::Photo, CancelToken::new())
        .await
        .unwrap_err();
    assert!(matches!(error, PhoneError::Failed { .. }), "{error:?}");
}

#[tokio::test]
async fn a_force_quit_and_a_narrowed_scope_are_answered_by_the_core_over_the_stub() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let backup = core.backup();
    let refs = ["L1", "L2", "L3"];
    backup
        .list(
            refs.iter()
                .map(|r| LocalResource {
                    local_ref: (*r).into(),
                    kind: ResourceKind::Photo,
                    modified_ms: 1,
                    size: None,
                    created_ms: 1,
                    original_name: None,
                })
                .collect(),
        )
        .unwrap();
    for r in refs {
        let file = dir.path().join(format!("{r}.jpg"));
        std::fs::write(&file, format!("bytes of {r}")).unwrap();
        backup
            .hash(
                r.into(),
                ResourceKind::Photo,
                file.to_string_lossy().into_owned(),
            )
            .await
            .unwrap();
    }
    backup.check(CancelToken::new()).await.unwrap();
    let due = |backup: &op_phone_ffi::Backup| -> Vec<String> {
        let mut refs: Vec<String> = backup
            .due_uploads(0, 10)
            .unwrap()
            .into_iter()
            .map(|p| p.local_ref)
            .collect();
        refs.sort();
        refs
    };
    assert_eq!(due(&backup), ["L1", "L2", "L3"]);

    // The session sends L1 and L2; the app is force-quit and only L2 is still held after the launch.
    for r in ["L1", "L2"] {
        backup
            .upload_started(r.into(), ResourceKind::Photo)
            .unwrap();
    }
    assert_eq!(due(&backup), ["L3"]);
    let live = vec![UploadKey {
        local_ref: "L2".into(),
        kind: ResourceKind::Photo,
    }];
    assert_eq!(backup.reset_stale_uploads(live).unwrap(), 1);
    assert_eq!(due(&backup), ["L1", "L3"]);

    // The person narrows the scope to L2 and L3: L1 waits outside it and is dropped; L2 is being sent.
    assert_eq!(
        backup
            .drop_outside_scope(vec!["L2".into(), "L3".into()])
            .unwrap(),
        1
    );
    assert_eq!(due(&backup), ["L3"]);
}

#[tokio::test]
async fn the_export_failures_are_listed_and_counted_over_the_stub() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let backup = core.backup();
    backup
        .list(vec![LocalResource {
            local_ref: "L1".into(),
            kind: ResourceKind::Photo,
            modified_ms: 1,
            size: None,
            created_ms: 1,
            original_name: None,
        }])
        .unwrap();
    let retry_at = backup
        .export_failed(
            "L1".into(),
            ResourceKind::Photo,
            1000,
            "icloud".into(),
            Some("Not downloaded from iCloud.".into()),
        )
        .unwrap();
    assert!(retry_at > 1000);
    assert!(
        backup.to_export(1000, 10).unwrap().is_empty(),
        "waiting out its back-off"
    );
    assert_eq!(backup.to_export(retry_at, 10).unwrap().len(), 1);
    assert_eq!(backup.status().unwrap().failed, 1);
    let page = backup.failures(None, 10).unwrap();
    assert_eq!(page.next, None);
    assert_eq!(page.items.len(), 1);
    let failure = &page.items[0];
    assert_eq!(
        (
            failure.stage,
            failure.code.as_str(),
            failure.sentence.as_deref(),
            failure.attempts
        ),
        (
            FailureStage::Export,
            "icloud",
            Some("Not downloaded from iCloud."),
            1
        )
    );
    assert_eq!(failure.retry_at, retry_at);
}

#[test]
fn what_is_left_to_back_up_is_read_from_the_local_queue_with_no_server() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Refusing, &dir);
    let backup = core.backup();
    backup
        .list(vec![
            LocalResource {
                local_ref: "W1".into(),
                kind: ResourceKind::Photo,
                modified_ms: 1,
                size: Some(1_500),
                created_ms: 10,
                original_name: None,
            },
            LocalResource {
                local_ref: "W2".into(),
                kind: ResourceKind::Video,
                modified_ms: 1,
                size: None,
                created_ms: 20,
                original_name: None,
            },
        ])
        .unwrap();
    let totals = backup.waiting_totals().unwrap();
    assert_eq!(
        (totals.count, totals.bytes, totals.unsized_count),
        (2, 1_500, 1)
    );
    assert_eq!(totals.count, backup.status().unwrap().waiting);
    let page = backup.waiting(None, 10).unwrap();
    assert_eq!(page.next, None);
    assert_eq!(
        page.items
            .iter()
            .map(|item| (item.local_ref.as_str(), item.created_ms, item.size))
            .collect::<Vec<_>>(),
        [("W1", 10, Some(1_500)), ("W2", 20, None)]
    );
}

#[tokio::test]
async fn freeing_up_space_offers_only_what_the_server_proves_and_the_syncs_trash_and_restore() {
    let dir = TempDir::new().unwrap();
    let core = open(StubScenario::Full, &dir);
    let backup = core.backup();
    let mut resources = Vec::new();
    for (n, local_ref) in ["L1", "L2"].into_iter().enumerate() {
        let file = dir.path().join(format!("{local_ref}.jpg"));
        std::fs::write(&file, vec![u8::try_from(n).unwrap() + 3; 4096]).unwrap();
        resources.push(LocalResource {
            local_ref: local_ref.into(),
            kind: ResourceKind::Photo,
            modified_ms: 1,
            size: None,
            created_ms: 1000 * i64::try_from(n).unwrap(),
            original_name: None,
        });
    }
    backup.list(resources.clone()).unwrap();
    for local_ref in ["L1", "L2"] {
        let file = dir.path().join(format!("{local_ref}.jpg"));
        backup
            .hash(
                local_ref.into(),
                ResourceKind::Photo,
                file.to_string_lossy().into_owned(),
            )
            .await
            .unwrap();
    }
    backup.check(CancelToken::new()).await.unwrap();
    for local_ref in ["L1", "L2"] {
        let file = dir.path().join(format!("{local_ref}.jpg"));
        backup
            .tus_upload(
                local_ref.into(),
                ResourceKind::Photo,
                file.to_string_lossy().into_owned(),
                0,
                CancelToken::new(),
            )
            .await
            .unwrap();
    }
    assert!(
        backup
            .free_up_candidates(5000, None, 500)
            .unwrap()
            .items
            .is_empty(),
        "uploaded is not yet proved"
    );
    backup.verify(CancelToken::new()).await.unwrap();

    let page = backup.free_up_candidates(5000, None, 500).unwrap();
    let names: Vec<&str> = page.items.iter().map(|a| a.local_ref.as_str()).collect();
    assert_eq!(names, ["L1", "L2"], "oldest first");
    assert_eq!(page.items[0].size_bytes, 4096);
    assert_eq!(
        backup
            .free_up_candidates(500, None, 500)
            .unwrap()
            .items
            .len(),
        1
    );

    let verdict = backup
        .verify_for_deletion(
            vec!["L1".into(), "L2".into()],
            resources,
            CancelToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(verdict.offered.len(), 2);
    assert_eq!((verdict.refused, verdict.requeued), (0, 0));

    backup.phone_deleted(vec!["L1".into()], 7).unwrap();
    let ids = backup
        .trash_deleted(vec!["L1".into(), "L2".into()], CancelToken::new())
        .await
        .unwrap();
    assert_eq!(
        ids.len(),
        1,
        "L2 is still on the phone and is never trashed"
    );
    assert!(backup.deleted_on_phone(None, 10).unwrap().items.is_empty());
    assert_eq!(
        backup
            .restore_on_server(ids, CancelToken::new())
            .await
            .unwrap(),
        1
    );
    assert!(backup.deleted_on_server(None, 10).unwrap().items.is_empty());
    assert_eq!(backup.back_up_again(vec!["L2".into()]).unwrap(), 0);
}

#[tokio::test]
async fn the_served_config_says_whether_the_server_takes_hints_and_title_drafts() {
    let dir = TempDir::new().unwrap();
    let config = open(StubScenario::Full, &dir)
        .server_config(CancelToken::new())
        .await
        .unwrap();
    // The contract's example: readings kept, drafts taken (both on by default).
    assert!(config.hints);
    assert!(config.title_drafts);
    assert!(
        !config.hint_kinds.is_empty(),
        "the stub's config names the kinds the library keeps"
    );
}
