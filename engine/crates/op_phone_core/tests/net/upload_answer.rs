//! The answer of a finished upload: what is recorded for each kind, the sentence a refusal takes,
//! the one parser for both uploaders, and the request the shell's own session sends.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use axum::routing::post;
use base64::Engine as _;
use op_phone_core::backup::{Backup, BackupError, UploadAnswer};
use op_phone_core::client::tus::{UploadJob, upload_fields};
use op_phone_core::client::{CancelToken, ClientError, delay_seconds};
use op_phone_core::planner::{apply_check, check_batch, list_assets, record_hashes};
use op_phone_core::store::Store;
use op_phone_core::store::assets::{
    self, AssetKey, AssetState, LocalAsset, ResourceKind, UploadRole,
};
use op_phone_core::store::uploads::{self, backoff_secs};
use op_phone_core::upload_answer::{RawAnswer, Verdict, header, parse};
use op_phone_core::wire::{BackupPresence, CheckResult, PhoneConfig};
use tempfile::TempDir;

use super::common::{SECRET, client_for, serve, shared_store};

fn key(local_ref: &str, kind: ResourceKind) -> AssetKey {
    AssetKey {
        local_ref: local_ref.into(),
        kind,
    }
}

fn retry(code: &str, sentence: Option<&str>, retry_after: Option<u64>) -> Verdict {
    Verdict::Retry {
        code: code.into(),
        sentence: sentence.map(Into::into),
        retry_after,
    }
}

fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter()
        .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
        .collect()
}

fn refusals() -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            "quota_exceeded".to_owned(),
            "Your library is full.".to_owned(),
        ),
        (
            "digest_mismatch".to_owned(),
            "The file changed while it was sent.".to_owned(),
        ),
    ])
}

/// A backup run with `refs` hashed, checked absent and queued.
fn queued(refs: &[&str]) -> (Backup, Arc<Mutex<Store>>) {
    let store = shared_store();
    {
        let mut held = store.lock().unwrap();
        let listed: Vec<LocalAsset> = refs
            .iter()
            .enumerate()
            .map(|(i, r)| LocalAsset {
                key: key(r, ResourceKind::Photo),
                modified_ms: 1,
                size: Some(10),
                created_ms: i64::try_from(i).unwrap(),
                original_name: None,
            })
            .collect();
        list_assets(&mut held, &listed).unwrap();
        for r in refs {
            let hashes = op_phone_core::content_key::FileHashes {
                size: 10,
                sha256: format!("sha-{r}"),
                imohash: format!("imo-{r}"),
                image_id: format!("id-{r}"),
            };
            record_hashes(&mut held, &key(r, ResourceKind::Photo), &hashes).unwrap();
        }
        let answers: Vec<CheckResult> = refs
            .iter()
            .map(|r| CheckResult {
                item_ref: format!("photo:{r}"),
                state: BackupPresence::Absent,
            })
            .collect();
        let asked = check_batch(&held).unwrap();
        apply_check(&mut held, &asked, &answers).unwrap();
    }
    (
        Backup::new(Arc::clone(&store), client_for("http://127.0.0.1:9")),
        store,
    )
}

fn answered(
    backup: &Backup,
    r: &str,
    status: u16,
    headers: &[(&str, &str)],
    body: &str,
) -> UploadAnswer {
    backup
        .upload_answered(
            &refusals(),
            &key(r, ResourceKind::Photo),
            &format!("sha-{r}"),
            &RawAnswer {
                status,
                headers: &pairs(headers),
                body: body.as_bytes(),
            },
            1000,
        )
        .unwrap()
}

#[test]
fn the_parser_reads_each_kind_of_answer_and_header_names_in_any_case() {
    let none = BTreeMap::new();
    let raw = |status, headers: &[(String, String)], body: &[u8]| {
        parse(
            &RawAnswer {
                status,
                headers,
                body,
            },
            &none,
        )
    };
    let mixed = pairs(&[("Op-Image-Id", "srv-1"), ("OP-RESULT", "accepted")]);
    assert_eq!(
        raw(204, &mixed, b""),
        Verdict::Accepted {
            image_id: Some("srv-1".into()),
            result: "accepted".into()
        }
    );
    let lower = pairs(&[("op-image-id", "srv-2")]);
    assert_eq!(
        raw(200, &lower, b""),
        Verdict::Accepted {
            image_id: Some("srv-2".into()),
            result: String::new()
        }
    );
    assert_eq!(header(&mixed, "op-result"), Some("accepted"));
    assert_eq!(
        raw(
            413,
            &[],
            br#"{"detail":{"error":"quota_exceeded","message":"Your library is full."}}"#
        ),
        Verdict::Refused {
            code: "quota_exceeded".into(),
            sentence: Some("Your library is full.".into())
        }
    );
    assert_eq!(raw(502, &[], b"<html>"), retry("server", None, None));
    assert_eq!(raw(301, &[], b""), retry("server", None, None));
    assert_eq!(
        raw(400, &[], b"not json"),
        Verdict::Refused {
            code: "refused".into(),
            sentence: None
        },
        "a refusal that carried no code and no sentence"
    );
}

#[test]
fn a_refusal_without_a_message_takes_the_served_sentence() {
    let verdict = parse(
        &RawAnswer {
            status: 413,
            headers: &[],
            body: br#"{"detail":{"error":"quota_exceeded"}}"#,
        },
        &refusals(),
    );
    assert_eq!(
        verdict,
        Verdict::Refused {
            code: "quota_exceeded".into(),
            sentence: Some("Your library is full.".into())
        }
    );
}

/// tusd checks `-max-size` before it runs the `pre-create` hook (`validateMaxSize` in `PostFile` and
/// `PostFileV2`, tusd v2.10.4 `pkg/handler/unrouted_handler.go`), so an `Upload-Length` above the limit
/// is answered by tusd itself: 413 with the plain text `ERR_MAX_SIZE_EXCEEDED: maximum size exceeded`,
/// never the hook's JSON `upload_too_large`. A 4xx is a refusal that waiting does not change.
#[test]
fn tusds_own_plain_text_413_for_a_length_over_its_limit_is_a_refusal_not_a_retry() {
    let verdict = parse(
        &RawAnswer {
            status: 413,
            headers: &pairs(&[("Content-Type", "text/plain; charset=utf-8")]),
            body: b"ERR_MAX_SIZE_EXCEEDED: maximum size exceeded\n",
        },
        &refusals(),
    );
    assert_eq!(
        verdict,
        Verdict::Refused {
            code: "refused".into(),
            sentence: None
        }
    );
}

#[test]
fn at_most_sixty_four_kibibytes_of_the_body_are_read() {
    let mut body = br#"{"detail":{"error":"quota_exceeded","message":""#.to_vec();
    body.extend(std::iter::repeat_n(b'x', 100 * 1024));
    body.extend_from_slice(br#""}}"#);
    let verdict = parse(
        &RawAnswer {
            status: 413,
            headers: &[],
            body: &body,
        },
        &BTreeMap::new(),
    );
    assert_eq!(
        verdict,
        Verdict::Refused {
            code: "refused".into(),
            sentence: None
        },
        "the document is cut at 64 KiB, so it is not read"
    );
}

#[test]
fn an_accepted_answer_marks_the_resource_uploaded_under_the_servers_id() {
    let (backup, store) = queued(&["a", "b"]);
    let got = answered(
        &backup,
        "a",
        204,
        &[("op-image-id", "srv-a"), ("op-result", "accepted")],
        "",
    );
    assert_eq!(
        got,
        UploadAnswer::Accepted {
            image_id: "srv-a".into(),
            result: "accepted".into()
        }
    );
    let row = assets::get(store.lock().unwrap().conn(), &key("a", ResourceKind::Photo))
        .unwrap()
        .unwrap();
    assert_eq!(
        (row.state, row.image_id.as_deref()),
        (AssetState::Uploaded, Some("srv-a"))
    );
    // Without the header the id the core computed stands.
    let got = answered(&backup, "b", 200, &[], "");
    assert_eq!(
        got,
        UploadAnswer::Accepted {
            image_id: "id-b".into(),
            result: String::new()
        }
    );
}

#[test]
fn a_refusal_is_recorded_with_its_code_and_sentence_and_the_back_off() {
    let (backup, store) = queued(&["a"]);
    let body = r#"{"detail":{"error":"quota_exceeded"}}"#;
    let got = answered(&backup, "a", 413, &[], body);
    let due = 1000 + backoff_secs(1);
    assert_eq!(
        got,
        UploadAnswer::Refused {
            code: "quota_exceeded".into(),
            sentence: Some("Your library is full.".into()),
            retry_at: due,
        }
    );
    let held = store.lock().unwrap();
    let upload = uploads::get(held.conn(), &key("a", ResourceKind::Photo))
        .unwrap()
        .unwrap();
    assert_eq!((upload.attempts, upload.next_attempt_at), (1, due));
    assert_eq!(upload.last_code.as_deref(), Some("quota_exceeded"));
    assert_eq!(upload.last_error.as_deref(), Some("Your library is full."));
}

#[test]
fn a_digest_mismatch_sends_the_resource_back_to_be_exported_and_hashed_again() {
    let (backup, store) = queued(&["a"]);
    let body = r#"{"detail":{"error":"digest_mismatch","message":"It changed."}}"#;
    let got = answered(&backup, "a", 422, &[], body);
    assert_eq!(
        got,
        UploadAnswer::Refused {
            code: "digest_mismatch".into(),
            sentence: Some("It changed.".into()),
            retry_at: 1000,
        },
        "export it again now"
    );
    let held = store.lock().unwrap();
    let row = assets::get(held.conn(), &key("a", ResourceKind::Photo))
        .unwrap()
        .unwrap();
    assert_eq!(row.state, AssetState::New);
    assert!(row.image_id.is_none() && row.sha256.is_none() && row.imohash.is_none());
    assert!(
        uploads::get(held.conn(), &key("a", ResourceKind::Photo))
            .unwrap()
            .is_none()
    );
    assert_eq!(row.last_code.as_deref(), Some("digest_mismatch"));
}

#[test]
fn a_server_failure_is_retried_later_and_has_no_sentence() {
    let (backup, store) = queued(&["a"]);
    let got = answered(&backup, "a", 503, &[], "busy");
    let due = 1000 + backoff_secs(1);
    assert_eq!(got, UploadAnswer::Retry { retry_at: due });
    let held = store.lock().unwrap();
    let upload = uploads::get(held.conn(), &key("a", ResourceKind::Photo))
        .unwrap()
        .unwrap();
    assert_eq!(
        (upload.attempts, upload.last_code.as_deref()),
        (1, Some("server"))
    );
    assert!(upload.last_error.is_none());
}

fn config(url: &str) -> PhoneConfig {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/openapi/library_models.json");
    let models: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut value = models["components"]["schemas"]["PhoneConfig"]["examples"][0].clone();
    value["upload_base_url"] = url.into();
    serde_json::from_value(value).unwrap()
}

/// A tus server that answers one upload and keeps the headers of its creation.
async fn fake_tus() -> (super::common::Server, Arc<Mutex<Option<HeaderMap>>>) {
    let seen: Arc<Mutex<Option<HeaderMap>>> = Arc::default();
    let sink = Arc::clone(&seen);
    let created = move |headers: HeaderMap| {
        let sink = Arc::clone(&sink);
        async move {
            *sink.lock().unwrap() = Some(headers);
            let mut out = HeaderMap::new();
            out.insert("tus-resumable", HeaderValue::from_static("1.0.0"));
            out.insert("location", HeaderValue::from_static("/phone/v1/uploads/u1"));
            (StatusCode::CREATED, out).into_response()
        }
    };
    let server = serve(
        Router::new()
            .route("/phone/v1/uploads/", post(created))
            .route(
                "/phone/v1/uploads/u1",
                axum::routing::head(|| async {
                    let mut out = HeaderMap::new();
                    out.insert("tus-resumable", HeaderValue::from_static("1.0.0"));
                    out.insert("upload-offset", HeaderValue::from(0));
                    out.insert("upload-length", HeaderValue::from(5));
                    (StatusCode::OK, out)
                })
                .patch(|| async {
                    let mut out = HeaderMap::new();
                    out.insert("tus-resumable", HeaderValue::from_static("1.0.0"));
                    out.insert("upload-offset", HeaderValue::from(5));
                    out.insert("op-image-id", HeaderValue::from_static("srv"));
                    (StatusCode::NO_CONTENT, out)
                }),
            ),
    )
    .await;
    (server, seen)
}

/// The `Upload-Metadata` header as a map of names to values.
fn decoded_metadata(headers: &HeaderMap) -> BTreeMap<String, String> {
    headers["upload-metadata"]
        .to_str()
        .unwrap()
        .split(',')
        .map(|pair| {
            let (name, value) = pair.split_once(' ').unwrap();
            let value = base64::engine::general_purpose::STANDARD
                .decode(value)
                .unwrap();
            (name.to_owned(), String::from_utf8(value).unwrap())
        })
        .collect()
}

#[tokio::test]
async fn the_request_headers_equal_the_tus_metadata_for_the_same_job() {
    let (server, seen) = fake_tus().await;
    let (backup, _store) = queued(&["a"]);
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("a.bin");
    std::fs::write(&file, b"12345").unwrap();
    let config = config(&format!("{}/phone/v1/uploads/", server.url));

    let request = backup
        .upload_request(&config, &key("a", ResourceKind::Photo))
        .unwrap();
    // The core's own tus upload sends the same fields as `Upload-Metadata`.
    let client = client_for(&server.url);
    let job = UploadJob {
        file,
        role: UploadRole::Original,
        sha256: "sha-a".into(),
        image_id: "id-a".into(),
        of_image_id: None,
        local_ref: "a".into(),
        original_name: None,
    };
    client
        .tus_upload(&config.upload_base_url, &job, None, &CancelToken::new())
        .await
        .unwrap();

    assert_eq!(request.method, "POST");
    assert_eq!(request.url, config.upload_base_url);
    let (authorization, fields): (Vec<_>, Vec<_>) = request
        .headers
        .iter()
        .cloned()
        .partition(|(name, _)| name.eq_ignore_ascii_case("authorization"));
    assert_eq!(
        authorization,
        [("Authorization".to_owned(), format!("Bearer {SECRET}"))]
    );
    let metadata = seen.lock().unwrap().take().unwrap();
    let sent = decoded_metadata(&metadata);
    let asked: BTreeMap<String, String> = fields.into_iter().collect();
    assert_eq!(
        asked, sent,
        "one field builder for the tus metadata and the session's headers"
    );
    let built: BTreeMap<String, String> = upload_fields(
        "lib",
        super::common::DEVICE,
        UploadRole::Original,
        "sha-a",
        "a",
        None,
        None,
    )
    .into_iter()
    .collect();
    assert_eq!(built, asked);
    assert!(
        request
            .headers
            .iter()
            .all(|(name, _)| !name.to_ascii_lowercase().starts_with("upload-")),
        "the draft's own headers belong to the platform's session"
    );
}

#[test]
fn a_resource_that_is_not_due_has_no_request() {
    let (backup, _store) = queued(&["a"]);
    let config = config("https://h.example/phone/v1/uploads/");
    let missing = backup.upload_request(&config, &key("zzz", ResourceKind::Photo));
    assert!(matches!(missing, Err(BackupError::NotDue)), "{missing:?}");
}

#[test]
fn nobody_signed_in_is_a_failure_not_a_request_without_a_key() {
    let (_, store) = queued(&["a"]);
    let client = client_for("http://127.0.0.1:9");
    client.credential().set(None);
    let backup = Backup::new(store, client);
    let config = config("https://h.example/phone/v1/uploads/");
    let result = backup.upload_request(&config, &key("a", ResourceKind::Photo));
    assert!(
        matches!(result, Err(BackupError::Client(ClientError::Protocol(_)))),
        "{result:?}"
    );
}

#[test]
fn the_original_name_is_sent_as_op_name_cut_to_255_bytes_at_a_character_boundary() {
    let field = |name: Option<&str>| -> Option<String> {
        upload_fields("lib", "dev", UploadRole::Original, "sha", "ref", None, name)
            .into_iter()
            .find(|(n, _)| n == "OP-Name")
            .map(|(_, v)| v)
    };
    assert_eq!(field(None), None, "no name: no field");
    assert_eq!(field(Some("")), None);
    assert_eq!(
        field(Some("IMG_1234.HEIC")).as_deref(),
        Some("IMG_1234.HEIC")
    );
    assert_eq!(
        field(Some("Straße am See – Ünï.HEIC")).as_deref(),
        Some("Straße am See – Ünï.HEIC"),
        "UTF-8 goes through whole"
    );
    // 128 two-byte characters are 256 bytes: the last one does not fit, so it is dropped whole.
    let long = "é".repeat(128);
    let cut = field(Some(&long)).unwrap();
    assert_eq!(cut.len(), 254);
    assert!(cut.chars().all(|c| c == 'é'));
    let ascii = "a".repeat(400);
    assert_eq!(field(Some(&ascii)).unwrap().len(), 255);
}

#[test]
fn the_name_the_shell_listed_is_in_the_sessions_headers_for_that_resource() {
    let (backup, store) = queued(&["a"]);
    // The resource was listed before names were carried; listed again unchanged it takes the name.
    list_assets(
        &mut store.lock().unwrap(),
        &[LocalAsset {
            key: key("a", ResourceKind::Photo),
            modified_ms: 1,
            size: Some(10),
            created_ms: 0,
            original_name: Some("IMG_0042.HEIC".into()),
        }],
    )
    .unwrap();
    let config = config("https://h.example/phone/v1/uploads/");
    let request = backup
        .upload_request(&config, &key("a", ResourceKind::Photo))
        .unwrap();
    assert!(
        request
            .headers
            .contains(&("OP-Name".to_owned(), "IMG_0042.HEIC".to_owned())),
        "{:?}",
        request.headers
    );
}

/// A Live Photo `L1`: its still is uploaded (the server's 201 came) and its clip waits in the queue.
fn live_pair() -> (Backup, Arc<Mutex<Store>>) {
    let store = shared_store();
    {
        let mut held = store.lock().unwrap();
        let listed: Vec<LocalAsset> = [ResourceKind::Photo, ResourceKind::PairedVideo]
            .into_iter()
            .map(|kind| LocalAsset {
                key: key("L1", kind),
                modified_ms: 1,
                size: Some(10),
                created_ms: 1,
                original_name: None,
            })
            .collect();
        list_assets(&mut held, &listed).unwrap();
        for item in &listed {
            let kind = item.key.kind.as_str();
            let hashes = op_phone_core::content_key::FileHashes {
                size: 10,
                sha256: format!("sha-{kind}"),
                imohash: format!("imo-{kind}"),
                image_id: format!("id-{kind}"),
            };
            record_hashes(&mut held, &item.key, &hashes).unwrap();
        }
        let answers: Vec<CheckResult> = ["photo:L1", "paired_video:L1"]
            .into_iter()
            .map(|r| CheckResult {
                item_ref: r.into(),
                state: BackupPresence::Absent,
            })
            .collect();
        let asked = check_batch(&held).unwrap();
        apply_check(&mut held, &asked, &answers).unwrap();
        op_phone_core::planner::record_uploaded(
            &mut held,
            &key("L1", ResourceKind::Photo),
            "sha-photo",
            "id-photo",
        )
        .unwrap();
    }
    (
        Backup::new(Arc::clone(&store), client_for("http://127.0.0.1:9")),
        store,
    )
}

#[test]
fn an_answer_to_a_file_that_was_edited_meanwhile_is_outdated_and_records_nothing() {
    let (backup, store) = queued(&["L1"]);
    let k = key("L1", ResourceKind::Photo);
    backup.started(&k).unwrap();
    let edited = LocalAsset {
        key: k.clone(),
        modified_ms: 2,
        size: Some(10),
        created_ms: 0,
        original_name: None,
    };
    backup.list(&[edited]).unwrap();

    let mismatch = r#"{"detail":{"error":"digest_mismatch","message":"m"}}"#;
    for (status, body) in [(201, ""), (409, "{}"), (409, mismatch), (503, "")] {
        let got = answered(&backup, "L1", status, &[("OP-Image-Id", "srv")], body);
        assert_eq!(got, UploadAnswer::Outdated, "{status} {body}");
        let held = store.lock().unwrap();
        let row = assets::get(held.conn(), &k).unwrap().unwrap();
        assert_eq!(
            (row.state, row.last_code, row.image_id),
            (AssetState::New, None, None)
        );
    }
}

fn clip_answered(backup: &Backup, status: u16, body: &str, now: i64) -> UploadAnswer {
    backup
        .upload_answered(
            &refusals(),
            &key("L1", ResourceKind::PairedVideo),
            "sha-paired_video",
            &RawAnswer {
                status,
                headers: &[],
                body: body.as_bytes(),
            },
            now,
        )
        .unwrap()
}

#[test]
fn a_clip_refused_because_the_server_does_not_know_its_still_waits_and_is_no_failure() {
    let (backup, store) = live_pair();
    let body = r#"{"detail":{"error":"upload_original_unknown","message":"The photo is not on the server yet."}}"#;
    let clip = key("L1", ResourceKind::PairedVideo);

    let got = clip_answered(&backup, 409, body, 1000);

    let due = 1000 + uploads::BACKOFF_BASE_SECS;
    assert_eq!(
        got,
        UploadAnswer::Refused {
            code: "upload_original_unknown".into(),
            sentence: Some("The photo is not on the server yet.".into()),
            retry_at: due,
        }
    );
    let held = store.lock().unwrap();
    let upload = uploads::get(held.conn(), &clip).unwrap().unwrap();
    assert_eq!(
        (upload.state, upload.attempts, upload.next_attempt_at),
        (uploads::UploadState::Queued, 0, due),
        "no attempt is spent: the clip waits for its still"
    );
    assert_eq!(
        op_phone_core::store::counts::backup_counts(held.conn())
            .unwrap()
            .failed,
        0,
        "it is not shown as failing"
    );
    assert!(
        op_phone_core::planner::plan_uploads(&held, due - 1, 10)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        op_phone_core::planner::plan_uploads(&held, due, 10)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn the_wait_for_the_still_does_not_grow_with_each_refusal_nor_reset_earlier_failures() {
    let (backup, store) = live_pair();
    let clip = key("L1", ResourceKind::PairedVideo);
    // An earlier, real failure stays counted.
    clip_answered(&backup, 503, "", 500);
    let body = r#"{"detail":{"error":"upload_original_unknown"}}"#;
    clip_answered(&backup, 409, body, 1000);
    clip_answered(&backup, 409, body, 2000);
    let held = store.lock().unwrap();
    let upload = uploads::get(held.conn(), &clip).unwrap().unwrap();
    assert_eq!(upload.attempts, 1, "only the 503 was a failure");
    assert_eq!(upload.next_attempt_at, 2000 + uploads::BACKOFF_BASE_SECS);
}

#[test]
fn an_original_refused_with_that_code_is_a_failure_like_any_other() {
    let (backup, store) = queued(&["a"]);
    answered(
        &backup,
        "a",
        409,
        &[],
        r#"{"detail":{"error":"upload_original_unknown"}}"#,
    );
    let held = store.lock().unwrap();
    let upload = uploads::get(held.conn(), &key("a", ResourceKind::Photo))
        .unwrap()
        .unwrap();
    assert_eq!(upload.attempts, 1);
}

#[test]
fn retry_after_is_read_as_delay_seconds_only() {
    // RFC 9110 section 10.2.3: `Retry-After = HTTP-date / delay-seconds`, delay-seconds = 1*DIGIT.
    // The server's hooks send seconds, so the date form is not read.
    assert_eq!(delay_seconds("60"), Some(60));
    assert_eq!(delay_seconds("  30 "), Some(30));
    assert_eq!(delay_seconds("0"), Some(0));
    for not_seconds in [
        "",
        "+60",
        "-5",
        "1.5",
        "sixty",
        "Wed, 21 Oct 2026 07:28:00 GMT",
        "99999999999999999999999",
    ] {
        assert_eq!(delay_seconds(not_seconds), None, "{not_seconds:?}");
    }
}

#[test]
fn a_503_answer_carries_its_retry_after_and_the_code_and_sentence_of_its_body() {
    let none = BTreeMap::new();
    let headers = pairs(&[("Retry-After", "60")]);
    let body = br#"{"detail":{"error":"processing_backlog","message":"Still processing earlier photos."}}"#;
    let verdict = parse(
        &RawAnswer {
            status: 503,
            headers: &headers,
            body,
        },
        &none,
    );
    assert_eq!(
        verdict,
        retry(
            "processing_backlog",
            Some("Still processing earlier photos."),
            Some(60)
        )
    );
    let date = pairs(&[("retry-after", "Wed, 21 Oct 2026 07:28:00 GMT")]);
    let verdict = parse(
        &RawAnswer {
            status: 503,
            headers: &date,
            body: b"",
        },
        &none,
    );
    assert_eq!(verdict, retry("server", None, None));
}

#[test]
fn a_503_with_retry_after_waits_that_long_but_never_less_than_the_ladder_nor_more_than_its_cap() {
    let storage = r#"{"detail":{"error":"storage_unavailable"}}"#;
    for (retry_after, expected_wait) in [
        (60, 60),
        (30, 30),
        (5, 30),
        (600, 600),
        (99_999, uploads::BACKOFF_CAP_SECS),
    ] {
        let (backup, store) = queued(&["a"]);
        let got = answered(
            &backup,
            "a",
            503,
            &[("Retry-After", &retry_after.to_string())],
            storage,
        );
        assert_eq!(
            got,
            UploadAnswer::Retry {
                retry_at: 1000 + expected_wait
            },
            "Retry-After {retry_after}"
        );
        let held = store.lock().unwrap();
        let upload = uploads::get(held.conn(), &key("a", ResourceKind::Photo))
            .unwrap()
            .unwrap();
        assert_eq!(upload.attempts, 1, "a server in trouble is a failure");
        assert_eq!(upload.last_code.as_deref(), Some("storage_unavailable"));
    }
}

#[test]
fn the_ladder_still_governs_after_many_failures_when_retry_after_is_short() {
    let (backup, store) = queued(&["a"]);
    {
        let mut held = store.lock().unwrap();
        for _ in 0..3 {
            op_phone_core::planner::record_failure(
                &mut held,
                &key("a", ResourceKind::Photo),
                0,
                "server",
                None,
            )
            .unwrap();
        }
    }
    let got = answered(&backup, "a", 503, &[("Retry-After", "60")], "");
    assert_eq!(
        got,
        UploadAnswer::Retry {
            retry_at: 1000 + backoff_secs(4)
        }
    );
}

#[test]
fn a_processing_backlog_makes_the_upload_wait_without_counting_a_failure() {
    let (backup, store) = queued(&["a"]);
    let body =
        r#"{"detail":{"error":"processing_backlog","message":"Still processing earlier photos."}}"#;
    let got = answered(&backup, "a", 503, &[("Retry-After", "60")], body);
    assert_eq!(got, UploadAnswer::Retry { retry_at: 1060 });
    let held = store.lock().unwrap();
    let upload = uploads::get(held.conn(), &key("a", ResourceKind::Photo))
        .unwrap()
        .unwrap();
    assert_eq!(
        (upload.state, upload.attempts, upload.next_attempt_at),
        (uploads::UploadState::Queued, 0, 1060),
        "the server asked the phone to slow down: that is waiting, not failing"
    );
    assert_eq!(
        op_phone_core::store::counts::backup_counts(held.conn())
            .unwrap()
            .failed,
        0
    );
}
