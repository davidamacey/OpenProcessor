//! The upload route asks Python before it reads a byte, with the caller's credential and origin,
//! and tells Python again with the same fields after the body landed (chapter 13, lane L-FR). The
//! fake Python in `locked` mode answers as `authenticate` does: no cookie is 401, a foreign
//! `Origin` is 403 and another person's project is 404. Every test has its own project number so
//! the shared landing folder holds nothing of another test.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::body::Body;
use http::StatusCode;
use serde_json::Value;

use crate::fake_python::{
    self, BOUNDARY, Mode, ORIGIN_OK, Part, SESSION, multipart, not_found_body,
};
use crate::support::{Answer, Front, bounded, request, send, shared_folders, start_front};

const ABC: &[u8] = b"abc";

fn landing_files(project_key: i64) -> usize {
    let dir: PathBuf = shared_folders()
        .0
        .join("landing")
        .join(project_key.to_string());
    std::fs::read_dir(dir).map_or(0, Iterator::count)
}

async fn post_as(front: &Front, path: &str, headers: &[(&str, &str)], body: Vec<u8>) -> Answer {
    let mut builder = request(front, "POST", path).header(
        "content-type",
        format!("multipart/form-data; boundary={BOUNDARY}"),
    );
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    send(builder.body(Body::from(body)).unwrap()).await
}

fn upload_path(slug: &str) -> String {
    format!("/curation/projects/{slug}/ingest/upload")
}

fn form() -> Vec<u8> {
    multipart(&[Part::File("a.jpg", ABC)])
}

async fn locked() -> (Arc<fake_python::Control>, Front) {
    let (python, control) = fake_python::start(Mode::Ok).await;
    control.locked.store(true, Ordering::SeqCst);
    let front = start_front(python, &[]).await;
    (control, front)
}

fn error_code(answer: &Answer) -> String {
    answer.json()["detail"]["error"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn nothing_was_kept(control: &fake_python::Control, key: i64) {
    assert!(control.uploaded.lock().unwrap().is_empty(), "no commit");
    assert_eq!(landing_files(key), 0, "nothing landed");
}

#[tokio::test]
async fn an_upload_with_no_credential_gets_pythons_401_and_no_byte_is_stored() {
    bounded("an_upload_with_no_credential", async {
        let (control, front) = locked().await;
        let answer = post_as(&front, &upload_path("p301"), &[], form()).await;
        assert_eq!(answer.status, StatusCode::UNAUTHORIZED);
        assert_eq!(error_code(&answer), "not_signed_in");
        assert_eq!(answer.headers["content-type"], "application/json");
        nothing_was_kept(&control, 301);
    })
    .await;
}

#[tokio::test]
async fn an_upload_from_a_foreign_origin_gets_the_csrf_403_and_no_byte_is_stored() {
    bounded("an_upload_from_a_foreign_origin", async {
        let (control, front) = locked().await;
        let headers = [("cookie", SESSION), ("origin", "https://evil.example.test")];
        let answer = post_as(&front, &upload_path("p302"), &headers, form()).await;
        assert_eq!(answer.status, StatusCode::FORBIDDEN);
        assert_eq!(error_code(&answer), "csrf_origin_mismatch");
        nothing_was_kept(&control, 302);
    })
    .await;
}

#[tokio::test]
async fn a_cross_site_upload_with_the_right_origin_gets_the_csrf_403_and_no_byte_is_stored() {
    bounded("a_cross_site_upload_with_the_right_origin", async {
        let (control, front) = locked().await;
        let headers = [
            ("cookie", SESSION),
            ("origin", ORIGIN_OK),
            ("sec-fetch-site", "cross-site"),
        ];
        let answer = post_as(&front, &upload_path("p311"), &headers, form()).await;
        assert_eq!(answer.status, StatusCode::FORBIDDEN);
        assert_eq!(error_code(&answer), "csrf_origin_mismatch");
        nothing_was_kept(&control, 311);
    })
    .await;
}

#[tokio::test]
async fn an_upload_to_another_persons_project_gets_the_404_of_a_missing_one() {
    bounded("an_upload_to_another_persons_project", async {
        let (control, front) = locked().await;
        let headers = [("cookie", SESSION), ("origin", ORIGIN_OK)];
        let answer = post_as(&front, &upload_path("other303"), &headers, form()).await;
        assert_eq!(answer.status, StatusCode::NOT_FOUND);
        assert_eq!(answer.json(), not_found_body());
        nothing_was_kept(&control, 303);
    })
    .await;
}

#[tokio::test]
async fn a_core_upload_is_asked_for_too_and_a_refusal_keeps_it_out() {
    bounded("a_core_upload_is_asked_for_too", async {
        let (control, front) = locked().await;
        let body = multipart(&[Part::FileIn("image", "photo.jpg", ABC)]);
        let answer = post_as(&front, "/ingest", &[], body).await;
        assert_eq!(answer.status, StatusCode::UNAUTHORIZED);
        assert!(control.uploaded.lock().unwrap().is_empty());
        let checks = control.checks.lock().unwrap();
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].0, "core");
    })
    .await;
}

#[tokio::test]
async fn a_member_upload_forwards_the_credential_and_origin_to_both_calls() {
    bounded("a_member_upload_forwards_the_credential", async {
        let (control, front) = locked().await;
        let headers = [
            ("cookie", SESSION),
            ("origin", ORIGIN_OK),
            ("sec-fetch-site", "same-origin"),
            ("user-agent", "test-agent/1"),
            ("x-forwarded-for", "203.0.113.9"),
            ("x-custom", "stays-here"),
        ];
        let answer = post_as(&front, &upload_path("p304"), &headers, form()).await;
        assert_eq!(answer.status, StatusCode::OK, "{:?}", answer.body);
        let check = control.checks.lock().unwrap()[0].1.clone();
        let committed = control.uploaded_headers.lock().unwrap()[0].clone();
        for (what, seen) in [("upload_check", &check), ("uploaded", &committed)] {
            assert_eq!(seen["cookie"], SESSION, "{what}");
            assert_eq!(seen["origin"], ORIGIN_OK, "{what}");
            assert_eq!(seen["sec-fetch-site"], "same-origin", "{what}");
            assert_eq!(seen["user-agent"], "test-agent/1", "{what}");
            assert_eq!(seen["x-forwarded-for"], "127.0.0.1", "{what}");
            assert!(seen.contains_key("x-request-id"), "{what}");
            assert!(
                !seen.contains_key("x-custom"),
                "{what}: only the named fields"
            );
        }
        assert_eq!(landing_files(304), 0);
    })
    .await;
}

#[tokio::test]
async fn a_key_in_authorization_is_forwarded_to_both_calls() {
    bounded("a_key_in_authorization_is_forwarded", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let headers = [("authorization", "Bearer op_abcd1234_key")];
        let answer = post_as(&front, &upload_path("p305"), &headers, form()).await;
        assert_eq!(answer.status, StatusCode::OK);
        let check = control.checks.lock().unwrap()[0].1.clone();
        let committed = control.uploaded_headers.lock().unwrap()[0].clone();
        assert_eq!(check["authorization"], "Bearer op_abcd1234_key");
        assert_eq!(committed["authorization"], "Bearer op_abcd1234_key");
        assert!(!check.contains_key("cookie"));
    })
    .await;
}

#[tokio::test]
async fn a_session_that_ended_during_the_upload_is_refused_at_the_commit_and_the_files_go() {
    bounded("a_session_that_ended_during_the_upload", async {
        let (control, front) = locked().await;
        control.revoked_after_check.store(true, Ordering::SeqCst);
        let headers = [("cookie", SESSION), ("origin", ORIGIN_OK)];
        let answer = post_as(&front, &upload_path("p306"), &headers, form()).await;
        assert_eq!(answer.status, StatusCode::UNAUTHORIZED);
        assert_eq!(error_code(&answer), "session_expired");
        assert_eq!(control.checks.lock().unwrap().len(), 1, "the check passed");
        assert!(control.uploaded.lock().unwrap().is_empty(), "nothing kept");
        assert_eq!(landing_files(306), 0, "the landed file was removed");
    })
    .await;
}

#[tokio::test]
async fn a_lookup_answer_without_bytes_left_means_no_limit() {
    bounded("a_lookup_answer_without_bytes_left", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let answer = post_as(&front, &upload_path("p307"), &[], form()).await;
        assert_eq!(answer.status, StatusCode::OK);
        assert_eq!(control.uploaded.lock().unwrap().len(), 1);
        let _: Value = answer.json();
    })
    .await;
}

#[tokio::test]
async fn a_trusted_front_passes_the_clients_address_to_both_calls_and_an_untrusted_one_does_not() {
    bounded("a_trusted_front_passes_the_clients_address", async {
        for (trusted, want) in [("127.0.0.1", "203.0.113.9"), ("", "127.0.0.1")] {
            let (python, control) = fake_python::start(Mode::Ok).await;
            let front = start_front(python, &[("OP_API_TRUSTED_FRONTS", trusted)]).await;
            let headers = [("x-forwarded-for", "203.0.113.9")];
            let answer = post_as(&front, &upload_path("p308"), &headers, form()).await;
            assert_eq!(answer.status, StatusCode::OK);
            let check = control.checks.lock().unwrap()[0].1.clone();
            let committed = control.uploaded_headers.lock().unwrap()[0].clone();
            assert_eq!(check["x-forwarded-for"], want, "{trusted:?}");
            assert_eq!(committed["x-forwarded-for"], want, "{trusted:?}");
        }
    })
    .await;
}

#[tokio::test]
async fn an_upload_over_bytes_left_stops_with_413_and_nothing_stays_landed() {
    bounded("an_upload_over_bytes_left_stops_with_413", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        *control.bytes_left.lock().unwrap() = Some(5);
        let front = start_front(python, &[]).await;
        let body = multipart(&[Part::File("a.jpg", ABC), Part::File("b.jpg", ABC)]);
        let answer = post_as(&front, &upload_path("p309"), &[], body).await;
        assert_eq!(answer.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(error_code(&answer), "quota_exceeded");
        assert!(control.uploaded.lock().unwrap().is_empty(), "no commit");
        assert_eq!(landing_files(309), 0, "nothing landed");
        let one = post_as(&front, &upload_path("p310"), &[], form()).await;
        assert_eq!(one.status, StatusCode::OK, "three bytes fit in five");
    })
    .await;
}
