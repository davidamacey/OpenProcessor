//! The core routes of the front (`/ingest`, `/ingest/batch`): the form the
//! inference API took goes to the receiver with project `core`, Python is told once with the
//! form's options, and the answer is the core wire built from Python's per-photo results. The
//! expected bodies in `golden/core_ingest.json` were recorded from the response models of the
//! Python routes this replaced; the `python` entries are what the Python call answers.

use axum::body::Body;
use http::StatusCode;
use serde_json::{Value, json};

use crate::fake_python::{self, BOUNDARY, CORE_KEY, Mode, Part, multipart};
use crate::support::{Answer, Front, bounded, request, send, start_front};

const GOLDEN: &str = include_str!("golden/core_ingest.json");
const BYTES: &[u8] = b"abc";

fn golden(case: &str) -> Value {
    serde_json::from_str::<Value>(GOLDEN).unwrap()[case].clone()
}

async fn post(front: &Front, path: &str, body: Vec<u8>) -> Answer {
    send(
        request(front, "POST", path)
            .header(
                "content-type",
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            .body(Body::from(body))
            .unwrap(),
    )
    .await
}

/// The body without the elapsed time, which a test cannot know, after checking it is a number.
fn without_time(mut body: Value) -> Value {
    assert!(body["total_time_ms"].is_number(), "{body}");
    body.as_object_mut().unwrap().remove("total_time_ms");
    body
}

async fn answered(case: &str, path: &str, parts: &[Part<'_>]) -> (Answer, Value) {
    let entry = golden(case);
    let (python, control) = fake_python::start(Mode::Ok).await;
    *control.answer.lock().unwrap() = Some(entry["python"].clone());
    let front = start_front(python, &[]).await;
    let answer = post(&front, path, multipart(parts)).await;
    let calls = control.uploaded.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "one call to Python");
    assert_eq!(calls[0]["project_key"], CORE_KEY, "the project is core");
    (answer, calls[0].clone())
}

#[tokio::test]
async fn a_single_ingest_gets_the_recorded_core_answer() {
    bounded("a_single_ingest_gets_the_recorded_core_answer", async {
        for (case, id) in [
            ("single_success", "client-1"),
            ("single_duplicate", "client-2"),
            ("single_error", "client-3"),
        ] {
            let parts = [
                Part::FileIn("image", "photo.jpg", BYTES),
                Part::Text("image_id", id),
                Part::Text("stages", r#"{"ocr": false}"#),
            ];
            let (answer, call) = answered(case, "/ingest", &parts).await;
            let want = golden(case);
            assert_eq!(answer.status.as_u16(), want["status"], "{case}");
            assert_eq!(
                without_time(answer.json()),
                without_time(want["expected"].clone())
            );
            assert_eq!(call["photos"].as_array().unwrap().len(), 1);
            assert_eq!(call["options"]["image_ids"], json!([id]));
            // the processing switches are the curation upload's `stages`, forwarded as sent
            assert_eq!(call["stages"], json!({"ocr": false}));
            assert_eq!(call["options"]["skip_duplicates"], true);
            for gone in [
                "enable_ocr",
                "enable_faces",
                "enable_clip",
                "enable_detection",
                "detect_near_duplicates",
                "defer_heavy_ops",
            ] {
                assert!(call["options"].get(gone).is_none(), "{gone}: {call}");
            }
        }
    })
    .await;
}

#[tokio::test]
async fn a_batch_ingest_gets_the_recorded_core_answer() {
    bounded("a_batch_ingest_gets_the_recorded_core_answer", async {
        let parts = [
            Part::File("a.jpg", BYTES),
            Part::File("b.jpg", b"abcd"),
            Part::File("c.jpg", b"abcde"),
            Part::Text("image_ids", r#"["client-1", "client-2", "client-3"]"#),
            Part::Text("stages", r#"{"near_duplicates": false}"#),
        ];
        let (answer, call) = answered("batch_mixed", "/ingest/batch", &parts).await;
        assert_eq!(answer.status, StatusCode::CREATED);
        let want = golden("batch_mixed")["expected"].clone();
        assert_eq!(without_time(answer.json()), without_time(want));
        assert_eq!(call["photos"].as_array().unwrap().len(), 3);
        assert_eq!(call["stages"], json!({"near_duplicates": false}));
        assert_eq!(
            call["options"]["image_ids"],
            json!(["client-1", "client-2", "client-3"])
        );
    })
    .await;
}

#[tokio::test]
async fn the_core_form_is_checked_as_the_python_route_checked_it() {
    bounded("the_core_form_is_checked", async {
        let (python, _control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let cases = [
            (
                "/ingest",
                vec![Part::Text("image_id", "x")],
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            (
                "/ingest",
                vec![
                    Part::FileIn("image", "a.jpg", BYTES),
                    Part::Text("skip_duplicates", "maybe"),
                ],
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            (
                "/ingest/batch",
                vec![
                    Part::File("a.jpg", BYTES),
                    Part::Text("image_ids", r#"["a", "b"]"#),
                ],
                StatusCode::BAD_REQUEST,
            ),
            (
                "/ingest/batch",
                vec![Part::File("a.jpg", BYTES), Part::Text("image_ids", "{}")],
                StatusCode::BAD_REQUEST,
            ),
            (
                "/ingest",
                vec![Part::FileIn("image", "a.jpg", b"")],
                StatusCode::BAD_REQUEST,
            ),
            (
                "/ingest/batch",
                vec![Part::File("a.jpg", b"")],
                StatusCode::BAD_REQUEST,
            ),
        ];
        for (path, parts, status) in cases {
            let answer = post(&front, path, multipart(&parts)).await;
            assert_eq!(
                answer.status,
                status,
                "{path}: {}",
                String::from_utf8_lossy(&answer.body)
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_curation_upload_is_not_given_the_core_dialect() {
    bounded("a_curation_upload_is_not_given_the_core_dialect", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let answer = post(
            &front,
            "/curation/projects/p7/ingest/upload",
            multipart(&[Part::File("a.jpg", BYTES)]),
        )
        .await;
        assert_eq!(answer.status, StatusCode::OK);
        let calls = control.uploaded.lock().unwrap().clone();
        assert!(calls[0].get("options").is_none(), "{}", calls[0]);
        let single = post(&front, "/ingest", multipart(&[Part::File("a.jpg", BYTES)])).await;
        assert_eq!(
            single.status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "the single route reads `image`"
        );
    })
    .await;
}

#[tokio::test]
async fn a_curation_upload_forwards_its_stages_field() {
    bounded("a_curation_upload_forwards_its_stages_field", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let skipped = r#"{"faces": false, "ocr": false}"#;
        let answer = post(
            &front,
            "/curation/projects/p7/ingest/upload",
            multipart(&[Part::File("a.jpg", BYTES), Part::Text("stages", skipped)]),
        )
        .await;
        assert_eq!(answer.status, StatusCode::OK);
        let plain = post(
            &front,
            "/curation/projects/p7/ingest/upload",
            multipart(&[Part::File("a.jpg", BYTES)]),
        )
        .await;
        assert_eq!(plain.status, StatusCode::OK);
        let calls = control.uploaded.lock().unwrap().clone();
        assert_eq!(calls[0]["stages"], json!({"faces": false, "ocr": false}));
        assert!(calls[1].get("stages").is_none(), "{}", calls[1]);
    })
    .await;
}

#[tokio::test]
async fn a_curation_upload_forwards_each_files_own_stages_on_its_photo() {
    bounded("a_curation_upload_forwards_each_files_own_stages", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let by_file = r#"{"1": {"stages": {"ocr": false}}}"#;
        let answer = post(
            &front,
            "/curation/projects/p7/ingest/upload",
            multipart(&[
                Part::File("a.jpg", BYTES),
                Part::File("b.jpg", b"abcd"),
                Part::Text("stages_by_file", by_file),
            ]),
        )
        .await;
        assert_eq!(answer.status, StatusCode::OK);
        let calls = control.uploaded.lock().unwrap().clone();
        let photos = calls[0]["photos"].as_array().unwrap();
        assert!(photos[0].get("stages").is_none(), "{}", photos[0]);
        assert_eq!(photos[1]["stages"], json!({"ocr": false}));
        assert!(calls[0].get("stages").is_none(), "{}", calls[0]);
    })
    .await;
}

#[tokio::test]
async fn the_core_routes_refuse_stages_by_file_as_an_unknown_field() {
    bounded("the_core_routes_refuse_stages_by_file", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let by_file = r#"{"0": {"stages": {"ocr": false}}}"#;
        for (path, file) in [("/ingest/batch", "images"), ("/ingest", "image")] {
            let answer = post(
                &front,
                path,
                multipart(&[
                    Part::FileIn(file, "a.jpg", BYTES),
                    Part::Text("stages_by_file", by_file),
                ]),
            )
            .await;
            assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY, "{path}");
            let body: Value = serde_json::from_slice(&answer.body).unwrap();
            assert_eq!(body["detail"][0]["type"], "extra_forbidden", "{path}");
            assert_eq!(body["detail"][0]["loc"], json!(["body", "stages_by_file"]));
        }
        assert!(control.uploaded.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_removed_switch_is_refused_naming_its_replacement() {
    bounded(
        "a_removed_switch_is_refused_naming_its_replacement",
        async {
            let (python, control) = fake_python::start(Mode::Ok).await;
            let front = start_front(python, &[]).await;
            let removed = [
                ("enable_detection", "stages.detect"),
                ("enable_clip", "stages.embed_frame"),
                ("enable_faces", "stages.faces"),
                ("enable_ocr", "stages.ocr"),
                ("detect_near_duplicates", "stages.near_duplicates"),
                ("defer_heavy_ops", "stages.near_duplicates (false)"),
            ];
            for (path, file) in [("/ingest", "image"), ("/ingest/batch", "images")] {
                for (field, replacement) in removed {
                    let answer = post(
                        &front,
                        path,
                        multipart(&[
                            Part::FileIn(file, "a.jpg", BYTES),
                            Part::Text(field, "false"),
                        ]),
                    )
                    .await;
                    assert_eq!(
                        answer.status,
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "{path} {field}"
                    );
                    let body: Value = serde_json::from_slice(&answer.body).unwrap();
                    assert_eq!(body["detail"][0]["type"], "removed_field", "{path} {field}");
                    assert_eq!(body["detail"][0]["loc"], json!(["body", field]));
                    assert_eq!(body["detail"][0]["replacement"], replacement);
                }
            }
            assert!(control.uploaded.lock().unwrap().is_empty());
        },
    )
    .await;
}

#[tokio::test]
async fn a_field_the_core_routes_do_not_know_is_refused_not_ignored() {
    bounded("a_field_the_core_routes_do_not_know_is_refused", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let answer = post(
            &front,
            "/ingest",
            multipart(&[
                Part::FileIn("image", "a.jpg", BYTES),
                Part::Text("enable_face", "false"),
            ]),
        )
        .await;
        assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value = serde_json::from_slice(&answer.body).unwrap();
        assert_eq!(body["detail"][0]["type"], "extra_forbidden");
        assert_eq!(body["detail"][0]["loc"], json!(["body", "enable_face"]));
        assert!(control.uploaded.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn the_core_stages_field_must_be_a_json_object() {
    bounded("the_core_stages_field_must_be_a_json_object", async {
        let (python, control) = fake_python::start(Mode::Ok).await;
        let front = start_front(python, &[]).await;
        let answer = post(
            &front,
            "/ingest",
            multipart(&[
                Part::FileIn("image", "a.jpg", BYTES),
                Part::Text("stages", "[1]"),
            ]),
        )
        .await;
        assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(control.uploaded.lock().unwrap().is_empty());
    })
    .await;
}
