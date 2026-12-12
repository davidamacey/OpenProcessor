//! Which photos are handed on, refused or held, and in what order the answer lists them.

use axum::body::Body;
use axum::http::StatusCode;
use op_ingest::upload::{FileChoice, router};

use crate::common::{answer, form, landing_files, multipart_request, pattern, rig};

#[tokio::test]
async fn a_photo_refused_for_its_extension_is_listed_first_and_the_rest_go_through() {
    let rig = rig(&[]);
    let (a, b, c) = (pattern(1, 900), pattern(2, 900), pattern(3, 900));
    let (content_type, body) = form(&[
        ("image_paths", None, br#"["a.jpg","b.docx","c.png"]"#),
        ("source", None, b"camera"),
        ("images", Some("a.jpg"), &a),
        ("images", Some("b.docx"), &b),
        ("images", Some("c.png"), &c),
    ]);
    let got = answer(
        &rig.app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    assert_eq!(got.body["status"], "partial");
    assert_eq!(got.body["summary"]["failed"], 1);
    assert_eq!(got.body["summary"]["successful"], 2);
    let results = got.body["results"].as_array().unwrap();
    let order: Vec<&str> = results
        .iter()
        .map(|r| r["source_identifier"].as_str().unwrap())
        .collect();
    assert_eq!(order, ["b.docx", "a.jpg", "c.png"]);
    assert_eq!(results[0]["error_kind"], "unsupported_type");
    let seen = rig.sink.seen.lock().unwrap().clone();
    assert_eq!(seen.iter().map(|s| s.index).collect::<Vec<_>>(), [0, 2]);
    assert_eq!(seen[1].extension, ".png");
    let end = rig.sink.ends.lock().unwrap()[0].clone();
    assert_eq!(end.source, "camera");
    assert_eq!(end.run_id, None);
    // the refused photo's file is gone, the two accepted ones stay with the sink
    assert_eq!(landing_files(&rig.landing_root).len(), 2);
}

#[tokio::test]
async fn image_paths_in_the_middle_keeps_photo_order_and_defaults_fill_the_rest() {
    let rig = rig(&[]);
    let (a, b) = (pattern(4, 700), pattern(5, 700));
    let (content_type, body) = form(&[
        ("images", Some("a.jpg"), &a),
        ("image_paths", None, br#"["x/first.jpeg","x/second.jpg"]"#),
        ("images", Some("b.jpg"), &b),
    ]);
    let got = answer(
        &rig.app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    let seen = rig.sink.seen.lock().unwrap().clone();
    assert_eq!(seen[0].identifier, "x/first.jpeg");
    assert_eq!(seen[0].extension, ".jpeg");
    assert_eq!(seen[1].identifier, "x/second.jpg");
    assert_eq!(seen[0].bytes, a);
    assert_eq!(seen[1].bytes, b);
    assert_eq!(rig.sink.ends.lock().unwrap()[0].source, "upload");
}

#[tokio::test]
async fn without_image_paths_the_file_names_are_the_identifiers() {
    let rig = rig(&[]);
    let (content_type, body) = form(&[
        ("images", Some("one.jpg"), &pattern(6, 300)),
        ("images", Some(""), &pattern(7, 300)),
    ]);
    let got = answer(
        &rig.app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    let ids: Vec<String> = rig
        .sink
        .seen
        .lock()
        .unwrap()
        .iter()
        .map(|s| s.identifier.clone())
        .collect();
    assert_eq!(ids, ["one.jpg", "upload_1"]);
}

#[tokio::test]
async fn a_request_without_a_resolved_project_is_refused_before_its_body_is_read() {
    let rig = rig(&[]);
    let bare = router(std::sync::Arc::clone(&rig.state));
    let (content_type, body) = form(&[("images", Some("a.jpg"), b"abc")]);
    let got = answer(
        &bare,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        rig.sink
            .accept_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    assert!(landing_files(&rig.landing_root).is_empty());
}

#[tokio::test]
async fn the_stages_field_reaches_the_sink_as_the_json_object_that_was_sent() {
    let rig = rig(&[]);
    let a = pattern(6, 700);
    let (content_type, body) = form(&[
        ("images", Some("a.jpg"), &a),
        ("stages", None, br#"{"faces": false, "ocr": false}"#),
    ]);
    let got = answer(
        &rig.app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    let end = rig.sink.ends.lock().unwrap()[0].clone();
    assert_eq!(
        end.stages,
        Some(serde_json::json!({"faces": false, "ocr": false}))
    );
}

#[tokio::test]
async fn a_form_without_stages_sends_none_and_a_blank_one_counts_as_none() {
    for fields in [vec![], vec![("stages", None, b"  ".as_slice())]] {
        let rig = rig(&[]);
        let a = pattern(7, 700);
        let mut parts = vec![("images", Some("a.jpg"), a.as_slice())];
        parts.extend(fields);
        let (content_type, body) = form(&parts);
        let got = answer(
            &rig.app,
            multipart_request(&content_type, None, Body::from(body)),
        )
        .await;
        assert_eq!(got.status, StatusCode::OK, "{}", got.body);
        assert_eq!(rig.sink.ends.lock().unwrap()[0].stages, None);
    }
}

#[tokio::test]
async fn stages_that_are_not_a_json_object_are_a_422_and_nothing_is_handed_on() {
    for bad in [&b"[\"faces\"]"[..], b"{faces: false}", b"true"] {
        let rig = rig(&[]);
        let a = pattern(8, 700);
        let (content_type, body) = form(&[("images", Some("a.jpg"), &a), ("stages", None, bad)]);
        let got = answer(
            &rig.app,
            multipart_request(&content_type, None, Body::from(body)),
        )
        .await;
        assert_eq!(got.status, StatusCode::UNPROCESSABLE_ENTITY, "{}", got.body);
        assert_eq!(
            got.body["detail"][0]["loc"],
            serde_json::json!(["body", "stages"])
        );
        assert!(rig.sink.ends.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn stages_by_file_reaches_the_sink_as_each_files_stages_keyed_by_send_index() {
    let rig = rig(&[]);
    let (a, b, c) = (pattern(21, 700), pattern(22, 700), pattern(23, 700));
    let (content_type, body) = form(&[
        ("images", Some("a.jpg"), &a),
        ("images", Some("b.jpg"), &b),
        (
            "stages_by_file",
            None,
            br#"{"0": {"stages": {"ocr": false}}, "2": {"stages": {"faces": false}}}"#,
        ),
        ("images", Some("c.jpg"), &c),
    ]);
    let got = answer(
        &rig.app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    let end = rig.sink.ends.lock().unwrap()[0].clone();
    assert_eq!(
        end.stages_by_file,
        std::collections::BTreeMap::from([
            (0, stages_only(serde_json::json!({"ocr": false}))),
            (2, stages_only(serde_json::json!({"faces": false}))),
        ])
    );
}

fn stages_only(stages: serde_json::Value) -> FileChoice {
    FileChoice {
        stages: Some(stages),
        video: None,
    }
}

#[tokio::test]
async fn a_files_video_choice_reaches_the_sink_beside_or_instead_of_its_stages() {
    let rig = rig(&[]);
    let (a, b) = (pattern(26, 700), pattern(27, 700));
    let (content_type, body) = form(&[
        ("images", Some("a.mov"), &a),
        ("images", Some("b.jpg"), &b),
        (
            "stages_by_file",
            None,
            br#"{"0": {"video": {"preset": "full"}}, "1": {"stages": {"ocr": false}}}"#,
        ),
    ]);
    let got = answer(
        &rig.app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    let end = rig.sink.ends.lock().unwrap()[0].clone();
    assert_eq!(
        end.stages_by_file,
        std::collections::BTreeMap::from([
            (
                0,
                FileChoice {
                    stages: None,
                    video: Some(serde_json::json!({"preset": "full"})),
                }
            ),
            (1, stages_only(serde_json::json!({"ocr": false}))),
        ])
    );
}

#[tokio::test]
async fn a_form_without_stages_by_file_sends_none_and_a_blank_one_counts_as_none() {
    for fields in [vec![], vec![("stages_by_file", None, b"  ".as_slice())]] {
        let rig = rig(&[]);
        let a = pattern(24, 700);
        let mut parts = vec![("images", Some("a.jpg"), a.as_slice())];
        parts.extend(fields);
        let (content_type, body) = form(&parts);
        let got = answer(
            &rig.app,
            multipart_request(&content_type, None, Body::from(body)),
        )
        .await;
        assert_eq!(got.status, StatusCode::OK, "{}", got.body);
        assert!(rig.sink.ends.lock().unwrap()[0].stages_by_file.is_empty());
    }
}

#[tokio::test]
async fn a_bad_stages_by_file_is_a_422_and_nothing_stays_stored() {
    let bad: [&[u8]; 12] = [
        b"[]",
        b"true",
        b"{not json",
        br#"{"x": {"stages": {}}}"#,
        br#"{"01": {"stages": {}}}"#,
        br#"{"+1": {"stages": {}}}"#,
        br#"{"-1": {"stages": {}}}"#,
        br#"{"1": {"stages": {}}}"#,
        br#"{"0": []}"#,
        br#"{"0": {"stages": []}}"#,
        br#"{"0": {"video": []}}"#,
        br#"{"0": {"stages": {}, "other": {}}}"#,
    ];
    for text in bad {
        let rig = rig(&[]);
        let a = pattern(25, 700);
        let (content_type, body) = form(&[
            ("images", Some("a.jpg"), &a),
            ("stages_by_file", None, text),
        ]);
        let got = answer(
            &rig.app,
            multipart_request(&content_type, None, Body::from(body)),
        )
        .await;
        let shown = String::from_utf8_lossy(text);
        assert_eq!(
            got.status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{shown}: {}",
            got.body
        );
        let loc = &got.body["detail"][0]["loc"];
        assert_eq!(
            (&loc[0], &loc[1]),
            (
                &serde_json::json!("body"),
                &serde_json::json!("stages_by_file")
            ),
            "{shown}"
        );
        assert!(rig.sink.ends.lock().unwrap().is_empty(), "{shown}");
        assert!(landing_files(&rig.landing_root).is_empty(), "{shown}");
    }
}
