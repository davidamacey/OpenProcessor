//! What the caller was granted before the body was read ([`UploadGrant`]): the bytes left stop the
//! body as soon as the photos on the way pass them, and the files landed so far go.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use op_ingest::upload::{QUOTA_EXCEEDED_CODE, QUOTA_EXCEEDED_MESSAGE, UploadGrant, router};

use crate::common::{
    PROJECT, Rig, answer, chunked, counted, form, landing_files, multipart_request, pattern, rig,
};

fn app_with(rig: &Rig, bytes_left: Option<u64>) -> axum::Router {
    let mut forward = HeaderMap::new();
    forward.insert("cookie", HeaderValue::from_static("a=b"));
    router(Arc::clone(&rig.state))
        .layer(axum::Extension(PROJECT))
        .layer(axum::Extension(UploadGrant {
            bytes_left,
            forward,
        }))
}

fn two_photos(len: usize) -> (String, Vec<u8>) {
    let (a, b) = (pattern(1, len), pattern(2, len));
    form(&[("images", Some("a.jpg"), &a), ("images", Some("b.jpg"), &b)])
}

#[tokio::test]
async fn photos_that_pass_the_bytes_left_are_refused_413_with_the_served_words_and_nothing_stays() {
    let rig = rig(&[]);
    let app = app_with(&rig, Some(5));
    let (content_type, body) = two_photos(3);
    let got = answer(
        &app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::PAYLOAD_TOO_LARGE, "{}", got.body);
    assert_eq!(
        got.body,
        serde_json::json!({"detail": {"error": QUOTA_EXCEEDED_CODE, "message": QUOTA_EXCEEDED_MESSAGE}})
    );
    assert!(
        landing_files(&rig.landing_root).is_empty(),
        "nothing is kept"
    );
    assert!(
        rig.sink.ends.lock().unwrap().is_empty(),
        "nothing is committed"
    );
}

#[tokio::test]
async fn photos_that_add_up_to_exactly_the_bytes_left_go_through() {
    let rig = rig(&[]);
    let app = app_with(&rig, Some(6));
    let (content_type, body) = two_photos(3);
    let got = answer(
        &app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.body);
    assert_eq!(rig.sink.seen.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn no_bytes_left_given_means_no_limit_and_zero_left_refuses_every_photo() {
    let rig = rig(&[]);
    let (content_type, body) = two_photos(3);
    let free = answer(
        &app_with(&rig, None),
        multipart_request(&content_type, None, Body::from(body.clone())),
    )
    .await;
    assert_eq!(free.status, StatusCode::OK);
    let none_left = answer(
        &app_with(&rig, Some(0)),
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(none_left.status, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn a_photo_over_the_bytes_left_stops_the_body_at_the_limit_not_at_its_end() {
    let rig = rig(&[]);
    let app = app_with(&rig, Some(1_000));
    let big = pattern(3, 2_000_000);
    let (content_type, body) = form(&[("images", Some("big.jpg"), &big)]);
    let total = body.len() as u64;
    let pulled = Arc::new(AtomicU64::new(0));
    let request = multipart_request(
        &content_type,
        Some(total),
        counted(chunked(&body, 4096), &pulled),
    );
    let got = answer(&app, request).await;
    assert_eq!(got.status, StatusCode::PAYLOAD_TOO_LARGE, "{}", got.body);
    assert_eq!(got.body["detail"]["error"], QUOTA_EXCEEDED_CODE);
    let read = pulled.load(Ordering::SeqCst);
    assert!(
        read < total / 4,
        "read {read} of {total} bytes: the body was not cut"
    );
    assert!(landing_files(&rig.landing_root).is_empty());
}

#[tokio::test]
async fn the_commit_gets_the_fields_to_forward() {
    let rig = rig(&[]);
    let app = app_with(&rig, None);
    let (content_type, body) = two_photos(3);
    let got = answer(
        &app,
        multipart_request(&content_type, None, Body::from(body)),
    )
    .await;
    assert_eq!(got.status, StatusCode::OK);
    let end = rig.sink.ends.lock().unwrap()[0].clone();
    assert_eq!(end.grant.forward["cookie"], "a=b");
}
