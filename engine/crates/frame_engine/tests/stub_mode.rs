//! The stub's mode file (`--stub-mode-file`), as the live harness drives it: one word, read at
//! every probe and every photo. The statuses are those the harness's former Python engine gave:
//! `UNAVAILABLE` for `unavailable`, `RESOURCE_EXHAUSTED` for `overloaded`.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::{BufMut, Bytes, BytesMut};
use frame_engine::admission::RequestClock;
use frame_engine::front::door::Door;
use frame_engine::front::door::metrics::DoorMetrics;
use frame_engine::front::{Front, FrontConfig, Keepalive, Ports, ServeConfig, serve};
use frame_engine::metrics::Metrics;
use frame_engine::pipeline::{ImageInput, Photo, Pipeline, RequestState, Tensor};
use frame_engine::proto::{ModelInferRequest, model_infer_request::InferInputTensor};
use frame_engine::stub::StubPipeline;
use frame_engine::wire::bytes_tensor::pack;
use frame_engine::wire::parse_plan;
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper::client::conn::http2;
use hyper::rt::Executor;
use hyper_util::rt::{TokioExecutor, TokioIo};
use prost::Message;
use tokio::net::{TcpListener, TcpStream};

const PLAN: &str = r#"{"version": 1, "branches": ["detect"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}}"#;
const BOUND: Duration = Duration::from_secs(10);

fn stub_with(mode_file: &Path) -> StubPipeline {
    StubPipeline::new(None).with_mode_file(mode_file.to_path_buf())
}

fn photo(image: &[u8]) -> Photo {
    let clock = RequestClock::start(Instant::now(), 30.0);
    Photo {
        image: ImageInput::Bytes(Bytes::copy_from_slice(image)),
        plan: parse_plan(PLAN.as_bytes(), false, false).expect("plan"),
        boxes: None,
        derived: None,
        request: Arc::new(RequestState::new(clock)),
    }
}

/// The gRPC status code and message of one `ModelInfer` call of a plain photo to a front over
/// the stub steered by `mode_file`.
async fn infer_status(mode_file: &Path) -> (String, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let config = FrontConfig {
        max_in_flight: 4,
        request_deadline_seconds: 30.0,
    };
    let (front, handle) = Front::new(Arc::new(stub_with(mode_file)), Metrics::new(), config);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let serve_config = ServeConfig {
        max_message_mib: 64,
        drain: Duration::from_secs(2),
        keepalive: Keepalive::default(),
    };
    let door = Door::open(None, &DoorMetrics::default()).expect("no file to read");
    let server = tokio::spawn(async move {
        serve(
            Ports::inner(listener),
            &door,
            front,
            handle,
            serve_config,
            async {
                let _ = stopped.await;
            },
        )
        .await
        .expect("served");
    });
    let io = TokioIo::new(TcpStream::connect(addr).await.expect("connect"));
    let (mut sender, connection) = http2::Builder::new(TokioExecutor::new())
        .handshake(io)
        .await
        .expect("handshake");
    TokioExecutor::new().execute(async move {
        let _ = connection.await;
    });
    let mut message = ModelInferRequest {
        model_name: "frame_engine".into(),
        ..Default::default()
    };
    for (name, value) in [("image", b"x".as_slice()), ("plan", PLAN.as_bytes())] {
        message.inputs.push(InferInputTensor {
            name: name.into(),
            datatype: "BYTES".into(),
            shape: vec![1],
            ..Default::default()
        });
        message.raw_input_contents.push(pack(&[value]));
    }
    let encoded = message.encode_to_vec();
    let mut body = BytesMut::with_capacity(5 + encoded.len());
    body.put_u8(0);
    body.put_u32(u32::try_from(encoded.len()).expect("small"));
    body.put_slice(&encoded);
    let request = Request::post("http://engine/inference.GRPCInferenceService/ModelInfer")
        .header("content-type", "application/grpc")
        .header("te", "trailers")
        .body(Full::new(body.freeze()))
        .expect("request");
    let response = tokio::time::timeout(BOUND, sender.send_request(request))
        .await
        .expect("answered in time")
        .expect("a response");
    let (parts, body) = response.into_parts();
    let collected = tokio::time::timeout(BOUND, body.collect())
        .await
        .expect("body in time")
        .expect("the body ends");
    let from = |headers: &http::HeaderMap, name: &str| {
        headers
            .get(name)
            .map(|v| v.to_str().expect("text").to_owned())
    };
    let status = from(&parts.headers, "grpc-status")
        .or_else(|| collected.trailers().and_then(|t| from(t, "grpc-status")))
        .expect("a grpc status");
    let text = from(&parts.headers, "grpc-message").unwrap_or_default();
    stop.send(()).expect("stop");
    tokio::time::timeout(BOUND, server)
        .await
        .expect("drained in time")
        .expect("joined");
    (status, text)
}

#[tokio::test]
async fn not_ready_in_the_file_is_seen_at_once_and_so_is_its_removal() {
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("mode");
    let stub = stub_with(&file);
    assert!(stub.ready(), "no file is normal");
    std::fs::write(&file, "not_ready\n").expect("write");
    assert!(!stub.ready(), "no health tick is needed");
    std::fs::write(&file, "").expect("empty");
    assert!(stub.ready(), "an empty file is normal");
    std::fs::write(&file, "not_ready").expect("write");
    assert!(!stub.ready());
    std::fs::remove_file(&file).expect("remove");
    assert!(stub.ready(), "removing the file makes it ready at once");
}

#[tokio::test]
async fn a_photo_is_answered_while_the_mode_is_not_ready_or_normal() {
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("mode");
    let stub = stub_with(&file);
    for word in ["", "not_ready"] {
        std::fs::write(&file, word).expect("write");
        let answer = stub.process(photo(b"x")).await.expect("answered");
        assert_eq!(answer.status, "ok", "{word:?}");
    }
}

#[tokio::test]
async fn unavailable_is_unavailable_and_overloaded_is_resource_exhausted() {
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("mode");
    // gRPC codes: UNAVAILABLE 14, RESOURCE_EXHAUSTED 8
    for (word, code) in [("unavailable", "14"), ("overloaded", "8"), ("", "0")] {
        std::fs::write(&file, word).expect("write");
        let (status, _) = infer_status(&file).await;
        assert_eq!(status, code, "mode {word:?}");
    }
}

#[tokio::test]
async fn a_word_nobody_knows_fails_the_photo_and_names_the_word() {
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("mode");
    std::fs::write(&file, "sluggish").expect("write");
    let (status, text) = infer_status(&file).await;
    assert_eq!(status, "13", "INTERNAL");
    assert!(text.contains("sluggish"), "{text}");
    let stub = stub_with(&file);
    assert!(stub.ready(), "only not_ready makes the probe say no");
}

#[tokio::test]
async fn a_plain_photo_has_non_zero_blur_sums() {
    let stub = StubPipeline::new(None);
    let answer = stub.process(photo(b"x")).await.expect("answered");
    let Some((_, Tensor::Int64 { data, .. })) =
        answer.outputs.iter().find(|(n, _)| n == "blur_sums")
    else {
        panic!("blur_sums is answered for a plan with detect");
    };
    assert!(!data.is_empty());
    assert!(data.iter().any(|v| *v != 0), "{data:?}");
}
