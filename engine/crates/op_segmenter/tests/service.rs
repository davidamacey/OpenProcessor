//! The routes against a stub [`Segmenter`]: statuses, bounds, per-prompt errors, graceful shutdown.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use http_body_util::BodyExt;
use op_segment::{
    Candidate, Job, JobResult, MaskJob, MasksReply, Priority, PromptOutcome, PromptSpec, Reply,
    SegmentError, Segmenter, Status,
};
use op_segmenter::routes::{App, router};
use op_segmenter::serve::{Stopped, serve};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch};
use tower::ServiceExt;

const CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../contracts/json/segmenter_wire_cases.json"
));

type Handler = dyn Fn(Job) -> Result<Reply, SegmentError> + Send + Sync;
/// Where the test answers the job that was taken last.
type Held = Arc<Mutex<Option<oneshot::Sender<JobResult>>>>;

struct Stub {
    status: Mutex<Status>,
    handler: Box<Handler>,
    seen: Mutex<Vec<Vec<PromptSpec>>>,
    /// Set for a model that is loaded on demand: its status, as it changes.
    changes: Option<watch::Sender<Status>>,
}

impl Stub {
    fn new(
        status: Status,
        handler: impl Fn(Job) -> Result<Reply, SegmentError> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(status),
            handler: Box::new(handler),
            seen: Mutex::default(),
            changes: None,
        })
    }

    /// A model loaded on demand that starts in `status`; its jobs are answered by the test.
    fn on_demand(status: Status) -> (Arc<Self>, Held) {
        let held = Held::default();
        let keeps = Arc::clone(&held);
        let mut stub = Self::new(status.clone(), move |_| {
            let (tx, rx) = oneshot::channel();
            *keeps.lock().unwrap() = Some(tx);
            Ok(rx)
        });
        if let Some(stub) = Arc::get_mut(&mut stub) {
            stub.changes = Some(watch::Sender::new(status));
        }
        (stub, held)
    }

    /// The status the model is in from now on.
    fn becomes(&self, status: Status) {
        *self.status.lock().unwrap() = status.clone();
        if let Some(changes) = &self.changes {
            changes.send_replace(status);
        }
    }

    /// A stub that answers every prompt with one candidate scored by its position.
    fn answering() -> Arc<Self> {
        Self::new(Status::Ready, |job| Ok(ready(Ok(echo(&job)))))
    }
}

impl Segmenter for Stub {
    fn status(&self) -> Status {
        self.status.lock().unwrap().clone()
    }

    fn on_demand(&self) -> bool {
        self.changes.is_some()
    }

    fn changes(&self) -> watch::Receiver<Status> {
        match &self.changes {
            Some(changes) => changes.subscribe(),
            None => watch::channel(self.status()).1,
        }
    }

    fn device(&self) -> String {
        "cuda:0".into()
    }

    fn busy(&self) -> bool {
        false
    }

    fn submit(&self, job: Job) -> Result<Reply, SegmentError> {
        self.seen.lock().unwrap().push(job.prompts.clone());
        (self.handler)(job)
    }

    fn submit_masks(&self, _job: MaskJob, _: Priority) -> Result<MasksReply, SegmentError> {
        unreachable!("the HTTP routes ask for no mask job")
    }
}

fn candidate(score: f32) -> Candidate {
    Candidate {
        bbox_norm: [0.1, 0.2, 0.5, 0.6],
        score,
        mask_iou: 0.9,
        mask_polygon: Some(vec![[0.1, 0.2], [0.5, 0.2], [0.5, 0.6]]),
    }
}

fn echo(job: &Job) -> Vec<PromptOutcome> {
    job.prompts
        .iter()
        .enumerate()
        .map(|(i, _)| -> PromptOutcome { Ok(vec![candidate(0.9 - i as f32 / 100.0)]) })
        .collect()
}

fn ready(result: JobResult) -> Reply {
    let (tx, rx) = oneshot::channel();
    tx.send(result).unwrap();
    rx
}

fn image_b64(format: image::ImageFormat) -> String {
    let mut bytes = Cursor::new(Vec::new());
    image::RgbImage::from_fn(8, 6, |x, y| {
        image::Rgb([(x * 30) as u8, (y * 40) as u8, 90])
    })
    .write_to(&mut bytes, format)
    .unwrap();
    base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
}

async fn call(
    app: Router,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Option<String>, Value) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let retry = response
        .headers()
        .get(header::RETRY_AFTER)
        .map(|v| v.to_str().unwrap().to_owned());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        retry,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn segment_body() -> Value {
    json!({"crop_jpeg_b64": image_b64(image::ImageFormat::Jpeg), "text_prompt": "a car"})
}

#[tokio::test]
async fn health_has_exactly_the_documented_keys() {
    let cases: Value = serde_json::from_str(CASES).unwrap();
    let mut keys: Vec<String> = cases["health_keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap().to_owned())
        .collect();
    keys.sort();
    let (status, _, body) = call(router(App::new(Stub::answering())), "GET", "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    let mut got: Vec<String> = body.as_object().unwrap().keys().cloned().collect();
    got.sort();
    assert_eq!(got, keys);
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["loaded"], true);
    assert_eq!(body["reason"], Value::Null);
    assert_eq!(body["model"], "sam3");
    assert_eq!(body["device"], "cuda:0");
    assert_eq!(body["instances"], 1);
    assert_eq!(body["max_candidates"], cases["limits"]["max_candidates"]);
    assert_eq!(
        body["default_min_score"],
        cases["limits"]["default_min_score"]
    );
}

#[tokio::test]
async fn an_unready_service_answers_503_with_its_reason() {
    let unready = |status| Stub::new(status, |_| unreachable!("an unready service takes no job"));
    for (status, reason, health) in [
        (Status::Loading, "model still loading", "loading"),
        (
            Status::NotReady("no weights in /models/sam3".into()),
            "no weights in /models/sam3",
            "not_ready",
        ),
    ] {
        let stub = unready(status);
        let app = || router(App::new(stub.clone()));
        let (code, _, body) = call(app(), "POST", "/segment", Some(segment_body())).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["detail"], reason);
        let prompts = json!({"crop_jpeg_b64": image_b64(image::ImageFormat::Png), "prompts": [{"text_prompt": "x"}]});
        let (code, _, body) = call(app(), "POST", "/segment/prompts", Some(prompts)).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["detail"], reason);
        let (code, _, body) = call(app(), "GET", "/health", None).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["status"], health);
        assert_eq!(body["loaded"], false);
        assert_eq!(body["instances"], 0);
        assert_eq!(
            body["reason"],
            if health == "loading" {
                Value::Null
            } else {
                json!(reason)
            }
        );
    }
}

#[tokio::test]
async fn a_full_queue_answers_503_with_retry_after() {
    let stub = Stub::new(Status::Ready, |_| Err(SegmentError::QueueFull));
    let (code, retry, body) = call(
        router(App::new(stub)),
        "POST",
        "/segment",
        Some(segment_body()),
    )
    .await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(retry.as_deref(), Some("1"));
    assert_eq!(body["detail"], "the segmentation queue is full");
}

#[tokio::test]
async fn too_many_requests_in_flight_answer_503_before_decoding() {
    let stub = Stub::new(Status::Ready, |_| {
        let (tx, rx) = oneshot::channel::<JobResult>();
        std::mem::forget(tx);
        Ok(rx)
    });
    let app = router(App::with_bounds(stub.clone(), 1, Duration::from_secs(30)));
    let first = tokio::spawn(call(app.clone(), "POST", "/segment", Some(segment_body())));
    for _ in 0..200 {
        if !stub.seen.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (code, retry, _) = call(
        app,
        "POST",
        "/segment",
        Some(json!({"crop_jpeg_b64": "not an image", "text_prompt": "x"})),
    )
    .await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(retry.as_deref(), Some("1"));
    first.abort();
}

#[tokio::test]
async fn a_job_that_never_answers_times_out_with_504() {
    let stub = Stub::new(Status::Ready, |_| {
        let (tx, rx) = oneshot::channel::<JobResult>();
        std::mem::forget(tx);
        Ok(rx)
    });
    let app = router(App::with_bounds(stub, 4, Duration::from_millis(50)));
    let (code, _, body) = call(app, "POST", "/segment", Some(segment_body())).await;
    assert_eq!(code, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(body["detail"], "segmentation timed out");
}

#[tokio::test]
async fn segment_passes_the_defaults_and_answers_todays_body() {
    let stub = Stub::answering();
    let mut body = segment_body();
    body["return_masks"] = json!(true);
    let (code, _, answer) = call(
        router(App::new(stub.clone())),
        "POST",
        "/segment",
        Some(body),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(answer["prompt"], "a car");
    assert_eq!(answer["crop_size"], json!([8, 6]));
    assert!(answer["elapsed_ms"].as_f64().unwrap() >= 0.0);
    let first = &answer["candidates"][0];
    assert_eq!(first["bbox_norm"], json!([0.1, 0.2, 0.5, 0.6]));
    assert!(first["mask_iou"].is_number() && first["mask_polygon"].is_array());
    let seen = stub.seen.lock().unwrap();
    assert_eq!(seen[0], vec![PromptSpec::new("a car")]);
    assert_eq!(seen[0][0].max_candidates, 4);
    assert_eq!(seen[0][0].min_score, 0.5);
}

#[tokio::test]
async fn the_caps_and_ranges_of_a_segment_request_are_enforced() {
    let cases: Value = serde_json::from_str(CASES).unwrap();
    let cap = cases["limits"]["max_candidates"].as_i64().unwrap();
    let app = || router(App::new(Stub::answering()));
    for (edit, ok) in [
        (json!({"max_candidates": cap}), true),
        (json!({"max_candidates": cap + 1}), false),
        (json!({"max_candidates": 0}), false),
        (json!({"max_candidates": -3}), false),
        (json!({"min_score": 0.4}), true),
        (json!({"min_score": 1.0}), true),
        (json!({"min_score": 1.5}), false),
        (json!({"min_score": -0.1}), false),
        (json!({"text_prompt": ""}), false),
        (json!({"text_prompt": "x".repeat(513)}), false),
    ] {
        let mut body = segment_body();
        for (k, v) in edit.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (code, _, answer) = call(app(), "POST", "/segment", Some(body)).await;
        let expected = if ok {
            StatusCode::OK
        } else {
            StatusCode::UNPROCESSABLE_ENTITY
        };
        assert_eq!(code, expected, "{edit}: {answer}");
    }
}

#[tokio::test]
async fn a_body_that_is_not_the_request_is_422_and_a_bad_image_is_400() {
    let app = || router(App::new(Stub::answering()));
    for body in [
        json!({"text_prompt": "x"}),
        json!([1, 2]),
        json!({"crop_jpeg_b64": 5, "text_prompt": "x"}),
    ] {
        let (code, _, answer) = call(app(), "POST", "/segment", Some(body)).await;
        assert_eq!(code, StatusCode::UNPROCESSABLE_ENTITY, "{answer}");
    }
    for encoded in [
        "!!!not base64!!!".to_owned(),
        base64::engine::general_purpose::STANDARD.encode(b"not an image"),
    ] {
        let (code, _, answer) = call(
            app(),
            "POST",
            "/segment",
            Some(json!({"crop_jpeg_b64": encoded, "text_prompt": "x"})),
        )
        .await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{answer}");
    }
    let prefixed = format!(
        "data:image/png;base64,{}",
        image_b64(image::ImageFormat::Png)
    );
    let (code, ..) = call(
        app(),
        "POST",
        "/segment",
        Some(json!({"crop_jpeg_b64": prefixed, "text_prompt": "x"})),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
}

fn prompts_body(prompts: Value) -> Value {
    json!({"crop_jpeg_b64": image_b64(image::ImageFormat::Jpeg), "prompts": prompts})
}

#[tokio::test]
async fn more_than_32_prompts_and_none_are_refused() {
    let cases: Value = serde_json::from_str(CASES).unwrap();
    let max = cases["limits"]["max_prompts"].as_u64().unwrap() as usize;
    let stub = Stub::answering();
    let many = |n: usize| {
        prompts_body(json!(
            (0..n)
                .map(|i| json!({"text_prompt": format!("p{i}")}))
                .collect::<Vec<_>>()
        ))
    };
    let (code, _, _) = call(
        router(App::new(stub.clone())),
        "POST",
        "/segment/prompts",
        Some(many(max + 1)),
    )
    .await;
    assert_eq!(code, StatusCode::UNPROCESSABLE_ENTITY);
    let (code, _, _) = call(
        router(App::new(stub.clone())),
        "POST",
        "/segment/prompts",
        Some(many(0)),
    )
    .await;
    assert_eq!(code, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        stub.seen.lock().unwrap().is_empty(),
        "a refused request reaches no model"
    );
    let (code, _, answer) = call(
        router(App::new(stub)),
        "POST",
        "/segment/prompts",
        Some(many(max)),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(answer["results"].as_array().unwrap().len(), max);
}

#[tokio::test]
async fn a_bad_prompt_fails_in_place_and_the_others_run() {
    let stub = Stub::answering();
    let body = prompts_body(json!([
        {"text_prompt": "first"},
        {"text_prompt": ""},
        {"text_prompt": "third", "max_candidates": 500},
        {"text_prompt": "fourth", "max_candidates": 2, "min_score": 0.7},
    ]));
    let (code, _, answer) = call(
        router(App::new(stub.clone())),
        "POST",
        "/segment/prompts",
        Some(body),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    let results = answer["results"].as_array().unwrap();
    assert_eq!(results.len(), 4);
    assert_eq!(
        results
            .iter()
            .map(|r| r["prompt"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["first", "", "third", "fourth"]
    );
    assert_eq!(results[0]["error"], Value::Null);
    assert_eq!(results[0]["candidates"].as_array().unwrap().len(), 1);
    assert!(results[1]["error"].as_str().unwrap().contains("empty"));
    assert_eq!(results[1]["candidates"], json!([]));
    assert!(
        results[2]["error"]
            .as_str()
            .unwrap()
            .contains("max_candidates")
    );
    assert_eq!(results[3]["error"], Value::Null);
    assert_eq!(answer["crop_size"], json!([8, 6]));
    let seen = stub.seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "one job, so the image is encoded once");
    assert_eq!(
        seen[0].iter().map(|p| p.text.as_str()).collect::<Vec<_>>(),
        ["first", "fourth"]
    );
    assert_eq!((seen[0][1].max_candidates, seen[0][1].min_score), (2, 0.7));
}

#[tokio::test]
async fn a_prompt_the_model_fails_on_carries_its_error_in_its_slot() {
    let stub = Stub::new(Status::Ready, |_| {
        Ok(ready(Ok(vec![
            Err(SegmentError::Model("out of memory".into())),
            Ok(vec![candidate(0.8)]),
        ])))
    });
    let body = prompts_body(json!([{"text_prompt": "a"}, {"text_prompt": "b"}]));
    let (code, _, answer) = call(
        router(App::new(stub)),
        "POST",
        "/segment/prompts",
        Some(body),
    )
    .await;
    assert_eq!(code, StatusCode::OK);
    assert!(
        answer["results"][0]["error"]
            .as_str()
            .unwrap()
            .contains("out of memory")
    );
    assert_eq!(answer["results"][1]["error"], Value::Null);
}

/// An answer as the wire has it: the status, `content-type`, `retry-after` and the body, with the time
/// taken written as 0.
async fn raw(app: Router, method: &str, path: &str, body: String) -> Value {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let header = |name| {
        let value = response.headers().get(name)?;
        Some(value.to_str().unwrap().to_owned())
    };
    let (content_type, retry_after) = (header(header::CONTENT_TYPE), header(header::RETRY_AFTER));
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let mut text = String::from_utf8(bytes.to_vec()).unwrap();
    if let Some((before, rest)) = text.split_once("\"elapsed_ms\":") {
        let after = rest.trim_start_matches(|c: char| c.is_ascii_digit() || ".e-".contains(c));
        text = format!("{before}\"elapsed_ms\":0{after}");
    }
    json!({"status": status, "content_type": content_type, "retry_after": retry_after, "body": text})
}

/// The model's own error, with a piece of the prompt in it.
const MODEL_ERROR: &str = "token \"zebracorn</w>\" not in vocab";

#[tokio::test]
async fn the_http_answers_are_byte_equal_to_their_fixture() {
    let echoing = || Stub::answering();
    let failing = |error: fn() -> SegmentError| {
        Stub::new(Status::Ready, move |_| match error() {
            SegmentError::QueueFull => Err(SegmentError::QueueFull),
            other => Ok(ready(Err(other))),
        })
    };
    let with_status = |status| Stub::new(status, |_| unreachable!("an unready service"));
    let body = |edit: Value| {
        let mut body = segment_body();
        for (k, v) in edit.as_object().unwrap() {
            body[k] = v.clone();
        }
        body.to_string()
    };
    let one = || body(json!({}));
    let never = Stub::new(Status::Ready, |_| {
        let (tx, rx) = oneshot::channel::<JobResult>();
        std::mem::forget(tx);
        Ok(rx)
    });
    let mixed = Stub::new(Status::Ready, |_| {
        let mut without = candidate(0.625);
        without.mask_polygon = None;
        Ok(ready(Ok(vec![
            Err(SegmentError::Model(MODEL_ERROR.into())),
            Ok(vec![candidate(0.75), without]),
        ])))
    });
    let prompts = prompts_body(json!([
        {"text_prompt": "zebracorn"}, {"text_prompt": ""}, {"text_prompt": "a car", "max_candidates": 2},
    ]));
    let health = |stub| (App::new(stub), "GET", "/health", String::new());
    let segment = |stub, body| (App::new(stub), "POST", "/segment", body);
    let calls = [
        ("health", health(echoing())),
        ("health loading", health(with_status(Status::Loading))),
        (
            "health not ready",
            health(with_status(Status::NotReady(
                "no weights in /models/sam3".into(),
            ))),
        ),
        (
            "one prompt",
            segment(echoing(), body(json!({"return_masks": true}))),
        ),
        (
            "several prompts",
            (
                App::new(mixed),
                "POST",
                "/segment/prompts",
                prompts.to_string(),
            ),
        ),
        ("not the request", segment(echoing(), "[1, 2]".into())),
        (
            "number out of range",
            segment(echoing(), body(json!({"max_candidates": 0}))),
        ),
        (
            "not an image",
            segment(
                echoing(),
                body(json!({"crop_jpeg_b64": "bm90IGFuIGltYWdl"})),
            ),
        ),
        ("loading", segment(with_status(Status::Loading), one())),
        (
            "queue full",
            segment(failing(|| SegmentError::QueueFull), one()),
        ),
        (
            "model failed",
            segment(failing(|| SegmentError::Model(MODEL_ERROR.into())), one()),
        ),
        (
            "timed out",
            (
                App::with_bounds(never, 1, Duration::from_millis(20)),
                "POST",
                "/segment",
                one(),
            ),
        ),
    ];
    let expected: Value = serde_json::from_str(include_str!("fixtures/http_answers.json")).unwrap();
    let mut got = serde_json::Map::new();
    for (name, (app, method, path, body)) in calls {
        got.insert(name.into(), raw(router(app), method, path, body).await);
    }
    let got = Value::Object(got);
    assert_eq!(got, expected, "{got:#}");
}

async fn http(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    answer
}

#[tokio::test]
async fn shutdown_lets_the_request_in_flight_finish() {
    let (answer_tx, answer_rx) = std::sync::mpsc::channel::<oneshot::Sender<JobResult>>();
    let answer_tx = Mutex::new(answer_tx);
    let stub = Stub::new(Status::Ready, move |_| {
        let (tx, rx) = oneshot::channel();
        answer_tx.lock().unwrap().send(tx).unwrap();
        Ok(rx)
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let server = tokio::spawn(serve(
        listener,
        router(App::new(stub)),
        async move {
            let _ = stop_rx.await;
        },
        Duration::from_secs(20),
    ));
    let request =
        tokio::spawn(async move { http(addr, "/segment", &segment_body().to_string()).await });
    let pending = tokio::task::spawn_blocking(move || {
        answer_rx.recv_timeout(Duration::from_secs(20)).unwrap()
    })
    .await
    .unwrap();
    stop_tx.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !server.is_finished(),
        "the server waits for the request in flight"
    );
    pending.send(Ok(vec![Ok(vec![candidate(0.8)])])).unwrap();
    let answer = request.await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    assert!(answer.contains("\"candidates\""));
    assert_eq!(server.await.unwrap().unwrap(), Stopped::Drained);
}

#[tokio::test]
async fn shutdown_gives_up_on_a_request_that_outlasts_the_grace() {
    let stub = Stub::new(Status::Ready, |_| {
        let (tx, rx) = oneshot::channel::<JobResult>();
        std::mem::forget(tx);
        Ok(rx)
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let server = tokio::spawn(serve(
        listener,
        router(App::new(stub)),
        async move {
            let _ = stop_rx.await;
        },
        Duration::from_millis(200),
    ));
    let _stuck =
        tokio::spawn(async move { http(addr, "/segment", &segment_body().to_string()).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    stop_tx.send(()).unwrap();
    let ended = tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap();
    assert_eq!(ended.unwrap().unwrap(), Stopped::GraceExpired);
}

const WAITING: &str = "The segmenter is waiting for memory on the graphics card.";

#[tokio::test]
async fn a_model_loaded_on_demand_says_its_state_and_takes_jobs_before_it_is_loaded() {
    for (status, said) in [
        (Status::Idle, "idle"),
        (Status::WaitingForMemory, "waiting_for_memory"),
        (Status::Loading, "loading"),
    ] {
        let (stub, _held) = Stub::on_demand(status);
        let (code, _, body) = call(router(App::new(stub.clone())), "GET", "/health", None).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(
            (&body["status"], &body["loaded"], &body["on_demand"]),
            (&json!(said), &json!(false), &json!(true))
        );
        assert_eq!(body["reason"], Value::Null);
    }
}

/// Run one request on the on-demand `stub`, then do as `then` says.
async fn asked_of(
    stub: &Arc<Stub>,
    then: impl Future<Output = ()>,
) -> (StatusCode, Option<String>, Value) {
    let app = router(App::new(stub.clone()));
    let request = call(app, "POST", "/segment", Some(segment_body()));
    tokio::join!(request, then).0
}

#[tokio::test(start_paused = true)]
async fn a_request_waits_twenty_seconds_for_a_load_and_is_told_to_come_again() {
    let (stub, _held) = Stub::on_demand(Status::Idle);
    let started = tokio::time::Instant::now();
    let (code, retry, body) = asked_of(&stub, async {}).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(retry.as_deref(), Some("5"));
    assert_eq!(body["detail"], "the model is still loading");
    assert_eq!(started.elapsed().as_secs(), 20);
}

#[tokio::test(start_paused = true)]
async fn a_load_that_ends_in_time_is_not_the_bound_of_the_segmentation() {
    let (stub, held) = Stub::on_demand(Status::Idle);
    let (code, _, body) = asked_of(&stub, async {
        tokio::time::sleep(Duration::from_secs(19)).await;
        stub.becomes(Status::Ready);
        tokio::time::sleep(Duration::from_secs(60)).await;
        let reply = held.lock().unwrap().take().unwrap();
        reply.send(Ok(vec![Ok(vec![candidate(0.9)])])).unwrap();
    })
    .await;
    assert_eq!(code, StatusCode::OK, "{body}");
}

#[tokio::test(start_paused = true)]
async fn a_load_refused_for_memory_is_busy_and_not_an_outage() {
    let (stub, held) = Stub::on_demand(Status::Idle);
    let (code, retry, body) = asked_of(&stub, async {
        tokio::time::sleep(Duration::from_secs(1)).await;
        stub.becomes(Status::WaitingForMemory);
        let reply = held.lock().unwrap().take().unwrap();
        reply.send(Err(SegmentError::WaitingForMemory)).unwrap();
    })
    .await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(retry.as_deref(), Some("5"));
    assert_eq!(body["detail"], WAITING);
}
