//! The gRPC service over a real connection and the real model thread, with a stub in place of SAM 3.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use std::io::{Cursor, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use axum::body::Body;
use axum::http;
use base64::Engine as _;
use op_segment::{
    Detection, Engine, Job, JobResult, Kept, LOW_RES_SIDE, MAX_CANDIDATES, MAX_JOB_PROMPTS,
    MAX_POINTS, MAX_RUNS_PER_JOB, MaskJob, MasksReply as PendingMasks, MasksResult, PointPrompt,
    Priority as QueuePriority, Reply, RgbImage, SQUARE_SIDE, SegmentError, SegmentModel, Segmenter,
    SquareModel, Status, TrackedMask, run_masks,
};
use op_segment_proto::v1::prompt::Kind;
use op_segment_proto::v1::prompt_answer::Outcome;
use op_segment_proto::v1::prompt_error::Reason;
use op_segment_proto::v1::segmenter_client::SegmenterClient;
use op_segment_proto::v1::{
    Bounds, Candidate, Candidates, MaskRuns, MasksReply, MasksRequest, Point, Priority, Prompt,
    PromptAnswer, Residency, Shape, StateReply, StateRequest, Words,
};
use op_segment_proto::{MAX_REPLY_BYTES, MAX_REQUEST_BYTES};
use op_segmenter::grpc::MaskService;
use op_segmenter::routes::{App, router};
use op_segmenter::serve::{Stopped, serve_grpc};
use prost::Message;
use tokio::net::TcpListener;
use tokio::sync::{Notify, Semaphore, oneshot};
use tokio::task::JoinHandle;
use tonic::Code;
use tonic::transport::{Channel, Endpoint};
use tower::ServiceExt;

/// The stub's masks are strips: strip `k` is the `k`th eighth of the picture, from its left edge.
const STRIPS: usize = 8;
/// What the stub's model cannot read, and says so.
const SECRET_WORD: &str = "zebracorn";
const PATIENCE: Duration = Duration::from_secs(20);

/// Every other three rows of the square, or one strip.
fn mask(strip: Option<usize>) -> Vec<u8> {
    let width = SQUARE_SIDE / STRIPS;
    if let Some(strip) = strip {
        let row: Vec<u8> = (0..SQUARE_SIDE)
            .map(|x| u8::from(x / width == strip))
            .collect();
        return row.repeat(SQUARE_SIDE);
    }
    let rows = |value| vec![value; 3 * SQUARE_SIDE];
    [rows(1_u8), rows(0)].concat().repeat(SQUARE_SIDE / 6)
}

/// Reads "strip 3" as the third strip and "stripes" as the stripes. A click is in the strip it asks for;
/// one in the lower half asks for the stripes, and one on the last row for a failure. It counts the
/// pictures it encodes.
#[derive(Clone, Default)]
struct Strips(Arc<AtomicUsize>);

impl SquareModel for Strips {
    type Embedding = ();
    type Masks = Vec<u8>;

    fn encode(&self, square: &RgbImage) -> Result<(), String> {
        assert_eq!((square.width(), square.height()), (1008, 1008));
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn detect(&self, (): &(), text: &str) -> Result<(Vec<Detection>, Vec<u8>), String> {
        let strip = match text.strip_prefix("strip ") {
            Some(number) => Some(number.parse::<usize>().unwrap()),
            None if text == "stripes" => None,
            None => return Err(format!("token \"{text}</w>\" not in vocab")),
        };
        let (left, width) = strip.map_or((0, SQUARE_SIDE), |k| (k * 126, 126));
        let instance = Detection {
            score: 0.75,
            bbox: [left, 0, left + width, SQUARE_SIDE].map(|v| v as f32),
            query: 0,
        };
        Ok((vec![instance], mask(strip)))
    }

    fn click(&self, (): &(), objects: &[&[PointPrompt]]) -> Result<(Vec<f32>, Vec<u8>), String> {
        let mut masks = Vec::new();
        for object in objects {
            let (x, y) = (object[0].x(), object[0].y());
            if y > 1007.0 {
                return Err(format!("point ({x}, {y}) has a non-finite coordinate"));
            }
            masks.extend(mask((y < 504.0).then_some(x as usize / 126)));
        }
        Ok((vec![0.5; objects.len()], masks))
    }

    fn click_unfilled(
        &self,
        _: &RgbImage,
        objects: &[Vec<PointPrompt>],
    ) -> Result<Vec<TrackedMask>, String> {
        let objects: Vec<&[PointPrompt]> = objects.iter().map(|o| &o[..]).collect();
        let (overlaps, masks) = self.click(&(), &objects)?;
        let of_each = overlaps.iter().zip(masks.chunks(SQUARE_SIDE * SQUARE_SIDE));
        let tracked = |(&overlap, mask): (&f32, &[u8])| {
            let cell = |v: usize| ((2 * v + 1) * SQUARE_SIDE) / (2 * LOW_RES_SIDE);
            let low_res = (0..LOW_RES_SIDE * LOW_RES_SIDE).map(|i| {
                let (x, y) = (cell(i % LOW_RES_SIDE), cell(i / LOW_RES_SIDE));
                f32::from(mask[y * SQUARE_SIDE + x]) - 0.5
            });
            TrackedMask {
                present: true,
                overlap,
                low_res: low_res.collect(),
                mask: mask.to_vec(),
            }
        };
        Ok(of_each.map(tracked).collect())
    }
}

/// Says when a job starts and waits for a token before it runs it; without a gate it just runs. A job of
/// the HTTP routes is said to hold 0 prompts.
struct Stub {
    strips: Strips,
    kept: Kept<()>,
    gate: Option<(mpsc::Sender<usize>, mpsc::Receiver<()>)>,
}

impl Stub {
    fn enter(&self, prompts: usize) {
        if let Some((started, go)) = &self.gate {
            let _ = started.send(prompts);
            go.recv_timeout(PATIENCE).unwrap();
        }
    }
}

impl Engine for Stub {
    fn run(&mut self, job: Job) -> JobResult {
        self.enter(0);
        let text = &job.prompts[0].text;
        Err(SegmentError::Model(format!(
            "token \"{text}</w>\" not in vocab"
        )))
    }

    fn masks(&mut self, job: MaskJob) -> MasksResult {
        self.enter(job.prompts.len());
        run_masks(&self.strips, &mut self.kept, job)
    }
}

async fn model(
    queue: usize,
    gate: Option<(mpsc::Sender<usize>, mpsc::Receiver<()>)>,
) -> Arc<SegmentModel> {
    started(queue, Strips::default(), gate).await
}

async fn started(
    queue: usize,
    strips: Strips,
    gate: Option<(mpsc::Sender<usize>, mpsc::Receiver<()>)>,
) -> Arc<SegmentModel> {
    let kept = Kept::default();
    let model =
        SegmentModel::start("cuda:0", queue, move || Ok(Stub { strips, kept, gate })).unwrap();
    for _ in 0..2000 {
        if model.status() == Status::Ready {
            return Arc::new(model);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("the model never became ready: {:?}", model.status());
}

/// The service on a port of this machine.
struct Host {
    client: SegmenterClient<Channel>,
    stop: oneshot::Sender<()>,
    server: JoinHandle<Result<Stopped, tonic::transport::Error>>,
}

async fn host(segmenter: Arc<dyn Segmenter>) -> Host {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let server = tokio::spawn(serve_grpc(
        listener,
        MaskService::server(segmenter),
        async move {
            let _ = stopped.await;
        },
        PATIENCE,
    ));
    let endpoint = Endpoint::from_shared(format!("http://{addr}")).unwrap();
    let client = SegmenterClient::new(endpoint.connect().await.unwrap())
        .max_decoding_message_size(MAX_REPLY_BYTES);
    Host {
        client,
        stop,
        server,
    }
}

fn words(text: &str) -> Prompt {
    Prompt {
        kind: Some(Kind::Words(Words {
            text: text.into(),
            max_candidates: 4,
            score_min: 0.5,
        })),
    }
}

fn click(x: f32, y: f32) -> Prompt {
    Prompt {
        kind: Some(Kind::Shape(Shape {
            include: vec![Point { x, y }],
            exclude: vec![],
        })),
    }
}

/// A click on strip `k`.
fn on_strip(k: u8) -> Prompt {
    click((f32::from(k) + 0.5) / 8.0, 0.25)
}

fn request(prompts: Vec<Prompt>, (width, height): (u32, u32)) -> MasksRequest {
    MasksRequest {
        square: vec![0; SQUARE_SIDE * SQUARE_SIDE * 3],
        display_width_px: width,
        display_height_px: height,
        prompts,
        want_runs: true,
        want_outlines: false,
        priority: Priority::First.into(),
    }
}

/// The same from a bulk caller.
fn bulk(prompts: Vec<Prompt>) -> MasksRequest {
    MasksRequest {
        priority: Priority::Second.into(),
        ..request(prompts, (80, 60))
    }
}

fn candidates(answer: &PromptAnswer) -> &[Candidate] {
    match &answer.outcome {
        Some(Outcome::Found(found)) => &found.candidates,
        other => panic!("no candidates: {other:?}"),
    }
}

fn error_of(answer: &PromptAnswer) -> (Reason, &str) {
    match &answer.outcome {
        Some(Outcome::Error(error)) => (error.reason(), &error.message),
        other => panic!("no error: {other:?}"),
    }
}

/// The whole answer for strip `k` on a display whose width is a multiple of 8.
fn strip(k: u32, score: f32, (width_px, height_px): (u32, u32)) -> Candidate {
    let pixels = width_px / 8 * height_px;
    let mut runs = vec![k * pixels, pixels];
    if k < 7 {
        runs.push((7 - k) * pixels);
    }
    let edge = |k: u32| k as f32 / 8.0;
    Candidate {
        r#box: Some(Bounds {
            x1: edge(k),
            y1: 0.0,
            x2: edge(k + 1),
            y2: 1.0,
        }),
        score,
        mask: Some(MaskRuns {
            height_px,
            width_px,
            runs,
        }),
        outline_xy: vec![],
    }
}

#[tokio::test]
async fn words_and_shapes_of_one_call_come_back_in_the_order_of_the_prompts() {
    let mut host = host(model(4, None).await).await;
    let display = (80, 60);
    let asked = vec![
        on_strip(0),
        words("strip 5"),
        on_strip(7),
        words("strip 1"),
        on_strip(3),
    ];
    let reply = host.client.masks(request(asked, display)).await.unwrap();
    let got: Vec<Candidate> = reply
        .into_inner()
        .answers
        .iter()
        .flat_map(candidates)
        .cloned()
        .collect();
    assert_eq!(
        got,
        [
            strip(0, 0.5, display),
            strip(5, 0.75, display),
            strip(7, 0.5, display),
            strip(1, 0.75, display),
            strip(3, 0.5, display),
        ]
    );
}

#[tokio::test]
async fn only_what_is_wanted_is_answered() {
    let mut host = host(model(4, None).await).await;
    let mut asked = request(vec![on_strip(2), words("strip 2")], (80, 60));
    (asked.want_runs, asked.want_outlines) = (false, true);
    let reply = host.client.masks(asked).await.unwrap().into_inner();
    for answer in &reply.answers {
        let [found] = candidates(answer) else {
            panic!("not one candidate: {answer:?}");
        };
        assert_eq!(found.mask, None);
        // x, y, x, y: the strip's columns, the whole height
        let (points, rest) = found.outline_xy.as_chunks::<2>();
        assert!(points.len() >= 4 && rest.is_empty());
        for [x, y] in points {
            assert!(
                (0.249..=0.376).contains(x) && (0.0..=1.0).contains(y),
                "{x} {y}"
            );
        }
    }
}

/// Tells when a job got its place, and when the caller of a mask job has gone: the service's end of the
/// answer was dropped.
struct Watched {
    model: Arc<SegmentModel>,
    queued: Arc<Semaphore>,
    left: Arc<Notify>,
}

impl Watched {
    fn over(model: Arc<SegmentModel>) -> Self {
        Self {
            model,
            queued: Arc::new(Semaphore::new(0)),
            left: Arc::default(),
        }
    }
}

/// Waits until one more job has its place.
async fn one_more(queued: &Semaphore) {
    let place = tokio::time::timeout(PATIENCE, queued.acquire());
    place.await.unwrap().unwrap().forget();
}

impl Segmenter for Watched {
    fn status(&self) -> Status {
        self.model.status()
    }

    fn device(&self) -> String {
        self.model.device()
    }

    fn busy(&self) -> bool {
        self.model.busy()
    }

    fn submit(&self, job: Job) -> Result<Reply, SegmentError> {
        let reply = self.model.submit(job)?;
        self.queued.add_permits(1);
        Ok(reply)
    }

    fn submit_masks(
        &self,
        job: MaskJob,
        priority: QueuePriority,
    ) -> Result<PendingMasks, SegmentError> {
        let answer = self.model.submit_masks(job, priority)?;
        self.queued.add_permits(1);
        let (mut send, receive) = oneshot::channel();
        let left = Arc::clone(&self.left);
        tokio::spawn(async move {
            tokio::select! {
                () = send.closed() => left.notify_one(),
                result = answer => { let _ = send.send(result.unwrap()); }
            }
        });
        Ok(receive)
    }
}

#[tokio::test]
async fn a_caller_that_left_or_ran_out_of_time_is_skipped() {
    let (started_tx, started) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    let watched = Watched::over(model(4, Some((started_tx, go_rx))).await);
    let left = Arc::clone(&watched.left);
    let host = host(Arc::new(watched)).await;
    let call = |count: usize| {
        let mut client = host.client.clone();
        let asked = request(vec![on_strip(0); count], (80, 60));
        tokio::spawn(async move { client.masks(asked).await })
    };
    let first = call(1);
    let started = tokio::task::spawn_blocking(move || {
        assert_eq!(started.recv_timeout(PATIENCE).unwrap(), 1);
        started
    })
    .await
    .unwrap();

    // the model is busy: these two wait in the queue
    let mut late = tonic::Request::new(request(vec![on_strip(0); 3], (80, 60)));
    late.set_timeout(Duration::from_millis(300));
    let refused = host.client.clone().masks(late).await.unwrap_err();
    assert!(
        matches!(refused.code(), Code::Cancelled | Code::DeadlineExceeded),
        "{refused:?}"
    );
    tokio::time::timeout(PATIENCE, left.notified())
        .await
        .unwrap();
    let gone = call(2);
    tokio::time::sleep(Duration::from_millis(500)).await;
    gone.abort();
    tokio::time::timeout(PATIENCE, left.notified())
        .await
        .unwrap();

    let last = call(4);
    for _ in 0..2 {
        go.send(()).unwrap();
    }
    assert_eq!(first.await.unwrap().unwrap().into_inner().answers.len(), 1);
    assert_eq!(last.await.unwrap().unwrap().into_inner().answers.len(), 4);
    assert_eq!(started.try_iter().collect::<Vec<_>>(), [4]);
}

#[tokio::test]
async fn a_stop_lets_the_call_in_flight_finish() {
    let (started_tx, started) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    let Host {
        mut client,
        stop,
        server,
    } = host(model(4, Some((started_tx, go_rx))).await).await;
    let call =
        tokio::spawn(async move { client.masks(request(vec![on_strip(0)], (80, 60))).await });
    tokio::task::spawn_blocking(move || started.recv_timeout(PATIENCE).unwrap())
        .await
        .unwrap();
    stop.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!server.is_finished(), "the call in flight was cut");
    go.send(()).unwrap();
    assert_eq!(call.await.unwrap().unwrap().into_inner().answers.len(), 1);
    let ended = tokio::time::timeout(PATIENCE, server).await.unwrap();
    assert_eq!(ended.unwrap().unwrap(), Stopped::Drained);
}

/// The body of `POST /segment` for a small picture.
fn segment_post(text: &str) -> http::Request<Body> {
    let mut jpeg = Cursor::new(Vec::new());
    image::RgbImage::new(8, 6)
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .unwrap();
    let encoded = base64::engine::general_purpose::STANDARD.encode(jpeg.into_inner());
    let body = serde_json::json!({"crop_jpeg_b64": encoded, "text_prompt": text});
    http::Request::post("/segment")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn a_call_of_the_first_priority_passes_the_http_routes_and_the_bulk_calls() {
    let (started_tx, started) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    let watched = Watched::over(model(4, Some((started_tx, go_rx))).await);
    let queued = Arc::clone(&watched.queued);
    let watched = Arc::new(watched);
    let host = host(watched.clone()).await;
    let call = |asked: MasksRequest| {
        let mut client = host.client.clone();
        tokio::spawn(async move { client.masks(asked).await })
    };
    let running = call(request(vec![on_strip(0)], (80, 60)));
    one_more(&queued).await;
    let started = tokio::task::spawn_blocking(move || {
        assert_eq!(started.recv_timeout(PATIENCE).unwrap(), 1);
        started
    })
    .await
    .unwrap();

    let routes = router(App::new(watched));
    let http = tokio::spawn(routes.oneshot(segment_post("a car")));
    one_more(&queued).await;
    let behind = call(bulk(vec![on_strip(0); 2]));
    one_more(&queued).await;
    let person = call(request(vec![on_strip(0); 3], (80, 60)));
    one_more(&queued).await;

    for _ in 0..4 {
        go.send(()).unwrap();
    }
    for answered in [running, behind, person] {
        answered.await.unwrap().unwrap();
    }
    http.await.unwrap().unwrap();
    // the click, then the HTTP job and the bulk call as they came
    assert_eq!(started.try_iter().collect::<Vec<_>>(), [3, 0, 2]);
}

#[tokio::test]
async fn each_priority_has_its_own_places_and_the_state_says_busy() {
    let (started_tx, started) = mpsc::channel();
    let (go, go_rx) = mpsc::channel();
    let watched = Watched::over(model(1, Some((started_tx, go_rx))).await);
    let queued = Arc::clone(&watched.queued);
    let host = host(Arc::new(watched)).await;
    let busy = async || {
        let state = host
            .client
            .clone()
            .state(StateRequest::default())
            .await
            .unwrap();
        state.into_inner().busy
    };
    assert!(!busy().await);
    let call = |asked: MasksRequest| {
        let mut client = host.client.clone();
        tokio::spawn(async move { client.masks(asked).await })
    };
    let running = call(bulk(vec![on_strip(0)]));
    one_more(&queued).await;
    tokio::task::spawn_blocking(move || started.recv_timeout(PATIENCE).unwrap())
        .await
        .unwrap();
    assert!(busy().await);
    let behind = call(bulk(vec![on_strip(0)]));
    one_more(&queued).await;
    let refused = host.client.clone().masks(bulk(vec![on_strip(0)])).await;
    assert_eq!(refused.unwrap_err().code(), Code::ResourceExhausted);
    // a full second queue takes no place of the first
    let person = call(request(vec![on_strip(0)], (80, 60)));
    one_more(&queued).await;
    for _ in 0..3 {
        go.send(()).unwrap();
    }
    for answered in [running, behind, person] {
        answered.await.unwrap().unwrap();
    }
    assert!(!busy().await);
}

/// One embedding is kept: a job that encodes nothing on it leaves it, another picture takes its place.
#[tokio::test]
async fn a_later_click_is_answered_without_a_second_encode_after_jobs_of_the_second_queue() {
    let strips = Strips::default();
    let encodes = Arc::clone(&strips.0);
    let model = started(4, strips, None).await;
    let mut host = host(model.clone()).await;
    let click_on = |shade: u8, priority: Priority| {
        // two clicks: an object of one is never answered from the embedding kept
        let mut twice = on_strip(1);
        if let Some(Kind::Shape(shape)) = &mut twice.kind {
            shape.include.push(Point { x: 0.2, y: 0.3 });
        }
        let mut asked = request(vec![twice], (80, 60));
        asked.square.fill(shade);
        asked.priority = priority.into();
        asked
    };
    let mut after = async |asked: MasksRequest| {
        host.client.masks(asked).await.unwrap();
        encodes.load(Ordering::SeqCst)
    };
    assert_eq!(after(click_on(1, Priority::First)).await, 1);
    // an HTTP job runs between: it encodes its own picture and keeps nothing
    let http = router(App::new(model)).oneshot(segment_post("a car"));
    http.await.unwrap();
    assert_eq!(after(click_on(1, Priority::Second)).await, 1);
    assert_eq!(after(click_on(1, Priority::First)).await, 1);
    // a bulk call for masks of another picture: the one place is now its
    assert_eq!(after(click_on(2, Priority::Second)).await, 2);
    assert_eq!(after(click_on(1, Priority::First)).await, 3);
}

/// A segmenter that is in one state and has no room.
struct Still(Status);

impl Segmenter for Still {
    fn status(&self) -> Status {
        self.0.clone()
    }

    fn device(&self) -> String {
        "cuda:0".into()
    }

    fn busy(&self) -> bool {
        false
    }

    fn submit(&self, _: Job) -> Result<Reply, SegmentError> {
        unreachable!("no HTTP call is made")
    }

    fn submit_masks(&self, _: MaskJob, _: QueuePriority) -> Result<PendingMasks, SegmentError> {
        Err(match &self.0 {
            Status::Ready => SegmentError::QueueFull,
            Status::NotReady(reason) => SegmentError::NotReady(reason.clone()),
            Status::WaitingForMemory => SegmentError::WaitingForMemory,
            Status::Loading | Status::Idle => SegmentError::NotReady("model still loading".into()),
        })
    }
}

#[tokio::test]
async fn the_state_is_told_and_a_call_that_cannot_be_taken_says_why() {
    let no_weights = "no weights in /models/sam3";
    for (status, residency, reason, code, said) in [
        (
            Status::Loading,
            Residency::Loading,
            "",
            Code::Unavailable,
            "model still loading",
        ),
        (
            Status::NotReady(no_weights.into()),
            Residency::Failed,
            no_weights,
            Code::Unavailable,
            no_weights,
        ),
        (
            Status::Ready,
            Residency::Ready,
            "",
            Code::ResourceExhausted,
            "the segmentation queue is full",
        ),
    ] {
        let mut host = host(Arc::new(Still(status))).await;
        let state = host.client.state(StateRequest::default()).await.unwrap();
        assert_eq!(
            state.into_inner(),
            StateReply {
                model: "sam3".into(),
                residency: residency.into(),
                reason: reason.into(),
                ..StateReply::default()
            }
        );
        let refused = host
            .client
            .masks(request(vec![on_strip(0)], (80, 60)))
            .await
            .unwrap_err();
        assert_eq!((refused.code(), refused.message()), (code, said));
    }
}

#[tokio::test]
async fn a_request_outside_the_limits_is_refused_before_the_model() {
    // it would answer that its queue is full
    let mut host = host(Arc::new(Still(Status::Ready))).await;
    let with = |edit: fn(&mut MasksRequest)| {
        let mut asked = request(vec![on_strip(0), on_strip(1)], (80, 60));
        edit(&mut asked);
        asked
    };
    for (asked, said) in [
        (
            with(|r| {
                r.square.pop();
            }),
            "the square is not 1008x1008 RGB",
        ),
        (
            with(|r| r.square.push(0)),
            "the square is not 1008x1008 RGB",
        ),
        (with(|r| r.display_width_px = 0), "each display side"),
        (with(|r| r.display_height_px = 16_385), "each display side"),
        (with(|r| r.prompts.clear()), "1 to 32 prompts"),
        (
            with(|r| r.prompts = vec![on_strip(0); 33]),
            "1 to 32 prompts",
        ),
        (
            with(|r| r.prompts[1].kind = None),
            "prompt 1: neither words",
        ),
        (
            with(|r| r.prompts[1] = words("")),
            "prompt 1: text_prompt is empty",
        ),
        (
            with(|r| r.prompts[1] = click(0.5, 1.5)),
            "prompt 1: a point outside",
        ),
    ] {
        let refused = host.client.masks(asked).await.unwrap_err();
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert!(refused.message().contains(said), "{refused:?}");
    }
    let at_the_limits = with(|r| {
        (r.display_width_px, r.display_height_px) = (16_384, 1);
        r.prompts = vec![on_strip(0); 32];
    });
    let refused = host.client.masks(at_the_limits).await.unwrap_err();
    assert_eq!(refused.code(), Code::ResourceExhausted, "{refused:?}");
    let too_large = with(|r| r.square = vec![0; MAX_REQUEST_BYTES]);
    let refused = host.client.masks(too_large).await.unwrap_err();
    assert_eq!(refused.code(), Code::OutOfRange, "{refused:?}");
}

#[tokio::test]
async fn a_prompt_fails_alone_with_its_reason() {
    let mut host = host(model(4, None).await).await;
    let asked = vec![
        words("stripes"),
        on_strip(2),
        words(SECRET_WORD),
        click(0.5, 0.75),
    ];
    let display = (1600, 1200);
    let reply = host.client.masks(request(asked, display)).await.unwrap();
    let answers = reply.into_inner().answers;
    let too_many = (
        Reason::TooManyRuns,
        "the mask has too many runs for one answer",
    );
    assert_eq!(error_of(&answers[0]), too_many);
    assert_eq!(candidates(&answers[1]), [strip(2, 0.5, display)]);
    assert_eq!(
        error_of(&answers[2]),
        (Reason::ModelFailed, "the model failed on this picture")
    );
    assert_eq!(error_of(&answers[3]), too_many);
}

/// The most this process has held, in KiB (`VmHWM`, `proc_pid_status(5)`).
#[cfg(target_os = "linux")]
fn peak_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
        .unwrap_or_else(|| panic!("no VmHWM in /proc/self/status"))
}

/// Set, a run of the memory test is the one that measures.
#[cfg(target_os = "linux")]
const MEASURING: &str = "SEGMENTER_TEST_MEASURING";

/// Run the test `name` of this file alone in a process of its own, within three times [`PATIENCE`]:
/// `cargo test` runs the tests of a file in one, and the peak is of the whole process.
#[cfg(target_os = "linux")]
fn alone(name: &str) {
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name])
        .env(MEASURING, "1")
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let ends = std::time::Instant::now() + 3 * PATIENCE;
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() > ends {
            child.kill().unwrap();
            panic!("{name} did not end");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    // a name that matches no test passes too: it must have run
    assert!(out.status.success() && said.contains("1 passed"), "{said}");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn thirty_two_masks_hold_no_more_for_a_display_of_ten_thousand_squared_than_for_a_small_one()
{
    if std::env::var_os(MEASURING).is_none() {
        alone(
            "thirty_two_masks_hold_no_more_for_a_display_of_ten_thousand_squared_than_for_a_small_one",
        );
        return;
    }
    let mut host = host(model(4, None).await).await;
    let prompts: Vec<Prompt> = (0..32_u8)
        .map(|i| {
            if i % 4 == 0 {
                words(&format!("strip {}", i % 8))
            } else {
                on_strip(i % 8)
            }
        })
        .collect();
    let mut peaks = Vec::new();
    for side in [96, 96, 10_000] {
        let reply = host
            .client
            .masks(request(prompts.clone(), (side, side)))
            .await
            .unwrap();
        let answers = reply.into_inner().answers;
        assert!(answers.iter().all(|a| candidates(a).len() == 1));
        peaks.push(peak_kib());
    }
    // one mask at that size is 97,656 KiB
    // the kernel's counters are approximate: a later reading may be a little lower
    let grown = peaks[2].saturating_sub(peaks[1]);
    assert!(grown < 16 * 1024, "{grown} KiB more, of {peaks:?}");
}

/// Everything that was logged since [`logged`] was first asked.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn no_log_line_and_no_status_holds_a_word_a_point_or_a_box() {
    let log = Log::default();
    let writer = log.clone();
    // the model thread logs too, so the subscriber is the process's; every crate, at the finest level
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .without_time()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let model = model(4, None).await;
    let mut host = host(model.clone()).await;
    let mut said: Vec<String> = Vec::new();

    // answered, and one prompt the model fails on
    let asked = vec![
        words(SECRET_WORD),
        words("strip 3"),
        click(0.417_31, 0.236_17),
    ];
    let reply = host.client.masks(request(asked, (80, 60))).await.unwrap();
    let answers = reply.into_inner().answers;
    said.push(error_of(&answers[0]).1.into());
    assert_eq!(candidates(&answers[2]).len(), 1);
    // the model fails on the call, with the click in its text
    let failed = host
        .client
        .masks(request(vec![click(0.417_31, 1.0)], (80, 60)));
    let status = failed.await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (Code::Internal, "the model failed on this picture")
    );
    said.push(format!("{status:?}"));
    // refused
    for bad in [click(0.417_31, 7.236_17), words(&SECRET_WORD.repeat(60))] {
        let status = host.client.masks(request(vec![bad], (80, 60))).await;
        said.push(format!("{:?}", status.unwrap_err()));
    }
    // the HTTP route, whose answer to the prompt's own sender holds the model's text as before
    let mut jpeg = Cursor::new(Vec::new());
    image::RgbImage::new(8, 6)
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .unwrap();
    let encoded = base64::engine::general_purpose::STANDARD.encode(jpeg.into_inner());
    let body = serde_json::json!({"crop_jpeg_b64": encoded, "text_prompt": SECRET_WORD});
    let post = http::Request::post("/segment")
        .body(Body::from(body.to_string()))
        .unwrap();
    let answer = router(App::new(model)).oneshot(post).await.unwrap();
    assert_eq!(answer.status(), http::StatusCode::INTERNAL_SERVER_ERROR);

    let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    for line in [
        "the model failed on a prompt",
        "the model failed on a call for masks",
        "the model failed on a request",
    ] {
        assert!(log.contains(line), "not logged: {line}");
    }
    // the word, the click as sent and in the square's pixels, the box of strip 3; the point is part of
    // each number, for a count of bytes in a line of the HTTP crates may hold the same digits
    for secret in ["zebra", ".4173", ".23617", "420.6", "238.0", "0.375"] {
        for (place, text) in [("log", &log), ("status", &said.join("\n"))] {
            let line = text.lines().find(|line| line.contains(secret));
            assert_eq!(line, None, "{secret} in the {place}");
        }
    }
}

#[test]
fn the_largest_reply_the_limits_allow_fits_its_message() {
    // 4,096 candidates of 512 runs: as many runs of four bytes as a display of 16,384 squared has
    // pixels for, the others of three
    let masks = MAX_JOB_PROMPTS * MAX_CANDIDATES;
    let mut runs = vec![1 << 21; 128];
    runs.resize(MAX_RUNS_PER_JOB / masks, 1 << 20);
    let largest = Candidate {
        r#box: Some(Bounds {
            x1: 0.1,
            y1: 0.1,
            x2: 0.9,
            y2: 0.9,
        }),
        score: 0.9,
        mask: Some(MaskRuns {
            height_px: 16_384,
            width_px: 16_384,
            runs,
        }),
        outline_xy: vec![0.5; MAX_POINTS * 2],
    };
    let answer = PromptAnswer {
        outcome: Some(Outcome::Found(Candidates {
            candidates: vec![largest; MAX_CANDIDATES],
        })),
    };
    let reply = MasksReply {
        answers: vec![answer; MAX_JOB_PROMPTS],
    };
    let bytes = reply.encoded_len();
    assert!(bytes <= MAX_REPLY_BYTES, "{bytes}");
    assert!(bytes > MAX_REPLY_BYTES * 9 / 10, "{bytes}: not the largest");
}

#[test]
fn the_two_ports_are_read_and_have_defaults() {
    let ports = |pairs: &[(&str, &str)]| {
        let env = op_config::Env::from_pairs(pairs.iter().copied());
        let settings = op_segmenter::settings::Settings::from_env(&env).unwrap();
        (settings.listen.port(), settings.grpc_listen.port())
    };
    assert_eq!(ports(&[]), (8000, 8001));
    let set = [("SEGMENTER_LISTEN_PORT", "1"), ("SEGMENTER_GRPC_PORT", "2")];
    assert_eq!(ports(&set), (1, 2));
}
