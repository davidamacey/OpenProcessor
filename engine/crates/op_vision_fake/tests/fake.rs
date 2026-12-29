//! The fake over a real socket: the sign-in, the refusals, the deadline, the clip rules and the
//! message limit.

#![expect(
    clippy::unwrap_used,
    reason = "the helpers outside #[test] functions are test code too"
)]

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use op_vision_fake::{ClientConfig, FakeConfig, serve};
use op_vision_proto::metadata::{AUTHORIZATION_KEY, CLIENT_KEY, QUEUE_CLASS_KEY};
use op_vision_proto::v1beta1::analyze_video_request::Part;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::video_start;
use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{
    AnalyzeRequest, AnalyzeVideoRequest, Box as Rect, CapabilitiesRequest, ClassifyRequest,
    ClassifySpec, ClipUpload, DetectRequest, DetectSpec, EmbedBoxesRequest, EmbedBoxesSpec,
    EmbedImageRequest, EmbedTextRequest, FacesRequest, FacesSpec, ImageSource, ItemState,
    OrientedRequest, PlatesRequest, PlatesSpec, Point, PoseRequest, Prompt, Sampling, ScoreRequest,
    SegmentPromptRequest, SegmentRequest, Task, TaskState, TextRequest, TrackEnded, VideoChunk,
    VideoDone, VideoEnd, VideoStart,
};
use prost::Message;
use sha2::{Digest, Sha256};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Status};
use tonic_types::StatusExt;

const NAME: &str = "app";
const SECRET: &str = "a-test-secret";
const LARGE: usize = 32 * 1024 * 1024;

type Client = VisionServiceClient<Channel>;

/// Who a request says it is.
#[derive(Clone, Copy)]
struct Sender {
    client: &'static str,
    secret: Option<&'static str>,
    class: Option<&'static str>,
}

const KNOWN: Sender = Sender {
    client: NAME,
    secret: Some(SECRET),
    class: None,
};

impl Sender {
    fn request<T>(self, message: T) -> Request<T> {
        let mut request = Request::new(message);
        let metadata = request.metadata_mut();
        metadata.insert(CLIENT_KEY, self.client.parse().unwrap());
        if let Some(secret) = self.secret {
            metadata.insert(
                AUTHORIZATION_KEY,
                format!("Bearer {secret}").parse().unwrap(),
            );
        }
        if let Some(class) = self.class {
            metadata.insert(QUEUE_CLASS_KEY, class.parse().unwrap());
        }
        request
    }
}

fn config() -> FakeConfig {
    FakeConfig::new(vec![ClientConfig::new(NAME, SECRET)])
}

async fn start(config: FakeConfig) -> Client {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        serve(config, listener, std::future::pending())
            .await
            .unwrap();
    });
    let channel = Endpoint::from_shared(format!("http://{address}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    VisionServiceClient::new(channel)
        .max_decoding_message_size(LARGE)
        .max_encoding_message_size(LARGE)
}

fn photo(bytes: impl Into<Vec<u8>>) -> ImageSource {
    ImageSource {
        source: Some(Source::Content(bytes.into().into())),
    }
}

fn detect_of(bytes: impl Into<Vec<u8>>) -> DetectRequest {
    DetectRequest {
        client_ref: "one".to_owned(),
        image: Some(photo(bytes)),
        spec: None,
    }
}

/// The refusal of a `Detect` of `bytes`.
async fn refusal(client: &mut Client, bytes: &str) -> Status {
    client
        .detect(KNOWN.request(detect_of(bytes)))
        .await
        .unwrap_err()
}

fn reason(status: &Status) -> String {
    status
        .get_details_error_info()
        .unwrap_or_else(|| panic!("no ErrorInfo: {status:?}"))
        .reason
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn part(part: Part) -> AnalyzeVideoRequest {
    AnalyzeVideoRequest { part: Some(part) }
}

fn upload(size_bytes: i64, sha256: String) -> AnalyzeVideoRequest {
    part(Part::Start(VideoStart {
        source: Some(video_start::Source::Upload(ClipUpload {
            size_bytes,
            sha256,
        })),
        detect: Some(DetectSpec::default()),
        tracks: true,
        ..Default::default()
    }))
}

fn chunk(offset_bytes: usize, data: &[u8]) -> AnalyzeVideoRequest {
    part(Part::Chunk(VideoChunk {
        offset_bytes: offset_bytes as i64,
        data: data.to_vec().into(),
    }))
}

fn end() -> AnalyzeVideoRequest {
    part(Part::End(VideoEnd {}))
}

/// `start`, the clip in two chunks and `end`.
fn whole_clip(clip: &[u8]) -> Vec<AnalyzeVideoRequest> {
    let (first, second) = clip.split_at(clip.len() / 2);
    vec![
        upload(clip.len() as i64, sha256_hex(clip)),
        chunk(0, first),
        chunk(first.len(), second),
        end(),
    ]
}

/// The clip as `whole_clip` sends it, with `start` changed by `change`.
fn changed_clip(clip: &[u8], change: impl FnOnce(&mut VideoStart)) -> Vec<AnalyzeVideoRequest> {
    let mut parts = whole_clip(clip);
    if let Some(Part::Start(start)) = parts.first_mut().and_then(|first| first.part.as_mut()) {
        change(start);
    }
    parts
}

/// The events of a video call, and the status that ended it early.
async fn video(
    client: &mut Client,
    sender: Sender,
    parts: Vec<AnalyzeVideoRequest>,
) -> (Vec<Event>, Option<Status>) {
    let response = client
        .analyze_video(sender.request(tokio_stream::iter(parts)))
        .await;
    let mut stream = match response {
        Ok(response) => response.into_inner(),
        Err(status) => return (Vec::new(), Some(status)),
    };
    let mut events = Vec::new();
    loop {
        match stream.message().await {
            Ok(Some(message)) => events.push(message.event.unwrap()),
            Ok(None) => return (events, None),
            Err(status) => return (events, Some(status)),
        }
    }
}

/// One method's name and the bytes of its answer, or its refusal.
type Row = (&'static str, Result<Vec<u8>, Status>);

/// Makes one unary call and keeps its row.
macro_rules! call {
    ($answers:ident, $client:ident, $sender:ident, $method:ident, $request:expr) => {
        $answers.push((
            stringify!($method),
            $client
                .$method($sender.request($request))
                .await
                .map(|response| response.into_inner().encode_to_vec()),
        ));
    };
}

/// The methods that answer what is in one image or its text.
async fn look_methods(client: &mut Client, sender: Sender) -> Vec<Row> {
    let mut answers = Vec::new();
    let image = Some(photo("a photo"));
    call!(
        answers,
        client,
        sender,
        capabilities,
        CapabilitiesRequest {}
    );
    call!(answers, client, sender, detect, detect_of("a photo"));
    call!(
        answers,
        client,
        sender,
        pose,
        PoseRequest {
            image: image.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        segment,
        SegmentRequest {
            image: image.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        oriented,
        OrientedRequest {
            image: image.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        classify,
        ClassifyRequest {
            image: image.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        text,
        TextRequest {
            images: vec![photo("a photo")],
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        plates,
        PlatesRequest {
            image: image.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        faces,
        FacesRequest {
            image: image.clone(),
            spec: Some(FacesSpec {
                identity_vectors: true,
                expressions: true,
                ..Default::default()
            }),
            ..Default::default()
        }
    );
    answers
}

/// The methods that answer vectors, prompts and several tasks, and the clip.
async fn other_methods(client: &mut Client, sender: Sender) -> Vec<Row> {
    let mut answers = Vec::new();
    let image = Some(photo("a photo"));
    let spot = Rect {
        x1: 0.1,
        y1: 0.1,
        x2: 0.5,
        y2: 0.5,
    };
    let texts = vec!["a red car".to_owned(), "a dog".to_owned()];
    call!(
        answers,
        client,
        sender,
        embed_image,
        EmbedImageRequest {
            image: image.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        embed_boxes,
        EmbedBoxesRequest {
            image: image.clone(),
            spec: Some(EmbedBoxesSpec {
                boxes: vec![spot],
                ..Default::default()
            }),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        embed_text,
        EmbedTextRequest {
            texts: texts.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        score,
        ScoreRequest {
            images: vec![photo("a photo")],
            texts: texts.clone(),
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        segment_prompt,
        SegmentPromptRequest {
            image: image.clone(),
            prompts: vec![Prompt {
                text: "a wheel".to_owned(),
                ..Default::default()
            }],
            want_outlines: true,
            ..Default::default()
        }
    );
    call!(
        answers,
        client,
        sender,
        analyze,
        AnalyzeRequest {
            image,
            detect: Some(DetectSpec::default()),
            classify: Some(ClassifySpec::default()),
            ..Default::default()
        }
    );
    let (events, refusal) = video(client, sender, whole_clip(&vec![7; 100_000])).await;
    answers.push((
        "analyze_video",
        match refusal {
            Some(status) => Err(status),
            None => Ok(format!("{events:?}").into_bytes()),
        },
    ));
    answers
}

/// One call of every method.
async fn every_method(client: &mut Client, sender: Sender) -> Vec<Row> {
    let mut answers = look_methods(client, sender).await;
    answers.extend(other_methods(client, sender).await);
    answers
}

#[tokio::test]
async fn the_same_request_gives_the_same_bytes() {
    let mut client = start(config()).await;
    let first = every_method(&mut client, KNOWN).await;
    let second = every_method(&mut client, KNOWN).await;
    assert_eq!(first.len(), 16);
    for ((method, one), (_, two)) in first.into_iter().zip(second) {
        let one = one.unwrap_or_else(|status| panic!("{method}: {status:?}"));
        assert_eq!(one, two.unwrap(), "{method}");
    }
    let other = client
        .detect(KNOWN.request(detect_of("another photo")))
        .await
        .unwrap();
    let same = client
        .detect(KNOWN.request(detect_of("a photo")))
        .await
        .unwrap();
    assert_ne!(other.into_inner().result, same.into_inner().result);
}

#[tokio::test]
async fn no_secret_no_answer() {
    let mut client = start(config()).await;
    let senders = [
        Sender {
            secret: None,
            ..KNOWN
        },
        Sender {
            secret: Some("not-the-secret"),
            ..KNOWN
        },
        Sender {
            client: "stranger",
            ..KNOWN
        },
    ];
    for sender in senders {
        for (method, answer) in every_method(&mut client, sender).await {
            let status = answer.expect_err(method);
            assert_eq!(status.code(), Code::Unauthenticated, "{method}");
            assert_eq!(reason(&status), "CREDENTIALS_REFUSED", "{method}");
        }
    }
}

#[tokio::test]
async fn a_class_above_the_clients_is_refused() {
    let mut client = start(config()).await;
    for (class, code, word) in [
        (
            "interactive",
            Code::PermissionDenied,
            "QUEUE_CLASS_NOT_ALLOWED",
        ),
        ("ingest", Code::InvalidArgument, "QUEUE_CLASS_UNKNOWN"),
    ] {
        let sender = Sender {
            class: Some(class),
            ..KNOWN
        };
        let status = client
            .detect(sender.request(detect_of("a photo")))
            .await
            .unwrap_err();
        assert_eq!((status.code(), reason(&status).as_str()), (code, word));
    }
    let lower = Sender {
        class: Some("backfill"),
        ..KNOWN
    };
    client
        .detect(lower.request(detect_of("a photo")))
        .await
        .unwrap();
}

#[tokio::test]
async fn a_request_above_a_ceiling_names_the_field() {
    let mut client = start(config()).await;
    let request = DetectRequest {
        client_ref: "r".repeat(65),
        ..detect_of("a photo")
    };
    let status = client.detect(KNOWN.request(request)).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(reason(&status), "REQUEST_MALFORMED");
    let bad = status.get_details_bad_request().unwrap();
    assert_eq!(bad.field_violations[0].field, "client_ref");
}

#[tokio::test]
async fn a_full_queue_carries_a_retry_hint() {
    let mut client = start(config()).await;
    let full = refusal(&mut client, "fake:fail=QUEUE_FULL").await;
    assert_eq!(full.code(), Code::ResourceExhausted);
    assert_eq!(
        full.get_details_retry_info().unwrap().retry_delay,
        Some(Duration::from_millis(250))
    );
    let missing = refusal(&mut client, "fake:fail=SOURCE_MISSING").await;
    assert_eq!(missing.code(), Code::NotFound);
    assert!(missing.get_details_retry_info().is_none());
}

#[tokio::test]
async fn a_held_call_ends_at_its_deadline() {
    let mut client = start(config()).await;
    let mut request = KNOWN.request(detect_of("fake:hold_ms=2000"));
    request.set_timeout(Duration::from_millis(200));
    let began = Instant::now();
    let status = client.detect(request).await.unwrap_err();
    assert!(began.elapsed() < Duration::from_secs(1));
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert_eq!(reason(&status), "DEADLINE");
}

#[tokio::test]
async fn a_clip_must_arrive_in_order_and_whole() {
    let mut client = start(config()).await;
    let clip = vec![3u8; 200_000];
    let sum = sha256_hex(&clip);
    let length = clip.len() as i64;
    let (first, second) = clip.split_at(100_000);
    let large = vec![3u8; 1_048_577];
    let cases = [
        (
            "a gap",
            vec![
                upload(length, sum.clone()),
                chunk(0, first),
                chunk(100_001, second),
                end(),
            ],
            "CLIP_SEQUENCE",
        ),
        (
            "a chunk above 1 MiB",
            vec![
                upload(large.len() as i64, sha256_hex(&large)),
                chunk(0, &large),
                end(),
            ],
            "CLIP_SEQUENCE",
        ),
        (
            "a short clip",
            vec![upload(length, sum.clone()), chunk(0, first), end()],
            "CLIP_SEQUENCE",
        ),
        (
            "no end",
            vec![upload(length, sum.clone()), chunk(0, &clip)],
            "CLIP_SEQUENCE",
        ),
        (
            "a wrong checksum",
            vec![upload(length, "0".repeat(64)), chunk(0, &clip), end()],
            "CLIP_CHECKSUM",
        ),
    ];
    for (name, parts, word) in cases {
        let (events, refusal) = video(&mut client, KNOWN, parts).await;
        assert!(events.is_empty(), "{name}: an event before the refusal");
        assert_eq!(reason(&refusal.expect(name)), word, "{name}");
    }
    let (events, refusal) = video(&mut client, KNOWN, whole_clip(&clip)).await;
    assert!(refusal.is_none(), "{refusal:?}");
    let frames = events
        .iter()
        .filter(|e| matches!(e, Event::Frame(_)))
        .count();
    assert_eq!(frames, 4);
    assert!(matches!(events.last(), Some(Event::Done(done)) if done.frames_answered_count == 4));
}

#[test]
fn the_binary_refuses_an_open_address_without_clients() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_op-vision-fake"))
        .args(["--listen", "0.0.0.0:0"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let began = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if began.elapsed() > Duration::from_secs(10) {
            child.kill().unwrap();
            panic!("it serves an open address with no client");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("not a loopback address"), "{said}");
}

#[tokio::test]
async fn a_photo_of_five_megabytes_is_accepted_and_one_above_the_limit_is_refused() {
    let mut config = config();
    config.limits.max_message_bytes = 6 * 1024 * 1024;
    let mut client = start(config).await;
    client
        .detect(KNOWN.request(detect_of(vec![1; 5 * 1000 * 1000])))
        .await
        .unwrap();
    let status = client
        .detect(KNOWN.request(detect_of(vec![1; 6 * 1024 * 1024])))
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::ResourceExhausted, "{status:?}");
    assert_eq!(reason(&status), "MESSAGE_TOO_LARGE");
}

#[tokio::test]
async fn a_refusal_at_start_is_trailers_only() {
    let mut config = config();
    config.limits.max_clip_bytes = 1000;
    let mut client = start(config).await;
    let parts = vec![upload(1001, "0".repeat(64))];
    let status = client
        .analyze_video(KNOWN.request(tokio_stream::iter(parts)))
        .await
        .expect_err("the refusal must come instead of the response headers");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(reason(&status), "CLIP_TOO_LARGE");
}

#[tokio::test]
async fn a_clip_takes_a_plates_spec() {
    let mut client = start(config()).await;
    let clip = vec![3u8; 200_000];
    let cars = PlatesSpec {
        vehicle_boxes: Vec::new(),
        vehicle_classes: vec!["car".to_owned()],
    };
    let parts = changed_clip(&clip, |start| start.plates = Some(cars.clone()));
    let (events, refusal) = video(&mut client, KNOWN, parts).await;
    assert!(refusal.is_none(), "{refusal:?}");
    let frames: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::Frame(frame) => Some(frame),
            _ => None,
        })
        .collect();
    assert_eq!(frames.len(), 4);
    for frame in frames {
        let ran = frame
            .outcomes
            .iter()
            .any(|o| o.task() == Task::Plates && o.state() == TaskState::Ok);
        assert!(ran, "{:?}", frame.outcomes);
        let plates = &frame.plates.as_ref().unwrap().plates;
        // One plate, in the one `car` row of the same frame.
        assert_eq!(plates.len(), 1);
        assert_eq!(plates[0].vehicle.unwrap().task(), Task::Detect);
    }

    let parts = changed_clip(&clip, |start| {
        start.plates = Some(cars);
        start.detect = None;
        start.tracks = false;
    });
    let (events, refusal) = video(&mut client, KNOWN, parts).await;
    assert!(events.is_empty(), "vehicle classes with no detector");
    let status = refusal.unwrap();
    assert_eq!(reason(&status), "REQUEST_MALFORMED");
    let bad = status.get_details_bad_request().unwrap();
    assert_eq!(bad.field_violations[0].field, "plates.vehicle_classes");
}

fn ms(ms: i64) -> prost_types::Duration {
    prost_types::Duration {
        seconds: ms / 1000,
        nanos: (ms % 1000) as i32 * 1_000_000,
    }
}

/// The frame times in milliseconds, the tracks and the `done` of a clip under `sampling`.
async fn sampled(
    client: &mut Client,
    clip: &[u8],
    sampling: Sampling,
) -> (Vec<i64>, Vec<TrackEnded>, VideoDone) {
    let parts = changed_clip(clip, |start| start.sampling = Some(sampling));
    let (events, refusal) = video(client, KNOWN, parts).await;
    assert!(refusal.is_none(), "{refusal:?}");
    let (mut times, mut tracks, mut done) = (Vec::new(), Vec::new(), None);
    for event in events {
        match event {
            Event::Frame(frame) => {
                let time = frame.time_offset.unwrap();
                times.push(time.seconds * 1000 + i64::from(time.nanos / 1_000_000));
            }
            Event::Track(track) => tracks.push(track),
            Event::Done(end) => done = Some(end),
        }
    }
    (times, tracks, done.unwrap())
}

#[tokio::test]
async fn a_clip_is_answered_over_its_range_and_says_where_to_go_on() {
    let mut client = start(config()).await;
    // Four seconds of four frames each.
    let clip = vec![3u8; 200_000];
    let range = Sampling {
        every: Some(ms(0)),
        start_offset: Some(ms(1150)),
        end_offset: Some(ms(2200)),
        max_frames: 3,
    };
    let (times, tracks, done) = sampled(&mut client, &clip, range).await;
    assert_eq!(times, [1100, 1200, 1600]);
    assert!(done.truncated);
    assert_eq!(done.next_offset, Some(ms(2000)));
    assert_eq!(done.media_duration, Some(ms(4000)));
    assert_eq!(done.cut_short, None);
    assert!(!tracks.is_empty());
    for track in tracks {
        assert_eq!(
            (track.start_offset, track.end_offset),
            (Some(ms(1100)), Some(ms(1600)))
        );
        assert_eq!(track.frame_count, 3);
    }

    let rest = Sampling {
        start_offset: done.next_offset,
        ..range
    };
    let (times, _, done) = sampled(&mut client, &clip, rest).await;
    assert_eq!(times, [2000, 2100]);
    assert!(!done.truncated);
    assert_eq!(done.next_offset, None);
}

#[tokio::test]
async fn a_clip_that_stops_decoding_is_cut_short_and_one_with_no_frame_is_refused() {
    let mut client = start(config()).await;
    let clip = |words: &str| {
        let mut clip = words.as_bytes().to_vec();
        clip.resize(200_000, 0);
        clip
    };
    let (times, _, done) =
        sampled(&mut client, &clip("fake:cut_ms=1150"), Sampling::default()).await;
    assert_eq!(times, [0, 1000]);
    let cut = done.cut_short.unwrap();
    assert_eq!(cut.first_missing_offset, Some(ms(1200)));
    assert_eq!(cut.reason, "VIDEO_UNREADABLE");
    assert!(!done.truncated);

    let (events, refusal) = video(&mut client, KNOWN, whole_clip(&clip("fake:cut_ms=0"))).await;
    assert!(events.is_empty());
    assert_eq!(reason(&refusal.unwrap()), "VIDEO_UNREADABLE");
}

#[tokio::test]
async fn a_time_that_makes_no_range_is_refused_at_start() {
    let mut client = start(config()).await;
    for (sampling, field) in [
        (
            Sampling {
                every: Some(ms(-1)),
                ..Default::default()
            },
            "sampling.every",
        ),
        (
            Sampling {
                start_offset: Some(ms(500)),
                end_offset: Some(ms(500)),
                ..Default::default()
            },
            "sampling.end_offset",
        ),
    ] {
        let parts = changed_clip(&[3; 100], |start| start.sampling = Some(sampling));
        let status = client
            .analyze_video(KNOWN.request(tokio_stream::iter(parts)))
            .await
            .expect_err(field);
        assert_eq!(reason(&status), "REQUEST_MALFORMED");
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, field);
    }
}

fn prompted(prompts: Vec<Prompt>) -> SegmentPromptRequest {
    SegmentPromptRequest {
        image: Some(photo("a photo")),
        prompts,
        want_masks: true,
        ..SegmentPromptRequest::default()
    }
}

fn clicked(x: f32, y: f32) -> Prompt {
    Prompt {
        include: vec![Point { x, y }],
        ..Prompt::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn no_object_is_an_answer_with_no_candidate() {
    let mut config = config();
    config.limits.max_prompt_boxes = 1;
    let mut client = start(config).await;
    // a box that covers no cell of the grid, and a floor no score reaches
    let speck = Prompt {
        r#box: Some(Rect {
            x1: 0.5,
            y1: 0.5,
            x2: 0.5001,
            y2: 0.5001,
        }),
        ..Prompt::default()
    };
    let sure = Prompt {
        score_min: Some(1.0),
        ..clicked(0.5, 0.5)
    };
    let request = prompted(vec![speck, sure, clicked(0.5, 0.5)]);
    let answer = client
        .segment_prompt(KNOWN.request(request))
        .await
        .unwrap()
        .into_inner();
    let found: Vec<usize> = answer.results.iter().map(|r| r.candidates.len()).collect();
    assert_eq!(found, [0, 0, 1]);
    for result in &answer.results {
        assert_eq!(
            result.status.as_ref().unwrap().state(),
            ItemState::Ok,
            "no candidate is not a failure"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_prompt_says_what_is_served_and_nothing_of_what_was_sent() {
    let mut client = start(config()).await;
    let boxed = Prompt {
        r#box: Some(Rect {
            x1: 0.125,
            y1: 0.125,
            x2: 0.625,
            y2: 0.625,
        }),
        ..Prompt::default()
    };
    let other_model = SegmentPromptRequest {
        model: "word-of-the-caller".to_owned(),
        ..prompted(vec![clicked(0.5, 0.5)])
    };
    let mixed = Prompt {
        text: "word-of-the-caller".to_owned(),
        ..clicked(0.5, 0.5)
    };
    let cases = [
        (
            prompted(vec![clicked(0.5, 0.5), boxed]),
            "PROMPT_NOT_SUPPORTED",
            "prompts[1].box",
            "the model fake-prompt-segmenter takes points and words, not a box",
        ),
        (
            other_model,
            "MODEL_UNKNOWN",
            "model",
            "the models served are: fake-prompt-segmenter",
        ),
        (
            prompted(vec![mixed]),
            "REQUEST_MALFORMED",
            "prompts.text",
            "REQUEST_MALFORMED",
        ),
    ];
    for (request, word, field, message) in cases {
        let status = client
            .segment_prompt(KNOWN.request(request))
            .await
            .expect_err(word);
        assert_eq!(reason(&status), word);
        let bad = status.get_details_bad_request().unwrap();
        assert_eq!(bad.field_violations[0].field, field, "{word}");
        assert_eq!(status.message(), message, "{word}");
        let told = format!("{status:?}");
        assert!(!told.contains("word-of-the-caller"), "{told}");
    }
}
