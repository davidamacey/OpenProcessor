//! `AnalyzeVideo` by its own client: the chunks, the scratch file, the order of the events and every way
//! a clip ends. What looks at the frames is a script; the photos go through the stub pipeline, which the
//! picture of a frame steers.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use frame_engine::front::vision::clips::{
    ClipAsk, ClipEnd, ClipEvent, ClipEvents, ClipFile, ClipFrame, Clips,
};
use frame_engine::stub_clips::StubClips;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::analyze_video_request::Part;
use op_vision_proto::v1beta1::analyze_video_response::Event;
use op_vision_proto::v1beta1::video_start::Source;
use op_vision_proto::v1beta1::{self as pb, AnalyzeVideoRequest, ClipUpload, Task, VideoStart};
use op_vision_server::refusal::Refusal;
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Status, Streaming};

use crate::door_host::{LIMIT, within};
use crate::host::{DETECTOR, Engine, HELD, Setup, app, reason, refusal};

const CLIP: &[u8] = b"the bytes of a clip";
/// The most frames that are between the clip and the caller at once.
const AHEAD: usize = 4;

/// What a scripted clip does.
#[derive(Clone)]
enum Step {
    /// A frame at this many milliseconds whose picture is these words.
    Frame(i64, &'static [u8]),
    /// A frame with a dog, its surest object, and a car.
    Street(i64),
    /// A frame no picture could be made of.
    Blank(i64),
    Track(i32),
    Fault(Reason),
    /// Nothing more, for ever.
    Hang,
    /// The clip ends without its last event.
    Stop,
    /// A defect in the clip itself, as the first step.
    Panic,
}

/// A clip that goes by a script, and what it saw.
struct Script {
    steps: Vec<Step>,
    end: ClipEnd,
    /// The clips it takes at once.
    places: usize,
    seen: Mutex<Vec<(Vec<u8>, ClipAsk)>>,
    /// The events that were taken.
    taken: Arc<AtomicUsize>,
    /// The clips looked at now.
    open: Arc<AtomicUsize>,
}

struct Open(Arc<AtomicUsize>);

impl Drop for Open {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Script {
    fn of(steps: Vec<Step>) -> Arc<Self> {
        Self::ending(steps, ClipEnd::default())
    }

    fn ending(steps: Vec<Step>, end: ClipEnd) -> Arc<Self> {
        Arc::new(Self::with(steps, end, 16))
    }

    fn with(steps: Vec<Step>, end: ClipEnd, places: usize) -> Self {
        Self {
            steps,
            end,
            places,
            seen: Mutex::default(),
            taken: Arc::default(),
            open: Arc::default(),
        }
    }

    fn asked(&self) -> ClipAsk {
        let seen = self.seen.lock().expect("seen");
        seen.last().expect("a clip").1.clone()
    }
}

fn car() -> pb::TrackedDetection {
    pb::TrackedDetection {
        track_number: 7,
        detection: Some(pb::Detection {
            r#box: Some(pb::Box::default()),
            class_name: "car".to_owned(),
            score: 0.5,
        }),
    }
}

/// The stub puts a plate at `[0.3, 0.7, 0.7, 0.9]` of every box it searches.
const PLATE: [f32; 4] = [0.3, 0.7, 0.7, 0.9];
const CAR: [f32; 4] = [0.1, 0.1, 0.5, 0.6];
const ON_CAR: [f32; 4] = [0.22, 0.45, 0.38, 0.55];

fn street() -> Vec<pb::TrackedDetection> {
    let object = |name: &str, score, [x1, y1, x2, y2]: [f32; 4]| pb::TrackedDetection {
        track_number: 0,
        detection: Some(pb::Detection {
            r#box: Some(pb::Box { x1, y1, x2, y2 }),
            class_name: name.to_owned(),
            score,
        }),
    };
    vec![
        object("car", 0.5, CAR),
        object("dog", 0.9, [0.5, 0.3, 0.9, 0.9]),
    ]
}

#[tonic::async_trait]
impl Clips for Script {
    fn places(&self) -> usize {
        self.places
    }

    async fn run(&self, clip: ClipFile, ask: ClipAsk) -> Result<ClipEvents, Refusal> {
        let bytes = std::fs::read((*clip).as_ref()).expect("the scratch file");
        self.seen.lock().expect("seen").push((bytes, ask));
        assert!(!matches!(self.steps.first(), Some(Step::Panic)), "a defect");
        self.open.fetch_add(1, Ordering::SeqCst);
        // the file is held as long as the clip is looked at
        let held = (clip, Open(Arc::clone(&self.open)));
        let taken = Arc::clone(&self.taken);
        let (tx, rx) = mpsc::channel(1);
        let (steps, end) = (self.steps.clone(), self.end.clone());
        tokio::spawn(async move {
            let _held = held;
            let end = ClipEvent::End(end);
            for step in steps {
                let frame = |ms: i64, picture| {
                    Ok(ClipEvent::Frame(ClipFrame {
                        at_us: ms * 1000,
                        size: (640, 480),
                        picture,
                        objects: vec![car()],
                    }))
                };
                let event = match step {
                    Step::Frame(ms, words) => frame(ms, Some(Bytes::from_static(words))),
                    Step::Street(ms) => frame(ms, Some(Bytes::from_static(b"s"))).map(|event| {
                        let ClipEvent::Frame(seen) = event else {
                            return event;
                        };
                        ClipEvent::Frame(ClipFrame {
                            objects: street(),
                            ..seen
                        })
                    }),
                    Step::Blank(ms) => frame(ms, None),
                    Step::Track(track_number) => Ok(ClipEvent::Track(pb::TrackEnded {
                        track_number,
                        ..pb::TrackEnded::default()
                    })),
                    Step::Fault(reason) => Err(Refusal::new(reason)),
                    Step::Hang => return tx.closed().await,
                    Step::Stop | Step::Panic => return,
                };
                if tx.send(event).await.is_err() {
                    return;
                }
                taken.fetch_add(1, Ordering::SeqCst);
            }
            let _ = tx.send(Ok(end)).await;
        });
        Ok(Box::pin(ReceiverStream::new(rx)))
    }

    async fn finished(&self) {
        let none = || self.open.load(Ordering::SeqCst) == 0;
        assert!(within(LIMIT, none).await, "a clip is still looked at");
    }
}

async fn engine(clips: Arc<dyn Clips>) -> Engine {
    Engine::with(Setup {
        clips: Some(clips),
        ..Setup::default()
    })
    .await
}

pub fn sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// A small file with B frames that do not last equally long.
pub fn fixture() -> Vec<u8> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gpu_video/tests/fixtures");
    std::fs::read(folder.join("vfr_bframes.mp4")).expect("a fixture")
}

/// A start that announces `clip` and asks for the objects of each frame.
pub fn start(clip: &[u8]) -> VideoStart {
    VideoStart {
        source: Some(Source::Upload(ClipUpload {
            size_bytes: i64::try_from(clip.len()).expect("small"),
            sha256: sha256(clip),
        })),
        detect: Some(pb::DetectSpec::default()),
        ..VideoStart::default()
    }
}

/// A start that asks for the objects and the vector of each frame.
fn both(clip: &[u8]) -> VideoStart {
    VideoStart {
        embed_frame: Some(pb::EmbedImageSpec::default()),
        ..start(clip)
    }
}

fn part(part: Part) -> AnalyzeVideoRequest {
    AnalyzeVideoRequest { part: Some(part) }
}

fn chunk(offset_bytes: i64, data: &[u8]) -> AnalyzeVideoRequest {
    part(Part::Chunk(pb::VideoChunk {
        offset_bytes,
        data: Bytes::copy_from_slice(data),
    }))
}

fn end() -> AnalyzeVideoRequest {
    part(Part::End(pb::VideoEnd {}))
}

/// The messages of a whole clip.
pub fn whole(start: VideoStart, clip: &[u8]) -> Vec<AnalyzeVideoRequest> {
    let mut parts = vec![part(Part::Start(start))];
    let mut offset = 0;
    for data in clip.chunks(1 << 20) {
        parts.push(chunk(offset, data));
        offset += i64::try_from(data.len()).expect("small");
    }
    parts.push(end());
    parts
}

impl Engine {
    async fn send(
        &self,
        parts: Vec<AnalyzeVideoRequest>,
    ) -> Result<Streaming<pb::AnalyzeVideoResponse>, Status> {
        let mut client = self.client().await;
        let answer = client.analyze_video(app(tokio_stream::iter(parts)));
        let answer = tokio::time::timeout(LIMIT, answer).await;
        answer
            .expect("an answer in time")
            .map(tonic::Response::into_inner)
    }

    /// Every event of a call, and the status it ended with.
    async fn events(&self, parts: Vec<AnalyzeVideoRequest>) -> (Vec<Event>, Result<(), Status>) {
        let mut answer = match self.send(parts).await {
            Ok(answer) => answer,
            Err(status) => return (Vec::new(), Err(status)),
        };
        let mut events = Vec::new();
        loop {
            let next = tokio::time::timeout(LIMIT, answer.message()).await;
            match next.expect("an event in time") {
                Ok(Some(message)) => events.push(message.event.expect("an event")),
                Ok(None) => return (events, Ok(())),
                Err(status) => return (events, Err(status)),
            }
        }
    }

    fn scratch(&self) -> usize {
        let folder = self.folder.path().join("clips");
        std::fs::read_dir(folder).expect("the folder").count()
    }

    /// Nothing of a clip is left: no file, no photo, no call of the app.
    async fn expect_nothing_left(&self, what: &str) {
        let gone = || self.scratch() == 0 && self.held() == (0, 0);
        assert!(
            within(LIMIT, gone).await,
            "{what}: {} files, {:?}",
            self.scratch(),
            self.held()
        );
    }
}

/// The events in one word each: `f` with a frame's milliseconds, `t` with a track's number, `done`.
fn words(events: &[Event]) -> Vec<String> {
    let word = |event: &Event| match event {
        Event::Frame(frame) => {
            let at = frame.time_offset.expect("a time");
            format!("f{}", at.seconds * 1000 + i64::from(at.nanos) / 1_000_000)
        }
        Event::Track(track) => format!("t{}", track.track_number),
        Event::Done(_) => "done".to_owned(),
    };
    events.iter().map(word).collect()
}

fn frame(event: &Event) -> &pb::FrameResult {
    match event {
        Event::Frame(frame) => frame,
        other => panic!("no frame: {other:?}"),
    }
}

fn done(events: &[Event]) -> &pb::VideoDone {
    match events.last() {
        Some(Event::Done(done)) => done,
        other => panic!("no end: {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_clip_arrives_whole_and_its_frames_carry_what_was_asked() {
    let end = ClipEnd {
        decoded: 60,
        end_us: 2_033_333,
        ..ClipEnd::default()
    };
    let script = Script::ending(vec![Step::Frame(0, b"a"), Step::Frame(1000, b"b")], end);
    let engine = engine(script.clone()).await;
    let clip = vec![7_u8; (1 << 20) + 5];
    let start = VideoStart {
        sampling: Some(pb::Sampling {
            max_frames: 50_000,
            ..pb::Sampling::default()
        }),
        faces: Some(pb::FacesSpec::default()),
        text: Some(pb::TextSpec::default()),
        ..both(&clip)
    };
    let (events, ended) = engine.events(whole(start, &clip)).await;
    assert!(ended.is_ok(), "{ended:?}");
    assert_eq!(words(&events), ["f0", "f1000", "done"]);
    for event in &events[..2] {
        let frame = frame(event);
        let of = |o: &pb::TaskOutcome| (o.task(), o.state());
        let outcomes: Vec<_> = frame.outcomes.iter().map(of).collect();
        let ok = pb::TaskState::Ok;
        let wanted = [Task::Detect, Task::Faces, Task::Text, Task::EmbedImage];
        assert_eq!(outcomes, wanted.map(|task| (task, ok)));
        assert_eq!(frame.image.expect("a size").width_px, 640);
        assert!(frame.embed_frame.is_some() && frame.faces.is_some() && frame.text.is_some());
        assert_eq!(frame.objects.len(), 1);
    }
    let done = done(&events);
    assert_eq!(
        (done.frames_decoded_count, done.frames_answered_count),
        (60, 2)
    );
    assert_eq!((done.truncated, &done.cut_short), (false, &None));
    let length = done.media_duration.expect("a length");
    assert_eq!((length.seconds, length.nanos), (2, 33_333_000));
    let ask = script.asked();
    assert_eq!(ask.most, 10_000, "no more than the limit");
    let objects = ask.objects.expect("objects");
    assert_eq!((&*objects.model, objects.follow), (DETECTOR, false));
    assert!(script.seen.lock().expect("seen")[0].0 == clip);
    // the detector ran on the video and not on the photos again
    let photo = engine.pipeline.last();
    assert!(photo.plan.detector.is_none() && photo.plan.faces.is_some());
    // the clip is looked at in the turn of its caller, as its photos are
    assert!(ask.turn.owner.is_some());
    assert_eq!((ask.turn, &*ask.client), (photo.request.turn(), "app"));
    engine.expect_nothing_left("a whole clip").await;
}

fn plates_of(classes: &[&str]) -> pb::PlatesSpec {
    pb::PlatesSpec {
        vehicle_classes: classes.iter().map(|name| (*name).to_owned()).collect(),
        ..pb::PlatesSpec::default()
    }
}

/// The plates of a frame: the place of each vehicle in the frame's objects, and the plate's box.
#[track_caller]
fn plates_on(event: &Event) -> Vec<(Option<i32>, [f32; 4])> {
    let frame = frame(event);
    let outcome = frame.outcomes.iter().find(|o| o.task() == Task::Plates);
    let outcome = outcome.expect("an outcome");
    assert_eq!(outcome.state(), pb::TaskState::Ok, "{outcome:?}");
    let plates = frame.plates.as_ref().expect("plates");
    let row = |plate: &pb::Plate| {
        let b = plate.r#box.expect("a box");
        let vehicle = plate.vehicle.as_ref().map(|origin| {
            assert_eq!(origin.task(), Task::Detect);
            origin.index
        });
        let corners = [b.x1, b.y1, b.x2, b.y2].map(|v| (v * 1e4).round() / 1e4);
        (vehicle, corners)
    };
    plates.plates.iter().map(row).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_plates_of_a_clip_name_the_object_of_their_own_frame() {
    let engine = engine(Script::of(vec![Step::Street(0), Step::Frame(1000, b"b")])).await;
    let asked = async |spec, most| {
        let start = VideoStart {
            detect: Some(pb::DetectSpec {
                filter: Some(pb::BoxFilter {
                    max_results: most,
                    ..pb::BoxFilter::default()
                }),
                ..pb::DetectSpec::default()
            }),
            plates: Some(spec),
            ..start(CLIP)
        };
        let (events, ended) = engine.events(whole(start, CLIP)).await;
        assert!(ended.is_ok(), "{ended:?}");
        events
    };
    // the dog is surer, so the car is the second object that is answered
    let events = asked(plates_of(&["car"]), None).await;
    assert_eq!(plates_on(&events[0]), [(Some(1), ON_CAR)]);
    let photo = engine.pipeline.last();
    assert!(
        photo.plan.detector.is_none(),
        "the picture runs no detector"
    );
    // an object the limit leaves out has no place in the answer, nor has its plate
    let events = asked(plates_of(&["car"]), Some(1)).await;
    assert_eq!(plates_on(&events[0]), []);
    let events = asked(plates_of(&["person"]), None).await;
    assert_eq!(plates_on(&events[0]), []);
    let events = asked(pb::PlatesSpec::default(), None).await;
    assert_eq!(plates_on(&events[0]), [(None, PLATE)]);
    assert_eq!(plates_on(&events[1]), [(None, PLATE)]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_nothing_is_asked_of_gives_the_times_of_its_frames() {
    // the contract wants a task of `Analyze` and not of a clip, and its fake takes this start too
    let engine = engine(Script::of(vec![Step::Frame(0, b"a")])).await;
    let start = VideoStart {
        detect: None,
        ..start(CLIP)
    };
    let (events, ended) = engine.events(whole(start, CLIP)).await;
    assert!(ended.is_ok(), "{ended:?}");
    assert_eq!(words(&events), ["f0", "done"]);
    assert_eq!(frame(&events[0]).outcomes, []);
    assert_eq!(engine.pipeline.photos(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_events_keep_their_order_while_the_photos_do_not() {
    let mut steps = vec![Step::Frame(0, HELD), Step::Track(3)];
    steps.extend((1..10).map(|n| Step::Frame(n * 100, b"quick")));
    steps.insert(6, Step::Track(4));
    let script = Script::of(steps);
    let engine = engine(script.clone()).await;
    let call = engine.events(whole(both(CLIP), CLIP));
    let watch = async {
        // while the first frame is held, no more than the window is taken from the clip: the four in
        // line, one more in the script's channel
        let taken = || script.taken.load(Ordering::SeqCst);
        assert!(within(LIMIT, || taken() > AHEAD).await);
        // time for one too many; a slow host only sees less of it
        tokio::time::sleep(Duration::from_millis(50)).await;
        let taken = taken();
        engine.pipeline.let_go();
        taken
    };
    let ((events, ended), taken) = tokio::join!(call, watch);
    assert!(ended.is_ok(), "{ended:?}");
    assert_eq!(taken, AHEAD + 1, "events taken ahead");
    assert_eq!(
        words(&events),
        [
            "f0", "t3", "f100", "f200", "f300", "f400", "t4", "f500", "f600", "f700", "f800",
            "f900", "done"
        ]
    );
    assert!(engine.pipeline.peak() <= AHEAD);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_frame_that_fails_is_that_frames_status() {
    let steps = vec![
        Step::Frame(0, b"fine"),
        Step::Frame(100, b"stub:fail=internal"),
        Step::Blank(200),
        Step::Frame(300, b"fine"),
    ];
    let engine = engine(Script::of(steps)).await;
    let (events, ended) = engine.events(whole(both(CLIP), CLIP)).await;
    assert!(ended.is_ok(), "{ended:?}");
    assert_eq!(words(&events), ["f0", "f100", "f200", "f300", "done"]);
    for (event, whole) in events.iter().zip([true, false, false, true]) {
        let frame = frame(event);
        assert_eq!(frame.outcomes.len(), 2);
        let detect = &frame.outcomes[0];
        assert_eq!(detect.state(), pb::TaskState::Ok);
        assert_eq!(frame.objects.len(), 1, "the objects are not of the photo");
        let vector = &frame.outcomes[1];
        assert_eq!(vector.task(), Task::EmbedImage);
        assert_eq!(vector.state() == pb::TaskState::Ok, whole);
        assert_eq!(vector.reason.is_empty(), whole, "{vector:?}");
        assert_eq!(frame.embed_frame.is_some(), whole);
    }
    assert_eq!(done(&events).frames_answered_count, 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_that_does_not_arrive_as_announced_is_refused_and_gone() {
    let engine = engine(Script::of(vec![Step::Frame(0, b"a")])).await;
    let begin = || part(Part::Start(start(CLIP)));
    let another = VideoStart {
        source: Some(Source::Upload(ClipUpload {
            size_bytes: i64::try_from(CLIP.len()).expect("small"),
            sha256: sha256(b"another clip"),
        })),
        ..start(CLIP)
    };
    let sequence = Reason::ClipSequence;
    for (what, parts, wanted) in [
        (
            "another checksum",
            whole(another, CLIP),
            Reason::ClipChecksum,
        ),
        (
            "a chunk is missing",
            vec![begin(), chunk(0, &CLIP[..5]), chunk(9, &CLIP[9..]), end()],
            sequence,
        ),
        (
            "the last chunk is missing",
            vec![begin(), chunk(0, &CLIP[..5]), end()],
            sequence,
        ),
        // refused at the byte too many: no `end` follows
        (
            "more bytes than announced",
            vec![begin(), chunk(0, CLIP), chunk(19, b"x")],
            sequence,
        ),
        (
            "an empty chunk",
            vec![begin(), chunk(0, b""), chunk(0, CLIP), end()],
            sequence,
        ),
        ("no end", vec![begin(), chunk(0, CLIP)], sequence),
        (
            "a second start",
            vec![begin(), chunk(0, CLIP), begin(), end()],
            sequence,
        ),
        (
            "a part of nothing",
            vec![begin(), AnalyzeVideoRequest { part: None }],
            Reason::RequestMalformed,
        ),
    ] {
        let (events, ended) = engine.events(parts).await;
        let status = ended.expect_err(what);
        assert_eq!(reason(&status), wanted.as_str(), "{what}");
        assert_eq!(events, [], "{what}");
        engine.expect_nothing_left(what).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_that_cannot_be_met_is_refused_before_a_chunk_is_read() {
    let engine = engine(Script::of(Vec::new())).await;
    let malformed = Reason::RequestMalformed;
    let sized = |size_bytes, sha256: &str| VideoStart {
        source: Some(Source::Upload(ClipUpload {
            size_bytes,
            sha256: sha256.to_owned(),
        })),
        ..start(CLIP)
    };
    let with = |change: fn(&mut VideoStart)| {
        let mut start = start(CLIP);
        change(&mut start);
        start
    };
    let digest = sha256(CLIP);
    for (start, wanted, field) in [
        (with(|s| s.source = None), malformed, "source"),
        (
            with(|s| s.source = Some(Source::Key(pb::FileKey::default()))),
            Reason::TaskNotBuilt,
            "key",
        ),
        (sized(0, &digest), malformed, "upload.size_bytes"),
        (sized(9, &digest[1..]), malformed, "upload.sha256"),
        (sized(9, &digest.to_uppercase()), malformed, "upload.sha256"),
        (
            with(|s| {
                s.detect = None;
                s.plates = Some(plates_of(&["car"]));
            }),
            malformed,
            "plates.vehicle_classes",
        ),
        (
            with(|s| s.plates = Some(plates_of(&["no such class"]))),
            Reason::ClassNameUnknown,
            "plates.vehicle_classes",
        ),
        (
            with(|s| {
                s.detect = None;
                s.tracks = true;
                s.text = Some(pb::TextSpec::default());
            }),
            malformed,
            "tracks",
        ),
        (
            with(|s| {
                s.tracks = true;
                s.track_space = "no such space".to_owned();
            }),
            Reason::SpaceUnknown,
            "track_space",
        ),
        // a space of the engine whose model this one does not have
        (
            with(|s| {
                s.tracks = true;
                s.track_space = "mobileclip2_s2_v2".to_owned();
            }),
            Reason::ModelNotInstalled,
            "track_space",
        ),
        // what the engine would pass over in silence
        (
            with(|s| s.track_space = "pe_core_l14_crop224_v1".to_owned()),
            malformed,
            "track_space",
        ),
        (
            with(|s| filter(s).iou = Some(0.5)),
            Reason::TaskNotBuilt,
            "detect.filter.iou",
        ),
        (
            with(|s| filter(s).class_agnostic = Some(false)),
            Reason::TaskNotBuilt,
            "detect.filter.class_agnostic",
        ),
        (
            with(|s| filter(s).score_min = Some(0.2)),
            Reason::TaskNotBuilt,
            "detect.filter.score_min",
        ),
    ] {
        let what = format!("{start:?}");
        let status = engine.send(vec![part(Part::Start(start))]).await;
        let status = status.expect_err(&what);
        let (reason, at, _) = refusal(&status);
        assert_eq!((&*reason, &*at), (wanted.as_str(), field), "{what}");
    }
    let too_large = sized(200_000_001, &digest);
    let status = engine.send(vec![part(Part::Start(too_large))]).await;
    let status = status.expect_err("too large");
    assert_eq!(reason(&status), Reason::ClipTooLarge.as_str());
    let status = engine.send(vec![chunk(0, CLIP)]).await;
    let (reason, field, _) = refusal(&status.expect_err("no start"));
    assert_eq!((&*reason, &*field), (malformed.as_str(), "start"));
    engine.expect_nothing_left("refused starts").await;
}

fn filter(start: &mut VideoStart) -> &mut pb::BoxFilter {
    let detect = start.detect.get_or_insert_default();
    detect.filter.get_or_insert_default()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_that_finds_no_place_is_refused_before_anything_of_it_is_sent() {
    for (places, wanted) in [
        (1, Reason::QueueFull),
        // half of the places are for another app
        (2, Reason::ClientInFlightLimit),
    ] {
        let steps = vec![Step::Frame(0, b"a"), Step::Hang];
        let script = Script::with(steps, ClipEnd::default(), places);
        let engine = engine(Arc::new(script)).await;
        let (tx, mut answer) = open(&engine, whole(start(CLIP), CLIP)).await;
        answer.message().await.expect("an event").expect("a frame");
        let (silent, nothing) = mpsc::channel(1);
        let mut client = engine.client().await;
        let call = client.analyze_video(app(ReceiverStream::new(nothing)));
        let refused = tokio::time::timeout(LIMIT, call).await;
        let refused = refused.expect("before the start").expect_err("no place");
        assert_eq!(reason(&refused), wanted.as_str(), "{places}");
        drop((tx, answer, silent));
        engine.expect_nothing_left("two clips").await;
    }
}

/// A call whose messages the test sends one by one.
async fn open(
    engine: &Engine,
    parts: Vec<AnalyzeVideoRequest>,
) -> (
    mpsc::Sender<AnalyzeVideoRequest>,
    Streaming<pb::AnalyzeVideoResponse>,
) {
    let (tx, rx) = mpsc::channel(16);
    for part in parts {
        tx.send(part).await.expect("room");
    }
    let mut client = engine.client().await;
    let call = client.analyze_video(app(ReceiverStream::new(rx)));
    let answer = tokio::time::timeout(LIMIT, call).await;
    let answer = answer.expect("in time").expect("a call");
    (tx, answer.into_inner())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_caller_that_leaves_takes_its_clip_with_it() {
    let steps = vec![
        Step::Frame(0, b"quick"),
        Step::Frame(100, b"stub:hold_ms=600000"),
        Step::Hang,
    ];
    let script = Script::of(steps);
    let engine = engine(script.clone()).await;
    // while the clip arrives
    let begun = vec![part(Part::Start(both(CLIP))), chunk(0, &CLIP[..5])];
    let (tx, answer) = open(&engine, begun).await;
    assert!(within(LIMIT, || engine.scratch() == 1).await);
    drop((tx, answer));
    engine.expect_nothing_left("left in the upload").await;
    // while it is looked at, a photo of it in the engine
    let (tx, mut answer) = open(&engine, whole(both(CLIP), CLIP)).await;
    let first = answer.message().await.expect("an event").expect("a frame");
    assert_eq!(words(&[first.event.expect("an event")]), ["f0"]);
    assert!(within(LIMIT, || engine.pipeline.photos() == 2).await);
    assert_eq!(
        (engine.scratch(), script.open.load(Ordering::SeqCst)),
        (1, 1)
    );
    drop((tx, answer));
    engine.expect_nothing_left("left in the middle").await;
    let closed = || script.open.load(Ordering::SeqCst) == 0;
    assert!(within(LIMIT, closed).await, "the clip is still looked at");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_that_fails_part_way_ends_with_a_status_and_no_end() {
    let first = || Step::Frame(0, b"a");
    for (steps, wanted) in [
        (
            vec![first(), Step::Fault(Reason::EngineNotReady)],
            "ENGINE_NOT_READY",
        ),
        (vec![first(), Step::Stop], "ENGINE_FAULT"),
        (vec![Step::Panic], "ENGINE_FAULT"),
    ] {
        let told = steps.len() - 1;
        let engine = engine(Script::of(steps)).await;
        let (events, ended) = engine.events(whole(start(CLIP), CLIP)).await;
        assert_eq!(events.len(), told, "{wanted}");
        assert_eq!(reason(&ended.expect_err(wanted)), wanted);
        engine.expect_nothing_left(wanted).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_deadline_covers_the_upload_and_the_answers() {
    let script = Script::of(vec![Step::Frame(0, b"a"), Step::Hang]);
    let engine = engine(script.clone()).await;
    let timed = async |parts: Vec<AnalyzeVideoRequest>, stays: bool| {
        let (tx, rx) = mpsc::channel(16);
        for part in parts {
            tx.send(part).await.expect("room");
        }
        let kept = stays.then_some(tx);
        let mut request = app(ReceiverStream::new(rx));
        request.set_timeout(Duration::from_millis(500));
        let mut client = engine.client().await;
        let mut answer = client.analyze_video(request).await?.into_inner();
        while answer.message().await?.is_some() {}
        drop(kept);
        Ok::<(), Status>(())
    };
    // a caller that stops sending, then one whose clip never ends
    let begun = vec![part(Part::Start(start(CLIP))), chunk(0, &CLIP[..5])];
    for (parts, stays) in [(begun, true), (whole(start(CLIP), CLIP), false)] {
        let status = tokio::time::timeout(LIMIT, timed(parts, stays)).await;
        let status = status.expect("in time").expect_err("late");
        // the client's own clock may be the first
        let late = [Code::DeadlineExceeded, Code::Cancelled];
        assert!(late.contains(&status.code()), "{status:?}");
        engine.expect_nothing_left("late").await;
    }
    assert!(within(LIMIT, || script.open.load(Ordering::SeqCst) == 0).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_that_stops_ends_its_clips_and_holds_nothing_of_them() {
    let engine = engine(Script::of(vec![Step::Frame(0, b"a"), Step::Hang])).await;
    let (_tx, mut answer) = open(&engine, whole(start(CLIP), CLIP)).await;
    answer.message().await.expect("an event").expect("a frame");
    let desk = engine.desk.clone().expect("a desk");
    let stopped = tokio::time::timeout(LIMIT, desk.finished()).await;
    stopped.expect("the desk stops");
    assert_eq!(engine.scratch(), 0, "at once, not later");
    let status = answer.message().await.expect_err("stopped");
    assert_eq!(reason(&status), Reason::EngineDraining.as_str());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn how_a_clip_ended_is_told_in_the_last_event() {
    let end = ClipEnd {
        decoded: 9,
        next: Some(Duration::from_millis(1500)),
        cut_us: None,
        end_us: 4_000_000,
    };
    let told = async |end: ClipEnd| {
        let engine = engine(Script::ending(vec![Step::Frame(0, b"a")], end)).await;
        let (events, ended) = engine.events(whole(start(CLIP), CLIP)).await;
        ended.expect("a clip");
        done(&events).clone()
    };
    let more = told(end.clone()).await;
    let next = more.next_offset.expect("where to go on");
    assert_eq!(
        (more.truncated, next.seconds, next.nanos),
        (true, 1, 500_000_000)
    );
    assert_eq!(more.cut_short, None);
    let cut = ClipEnd {
        next: None,
        cut_us: Some(2_500_000),
        ..end
    };
    let cut = told(cut).await;
    assert_eq!((cut.truncated, cut.next_offset), (false, None));
    let short = cut.cut_short.expect("a cut");
    assert_eq!(short.reason, Reason::VideoUnreadable.as_str());
    assert_eq!(short.first_missing_offset.expect("a time").seconds, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clips_are_a_task_of_their_own_that_is_off_unless_it_is_switched_on() {
    let word = async |engine: &Engine| {
        let mut client = engine.client().await;
        let said = client.capabilities(app(pb::CapabilitiesRequest {})).await;
        let said = said.expect("an answer").into_inner();
        let mut tasks = said.tasks.into_iter();
        let task = tasks.find(|t| t.task() == Task::AnalyzeVideo);
        (task.expect("the task"), said.limits.expect("limits"))
    };
    let off = Engine::start().await;
    let (task, limits) = word(&off).await;
    assert_eq!((task.served, &*task.reason), (false, "TASK_DISABLED"));
    assert_eq!(limits.video_containers.len(), 0);
    let status = off.send(whole(start(CLIP), CLIP)).await;
    assert_eq!(reason(&status.expect_err("off")), "TASK_DISABLED");
    let folder = off.folder.path().join("clips");
    assert!(!folder.exists(), "an engine without clips makes no folder");
    let on = engine(Script::of(Vec::new())).await;
    let (task, limits) = word(&on).await;
    assert_eq!((task.served, &*task.reason), (true, ""));
    let named = |m: &pb::ModelCapability| m.model.as_ref().is_some_and(|m| m.name == DETECTOR);
    assert!(task.models.iter().any(named), "{:?}", task.models);
    let codecs = ["h264", "hevc", "vp9", "av1"];
    assert_eq!(limits.video_codecs, codecs);
    let containers = ["mp4", "mov", "webm", "matroska"];
    assert_eq!(limits.video_containers, containers);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_stand_in_of_an_engine_without_a_card_reads_a_real_file() {
    let clip = fixture();
    let engine = engine(Arc::new(StubClips::default())).await;
    let start = VideoStart {
        tracks: true,
        ..both(&clip)
    };
    let (events, ended) = engine.events(whole(start, &clip)).await;
    assert!(ended.is_ok(), "{ended:?}");
    assert_eq!(words(&events), ["f0", "f1000", "t1", "done"]);
    assert!(frame(&events[1]).embed_frame.is_some());
}
