//! Real small files through the video service with stand-ins for the card: a decoder that shows each
//! packet's frame in presentation order, and a detector that finds the one object of the scene where the
//! picture, turned as the run was told, has it.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Mutex, mpsc};

use gpu_frame::{CallTurn, OutputTensor};
use gpu_track::dcf::RgbFrame;
use gpu_video::demux::{Packet, PacketSource, StreamInfo};
use gpu_video::session::{
    ColourSpec, DecodedFrame, Decoder, FrameSink, PixelFormat, ReadsDone, Rect,
};
use op_vision_proto::v1beta1::{self as pb, Sampling};
use tokio_stream::StreamExt;

use super::*;
use crate::front::vision::clips::ObjectAsk;
use crate::front::vision::clips::spool::Spool;
use crate::kernels::Resample;
use crate::video::analyser::{AnalyserConfig, DeviceCall, FaceModel, FrontCard};
use crate::video::analysers::{Detectors, EngineAnalysers, PixelsFactory};
use crate::video::device::FileSources;
use crate::video::encoders::GroupEncoder;
use crate::video::models::{DetectorFacts, ModelFactsError};
use crate::video::ring::Lease;
use crate::video::sampling::Geometry;
use crate::video::service::{AnalyseError, Decoders, Deps, Facts, ServiceConfig, Sources};
use crate::video::settings::DetectorInputs;
use crate::video::slots::Admission;
use crate::video::stage::{Answer, Halt, StageError};
use crate::video::test_support::{HostBuf, HostSlots, HostTrack, profile, show, yolo};
use crate::wire::plan::FaceSpec;

const DETECTOR: &str = "yolo";
const ONE: i32 = 1 << 16;
/// Whose clips these are.
const TURN: CallTurn = CallTurn {
    owner: Some([7; 16]),
    class: TurnClass::Interactive,
    delay: None,
};
/// Longer than any clip here takes.
const SOON: Duration = Duration::from_secs(20);

fn fixture(name: &str) -> Vec<u8> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gpu_video/tests/fixtures");
    std::fs::read(folder.join(name)).expect("a fixture")
}

/// The file with `[a, b, c, d]` as the matrix of its track.
fn turned(name: &str, [a, b, c, d]: [i32; 4]) -> Vec<u8> {
    let mut bytes = fixture(name);
    let header = bytes.windows(4).position(|w| w == b"tkhd");
    // after the name: version and flags, then the 40 bytes before the matrix (version 0)
    let matrix = header.expect("a track header") + 4 + 40;
    for (i, value) in [a, b, 0, c, d, 0, 0, 0, 1 << 30].into_iter().enumerate() {
        let at = matrix + 4 * i;
        bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }
    bytes
}

/// How the stand-ins behave, and what they saw.
#[derive(Default)]
struct Scene {
    /// The object in the stored picture, `[x1, y1, x2, y2]` of its width and height.
    stored: [f32; 4],
    /// The packet from which on the decoder fails.
    broken_from: Option<usize>,
    /// The times whose picture cannot be made.
    no_picture: Vec<i64>,
    /// While set, the detector does not answer.
    held: AtomicBool,
    packets: Mutex<usize>,
    /// How the model calls of each run were to be queued.
    turns: Mutex<Vec<Option<CallTurn>>>,
}

/// `[x1, y1, x2, y2]` after a turn clockwise.
fn turn([x1, y1, x2, y2]: [f32; 4], deg: i32) -> [f32; 4] {
    match deg {
        90 => [1.0 - y2, x1, 1.0 - y1, x2],
        180 => [1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1],
        270 => [y1, 1.0 - x2, y2, 1.0 - x1],
        _ => [x1, y1, x2, y2],
    }
}

struct Front {
    scene: Arc<Scene>,
    rotation: i32,
    at_us: i64,
}

impl FrontCard for Front {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(HostSlots::default())
    }

    fn convert(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        self.at_us = frame.pts_us;
        let (w, h) = (
            geometry.shown.width as usize,
            geometry.shown.height as usize,
        );
        into.frame = RgbFrame::new(w, h, vec![90; w * h * 3]).ok();
        Ok(None)
    }

    fn submit(
        &mut self,
        _from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        while self.scene.held.load(Ordering::SeqCst) {
            halt.check()?;
            std::thread::sleep(Duration::from_millis(5));
        }
        let object = turn(self.scene.stored, self.rotation);
        let answers = calls
            .iter()
            .map(|call| Answer::given(Ok(found(object, &call.resamples[0]))));
        Ok(answers.collect())
    }

    fn encode_still(
        &mut self,
        _from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        if self.scene.no_picture.contains(&self.at_us) {
            return Err(AnalyseError("no encoder".into()));
        }
        Ok(vec![0xFF, 0xD8, 0xFF, 0xD9])
    }
}

/// `object` of the frame where the resample `r` puts it on the detector's canvas.
fn found(object: [f32; 4], r: &Resample) -> Vec<OutputTensor> {
    let offset = i64::try_from(r.dst_offset).expect("small");
    let corner = [offset % r.row_stride, offset / r.row_stride];
    let on = |i: usize| corner[i % 2] as f32 + object[i] * r.size[i % 2] as f32;
    yolo(&[[on(0), on(1), on(2), on(3), 0.9, 1.0]])
}

struct Factory(Arc<Scene>);

impl PixelsFactory for Factory {
    type Front = Front;
    type Track = HostTrack;

    fn open(
        &self,
        rotation: i32,
        turn: Option<CallTurn>,
    ) -> Result<(Front, HostTrack), AnalyseError> {
        self.0.turns.lock().expect("turns").push(turn);
        let front = Front {
            scene: Arc::clone(&self.0),
            rotation,
            at_us: 0,
        };
        Ok((front, HostTrack::default()))
    }
}

struct One;

#[tonic::async_trait]
impl Detectors for One {
    fn is_ready(&self, name: &str) -> bool {
        name == DETECTOR
    }

    fn facts(&self, _name: &str) -> Result<DetectorFacts, ModelFactsError> {
        Ok(DetectorFacts {
            input_size: 640,
            labels: vec!["person".into(), "car".into()],
            version: "1".into(),
        })
    }

    fn crop_encoder(&self, name: &str) -> Result<GroupEncoder, String> {
        Err(format!("no encoder {name}"))
    }

    async fn load(&self, _name: &str) -> Result<bool, String> {
        Ok(false)
    }
}

/// Shows the frame of each packet once those before it are in.
struct InOrder {
    info: StreamInfo,
    scene: Arc<Scene>,
    waiting: Vec<i64>,
}

/// More frames than any file here stores ahead of the one shown first.
const REORDER: usize = 4;

impl InOrder {
    fn out(&mut self, most: usize, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        self.waiting.sort_unstable();
        while self.waiting.len() > most {
            let pts_us = self.waiting.remove(0);
            let (width, height) = (self.info.width, self.info.height);
            let frame = DecodedFrame {
                pts_us,
                format: PixelFormat::Nv12,
                coded_width: width,
                coded_height: height,
                display: Rect {
                    left: 0,
                    top: 0,
                    right: width,
                    bottom: height,
                },
                colour: ColourSpec::from_signal([0; 4], height),
                luma_ptr: 1,
                pitch: 512,
                ready_event: 0,
                decode_surfaces: 0,
            };
            show(sink, &frame)?;
        }
        Ok(())
    }
}

impl Decoder for InOrder {
    fn decode(&mut self, packet: &Packet, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        let mut packets = self.scene.packets.lock().expect("packets");
        *packets += 1;
        if self.scene.broken_from.is_some_and(|from| *packets >= from) {
            return Err(VideoError::Bitstream("damaged".into()));
        }
        drop(packets);
        self.waiting.push(packet.pts_us);
        self.out(REORDER, sink)
    }

    fn flush(&mut self, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        self.out(0, sink)
    }

    fn name(&self) -> &'static str {
        "in order"
    }
}

struct Host(Arc<Scene>);

impl Decoders for Host {
    fn create(&self, info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError> {
        Ok(Box::new(InOrder {
            info: info.clone(),
            scene: Arc::clone(&self.0),
            waiting: Vec::new(),
        }))
    }
}

fn config() -> AnalyserConfig {
    AnalyserConfig {
        objects: None,
        faces: FaceModel {
            spec: FaceSpec {
                detector: String::new(),
                input_size: 640,
                recogniser: String::new(),
                batch: 1,
                score_min: 0.5,
                nms: 0.4,
                max_faces: 1,
                coarse: 0,
                tile_side: 0,
                overlap: 0,
                regions: Vec::new(),
            },
        },
        labels: Vec::new(),
        // the product's detector skips frames; one that is answered must not be
        interval: 2,
        faces_interval: 2,
        profile: profile("TargetManagement:\n  probationAge: 1\n"),
        encoders: Arc::default(),
        inputs: DetectorInputs::default(),
    }
}

/// The clips of a service with one slot over the stand-ins, and the folder of its files.
struct Rig {
    clips: VideoClips,
    folder: tempfile::TempDir,
    scene: Arc<Scene>,
}

impl Rig {
    fn over(scene: Scene, sources: Arc<dyn Sources>) -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        let scene = Arc::new(scene);
        let analysers = EngineAnalysers::new(Factory(Arc::clone(&scene)), config(), Arc::new(One));
        let serving = VideoClips::serving(folder.path().display().to_string());
        let service = VideoService::new(
            ServiceConfig {
                admission: Admission::of_clips(1).expect("a slot"),
                media_roots: serving.media_roots,
                idle: serving.idle,
                queue: serving.queue,
                on_run_end: Arc::new(|_| {}),
            },
            Deps {
                sources,
                decoders: Arc::new(Host(Arc::clone(&scene))),
                analysers: Arc::new(analysers),
            },
            Arc::new(|| Facts {
                ready: true,
                ..Facts::default()
            }),
        );
        Self {
            clips: VideoClips::new(service),
            folder,
            scene,
        }
    }

    fn new(scene: Scene) -> Self {
        Self::over(scene, Arc::new(FileSources))
    }

    async fn run(&self, bytes: &[u8], ask: ClipAsk) -> Result<ClipEvents, Refusal> {
        let path = self.folder.path().join("clip");
        std::fs::write(&path, bytes).expect("written");
        let run = tokio::time::timeout(SOON, self.clips.run(Arc::new(path), ask));
        run.await.expect("an answer in time")
    }

    /// Every event of the clip.
    async fn told(&self, bytes: &[u8], ask: ClipAsk) -> Result<Told, Refusal> {
        let mut events = self.run(bytes, ask).await?;
        let mut told = Told::default();
        loop {
            let next = tokio::time::timeout(SOON, events.next()).await;
            match next.expect("an event in time") {
                Some(event) => match event? {
                    ClipEvent::Frame(frame) => told.frames.push(frame),
                    ClipEvent::Track(track) => told.tracks.push(track),
                    ClipEvent::End(end) => assert!(told.end.replace(end).is_none()),
                },
                None => return Ok(told),
            }
        }
    }
}

#[derive(Debug, Default)]
struct Told {
    frames: Vec<ClipFrame>,
    tracks: Vec<pb::TrackEnded>,
    end: Option<ClipEnd>,
}

impl Told {
    fn times(&self) -> Vec<i64> {
        self.frames.iter().map(|frame| frame.at_us / 1000).collect()
    }

    fn end(&self) -> &ClipEnd {
        self.end.as_ref().expect("the end")
    }
}

fn wire(ms: i64) -> prost_types::Duration {
    crate::front::vision::clips::tracks::wire(ms * 1000)
}

/// The frames of `[every, start, end)` in milliseconds.
fn ask([every, start, end]: [Option<i64>; 3], follow: bool) -> ClipAsk {
    ClipAsk {
        sampling: Sampling {
            every: every.map(wire),
            start_offset: start.map(wire),
            end_offset: end.map(wire),
            max_frames: 0,
        },
        most: 1000,
        objects: Some(ObjectAsk {
            model: DETECTOR.to_owned(),
            classes: Vec::new(),
            follow,
            encoder: None,
        }),
        turn: TURN,
        client: "app".to_owned(),
    }
}

const EVERY: [Option<i64>; 3] = [Some(0), None, None];
/// The frames of `vfr_bframes.mp4` in the order they are shown.
const SHOWN: [i64; 28] = [
    0, 33, 66, 100, 233, 266, 300, 333, 466, 500, 533, 566, 700, 733, 766, 800, 933, 966, 1000,
    1033, 1166, 1200, 1233, 1266, 1400, 1433, 1466, 1500,
];

#[tokio::test(flavor = "multi_thread")]
async fn the_picked_frames_of_a_file_with_b_frames_come_in_time_order() {
    let rig = Rig::new(Scene::default());
    let bytes = fixture("vfr_bframes.mp4");
    let told = rig.told(&bytes, ask(EVERY, false)).await.expect("a clip");
    assert_eq!(told.times(), SHOWN);
    assert_eq!(told.frames[1].at_us, 33_333, "as the file has it");
    assert_eq!(told.frames[0].size, (320, 240));
    assert_eq!((told.end().decoded, told.end().next), (28, None));
    assert_eq!(told.tracks, []);
    // the detector runs in the turn of the caller, not of a video of the product
    let turns = std::mem::take(&mut *rig.scene.turns.lock().expect("turns"));
    assert_eq!(turns, [Some(TURN)]);
    // every 400 ms from 250 ms on: the frame shown at 250, 650, 1050 and 1450
    let some = ask([Some(400), Some(250), None], false);
    let told = rig.told(&bytes, some).await.expect("a clip");
    assert_eq!(told.times(), [233, 566, 1033, 1433]);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_file_is_read_no_further_than_the_range_needs() {
    let rig = Rig::new(Scene::default());
    let bytes = fixture("vfr_bframes.mp4");
    let early = ask([Some(0), Some(100), Some(300)], true);
    let told = rig.told(&bytes, early).await.expect("a clip");
    assert_eq!(told.times(), [100, 233, 266]);
    let read = std::mem::take(&mut *rig.scene.packets.lock().expect("packets"));
    assert_eq!(read, 6, "the packets up to the one shown at 233 ms");
    // the second key frame is at 800 ms: nothing before it is read
    let late = ask([Some(0), Some(800), Some(940)], true);
    let told = rig.told(&bytes, late).await.expect("a clip");
    assert_eq!(told.times(), [800, 933]);
    assert_eq!(*rig.scene.packets.lock().expect("packets"), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turned_or_mirrored_clip_gives_the_boxes_of_the_picture_as_it_is_shown() {
    /// Where the object is on the screen, whatever the file does to show it so.
    const ON_SCREEN: [f32; 4] = [0.1, 0.2, 0.3, 0.6];
    let flipped = |[x1, y1, x2, y2]: [f32; 4]| [1.0 - x2, y1, 1.0 - x1, y2];
    // the matrix, its turn clockwise, and whether left and right are swapped after it
    for (matrix, deg, mirror) in [
        ([ONE, 0, 0, ONE], 0, false),
        ([0, ONE, -ONE, 0], 90, false),
        ([-ONE, 0, 0, -ONE], 180, false),
        ([0, -ONE, ONE, 0], 270, false),
        ([-ONE, 0, 0, ONE], 0, true),
        ([0, ONE, ONE, 0], 90, true),
    ] {
        let before = if mirror {
            flipped(ON_SCREEN)
        } else {
            ON_SCREEN
        };
        let rig = Rig::new(Scene {
            stored: turn(before, (360 - deg) % 360),
            ..Scene::default()
        });
        let bytes = turned("vfr_bframes.mp4", matrix);
        let what = format!("{deg} {mirror}");
        let told = rig.told(&bytes, ask([None; 3], true)).await.expect(&what);
        assert_eq!(told.times(), [0, 1000], "{what}");
        let near = |b: Option<pb::Box>| {
            let b = b.expect("a box");
            let sides = [b.x1, b.y1, b.x2, b.y2];
            let near = sides
                .iter()
                .zip(ON_SCREEN)
                .all(|(a, b)| (a - b).abs() < 0.02);
            assert!(near, "{what}: {sides:?}");
        };
        for frame in &told.frames {
            let on_its_side = deg % 180 != 0;
            let size = if on_its_side { (240, 320) } else { (320, 240) };
            assert_eq!(frame.size, size, "{what}");
            let [object] = frame.objects.as_slice() else {
                panic!("{what}: {:?}", frame.objects)
            };
            near(object.detection.as_ref().expect("an object").r#box);
            // a picture whose sides are still to be swapped says so
            let picture = frame.picture.as_ref().expect("a picture");
            let exif = picture.windows(6).any(|w| w == b"Exif\0\0");
            assert_eq!(exif, mirror, "{what}");
        }
        assert_eq!(told.tracks.len(), 1, "{what}");
        near(told.tracks[0].best_box);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_tracker_looks_at_the_frames_between_the_answered_ones() {
    let rig = Rig::new(Scene {
        stored: [0.4, 0.4, 0.6, 0.6],
        ..Scene::default()
    });
    let told = rig
        .told(&fixture("vfr_bframes.mp4"), ask([None; 3], true))
        .await
        .expect("a clip");
    assert_eq!(told.times(), [0, 1000]);
    let numbers = |i: usize| told.frames[i].objects[0].track_number;
    // on its first frame the tracker has not confirmed the object yet (`TrackedDetection.track_number`)
    assert_eq!((numbers(0), numbers(1)), (0, 1));
    let [track] = told.tracks.as_slice() else {
        panic!("{:?}", told.tracks)
    };
    assert_eq!((track.track_number, track.class_name.as_str()), (1, "car"));
    // the detector looks at every third frame: the number is given at its second look, the fourth frame
    assert_eq!(track.start_offset, Some(wire(100)));
    assert_eq!(track.end_offset, Some(wire(1500)));
    assert!(track.frame_count > 9, "{}", track.frame_count);
    assert_eq!(track.appearance, None);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_clip_that_breaks_off_says_where() {
    // the file ends early: the first frame it lacks is known before the decoder starts
    let whole = fixture("bf2_30fps.mp4");
    let rig = Rig::new(Scene::default());
    let told = rig.told(&whole, ask(EVERY, true)).await.expect("whole");
    let every = told.times();
    assert_eq!(told.end().cut_us, None);
    let told = rig.told(&whole[..2700], ask(EVERY, true)).await;
    let told = told.expect("a cut file");
    let missing = told.end().cut_us.expect("a cut") / 1000;
    let before: Vec<i64> = every.iter().copied().filter(|&at| at < missing).collect();
    assert_eq!(told.times(), before);
    assert!(before.len() > 1 && before.len() < every.len());
    // the bytes are there and the decoder fails on them from the tenth packet on
    let rig = Rig::new(Scene {
        broken_from: Some(10),
        ..Scene::default()
    });
    let told = rig
        .told(&fixture("vfr_bframes.mp4"), ask(EVERY, false))
        .await;
    let told = told.expect("a damaged file");
    let last = told.times().last().copied().expect("frames");
    let missing = told.end().cut_us.expect("a cut") / 1000;
    let after = SHOWN.iter().copied().find(|&at| at > last);
    assert_eq!(Some(missing), after);
    assert_eq!(told.end().next, None);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_frame_whose_picture_fails_is_told_without_one() {
    let rig = Rig::new(Scene {
        stored: [0.4, 0.4, 0.6, 0.6],
        no_picture: vec![1_000_000],
        ..Scene::default()
    });
    let told = rig
        .told(&fixture("vfr_bframes.mp4"), ask([None; 3], false))
        .await
        .expect("a clip");
    assert_eq!(told.times(), [0, 1000]);
    let made: Vec<bool> = told.frames.iter().map(|f| f.picture.is_some()).collect();
    assert_eq!(made, [true, false]);
    assert_eq!(told.frames[1].objects.len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn events_that_are_let_go_of_free_the_slot() {
    let rig = Rig::new(Scene {
        held: AtomicBool::new(true),
        ..Scene::default()
    });
    let bytes = fixture("vfr_bframes.mp4");
    let events = rig.run(&bytes, ask(EVERY, false)).await.expect("a run");
    let running = |count: u32| {
        let service = rig.clips.service.clone();
        async move {
            let until = tokio::time::Instant::now() + SOON;
            while service.running() != count && tokio::time::Instant::now() < until {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(service.running(), count);
        }
    };
    running(1).await;
    drop(events);
    running(0).await;
    assert!(*rig.scene.packets.lock().expect("packets") < 28);
}

/// A file that is only its facts.
struct Paper(ClipFacts);

impl PacketSource for Paper {
    fn info(&self) -> &StreamInfo {
        unreachable!("a refused clip is not decoded")
    }

    fn seek(&mut self, _t_s: f64) -> f64 {
        0.0
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        Ok(None)
    }

    fn clip_facts(&mut self) -> Result<ClipFacts, VideoError> {
        Ok(self.0.clone())
    }
}

struct Stated(ClipFacts);

impl Sources for Stated {
    fn open(&self, _path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
        Ok(Box::new(Paper(self.0.clone())))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_clip_no_answer_could_be_right_for_is_refused_before_it_is_decoded() {
    let rig = Rig::new(Scene::default());
    let reason = async |rig: &Rig, bytes: &[u8]| {
        let told = rig.told(bytes, ask([None; 3], false)).await;
        told.expect_err("refused").reason()
    };
    let slanted = [56_756, 32_768, -32_768, 56_756];
    let slanted = turned("vfr_bframes.mp4", slanted);
    assert_eq!(reason(&rig, &slanted).await, Reason::VideoUnreadable);
    assert_eq!(reason(&rig, &[0x11; 5000]).await, Reason::VideoUnreadable);
    assert_eq!(reason(&rig, b"").await, Reason::VideoUnreadable);
    assert_eq!(reason(&rig, &fixture("vp8.webm")).await, Reason::VideoCodec);
    let head = fixture("vfr_bframes.mp4");
    assert_eq!(reason(&rig, &head[..200]).await, Reason::VideoUnreadable);
    let facts = |end_us| ClipFacts {
        orientation: Some(Orientation::default()),
        frames: vec![0],
        end_us,
        missing_us: None,
    };
    let long = Rig::over(Scene::default(), Arc::new(Stated(facts(3_600_000_001))));
    assert_eq!(reason(&long, b"").await, Reason::ClipTooLarge);
}

#[test]
fn each_way_a_run_fails_is_told_by_its_reason() {
    let told = |status: Status| refused(&status).reason();
    for (status, wanted) in [
        (Status::resource_exhausted("full"), Reason::QueueFull),
        (
            Status::unavailable(format!("{CARD_BUSY}: no room")),
            Reason::MemoryBudget,
        ),
        (Status::unavailable("draining"), Reason::EngineNotReady),
        (
            Status::failed_precondition("model_not_loaded: yolo"),
            Reason::EngineNotReady,
        ),
        (
            Status::failed_precondition("too_many_detectors: yolo would be detector 9"),
            Reason::TaskDisabled,
        ),
        (
            Status::failed_precondition("tracker_profile_refused: no group"),
            Reason::TaskDisabled,
        ),
        (
            Status::invalid_argument("object_model_not_detect: yolo is a pose model"),
            Reason::ModelUnknown,
        ),
        (
            Status::invalid_argument("object_model_unreadable: no manifest"),
            Reason::ModelNotInstalled,
        ),
        (
            Status::invalid_argument("crop_encoder_unreadable: no manifest"),
            Reason::ModelNotInstalled,
        ),
        (
            Status::invalid_argument("path is not under a media mount"),
            Reason::EngineFault,
        ),
        (Status::deadline_exceeded("slow"), Reason::Deadline),
        (Status::internal("a bug"), Reason::EngineFault),
    ] {
        assert_eq!(told(status), wanted);
    }
}

#[test]
fn a_mirrored_picture_carries_the_orientation_the_engine_reads() {
    let mut plain = vec![0xFF, 0xD8];
    let mut frame = vec![0xFF, 0xC0, 0, 17, 8, 0, 64, 0, 96, 3];
    frame.extend([1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    plain.extend(frame);
    plain.extend([0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0, 0]);
    let orientation = |bytes: &[u8]| crate::jpeg_header::jpeg_header(bytes).orientation;
    assert_eq!(orientation(&plain), 1);
    assert_eq!(orientation(&mirrored(&plain)), 2);
}

/// Files whose read does not end before the test says so.
struct Slow {
    entered: Arc<AtomicUsize>,
    go: Mutex<mpsc::Receiver<()>>,
}

impl Sources for Slow {
    fn open(&self, _path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
        self.entered.fetch_add(1, Ordering::SeqCst);
        // closed: every read goes on; the bound ends a test that failed
        let _ = self.go.lock().expect("go").recv_timeout(SOON);
        Err(VideoError::NoVideo("nothing in it".into()))
    }
}

async fn soon(what: &str, is: impl Fn() -> bool) {
    let until = tokio::time::Instant::now() + SOON;
    while !is() {
        assert!(tokio::time::Instant::now() < until, "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_read_whose_caller_left_keeps_its_place_and_its_file_until_it_ends() {
    use sha2::{Digest, Sha256};
    let folder = tempfile::tempdir().expect("a folder");
    let spool = Spool::open(folder.path(), 100).expect("a spool");
    let digest: String = Sha256::digest(b"a clip")
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let file = || -> ClipFile {
        let mut upload = spool.begin("app", 6).expect("room");
        upload.write(0, b"a clip").expect("written");
        Arc::new(upload.finish(&digest).expect("whole"))
    };
    let entered = Arc::new(AtomicUsize::new(0));
    let (go, held) = mpsc::channel();
    let slow = Slow {
        entered: Arc::clone(&entered),
        go: Mutex::new(held),
    };
    let clips = Arc::new(Rig::over(Scene::default(), Arc::new(slow)).clips);
    let run = || {
        let (clips, file) = (Arc::clone(&clips), file());
        tokio::spawn(async move { clips.run(file, ask([None; 3], false)).await.err() })
    };
    let first: Vec<_> = (0..READS).map(|_| run()).collect();
    soon("the first reads", || {
        entered.load(Ordering::SeqCst) == READS
    })
    .await;
    for call in first {
        call.abort();
        assert!(call.await.expect_err("aborted").is_cancelled());
    }
    let last = run();
    // time for a read too many; a slow host only sees less of it
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(entered.load(Ordering::SeqCst), READS);
    assert_eq!(
        spool.held(),
        6 * (READS as u64 + 1),
        "the files are still read"
    );
    drop(go);
    let refused = last.await.expect("no panic").expect("nothing in it");
    assert_eq!(refused.reason(), Reason::VideoUnreadable);
    soon("the files go", || spool.held() == 0).await;
    let left = std::fs::read_dir(folder.path())
        .expect("the folder")
        .count();
    assert_eq!(left, 0);
}
