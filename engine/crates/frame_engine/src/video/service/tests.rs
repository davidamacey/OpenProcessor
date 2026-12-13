use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpu_video::demux::{Packet, PacketSource, StreamInfo, VideoCodec};
use gpu_video::session::{
    ColourSpec, DecodedFrame, Decoder, FrameSink, PixelFormat, ReadsDone, Rect,
};
use gpu_video::{Refusal as VideoRefusal, VideoError};
use tokio_stream::StreamExt;
use tonic::Code;

use super::*;
use crate::video::metrics::{DecodeTotals, StageClock};
use crate::video::proto::{StatusRequest, Still, WindowEnd};
use crate::video::ring::RingCloser;
use crate::video::sampling::{
    FrameObs, Geometry, Source, StillOutcome, StillSchedule, frame_geometry,
};
use crate::video::stage::{
    DecodeStage, EndOfStream, Halt, Next, POLL, StageError, StagePair, TrackStage,
};

const ROOT: &str = "/data/store";

// -- stubs -------------------------------------------------------------------------------------

/// A source of `seconds` of video at `fps`, a key frame every `key_every_s`; no file.
struct StubSource {
    info: StreamInfo,
    packets: Vec<Packet>,
    next: usize,
    seeks: Arc<Mutex<Vec<f64>>>,
    /// The packet whose read fails, as a sample past the end of a cut-off file does.
    fail_at: Option<usize>,
}

impl StubSource {
    fn new(seconds: u32, fps: u32, key_every_s: u32, width: u32, height: u32) -> Self {
        let packets: Vec<Packet> = (0..seconds * fps)
            .map(|i| Packet {
                data: vec![0; 4],
                pts_us: i64::from(i) * 1_000_000 / i64::from(fps),
                key: i % (key_every_s * fps) == 0,
                discontinuity: false,
            })
            .collect();
        Self {
            info: StreamInfo {
                codec: VideoCodec::H264,
                width,
                height,
                duration_s: f64::from(seconds),
                samples: packets.len(),
                start_s: 0.0,
            },
            packets,
            next: 0,
            seeks: Arc::default(),
            fail_at: None,
        }
    }
}

impl PacketSource for StubSource {
    fn info(&self) -> &StreamInfo {
        &self.info
    }

    fn seek(&mut self, t_s: f64) -> f64 {
        self.seeks.lock().unwrap().push(t_s);
        let target = (t_s * 1e6) as i64;
        self.next = self
            .packets
            .iter()
            .rposition(|p| p.key && p.pts_us <= target)
            .unwrap_or(0);
        self.packets[self.next].discontinuity = self.next != 0;
        self.packets[self.next].pts_us as f64 / 1e6
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let at = self.next;
        self.next += 1;
        if self.fail_at == Some(at) {
            return Err(VideoError::SampleTable(
                "a sample lies past the end of the file".into(),
            ));
        }
        Ok(self.packets.get(at).cloned())
    }
}

/// How the stub file at a path behaves.
#[derive(Clone)]
enum File {
    Video {
        seconds: u32,
        fps: u32,
        key_every_s: u32,
        width: u32,
        height: u32,
    },
    OpenFails(fn() -> VideoError),
    /// Five seconds at 2 frames a second whose file ends before packet `at`.
    CutOff {
        at: usize,
    },
}

struct StubSources {
    files: BTreeMap<String, File>,
    seeks: Arc<Mutex<Vec<f64>>>,
    /// The files opened.
    opens: Arc<AtomicUsize>,
}

impl Sources for StubSources {
    fn open(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        match self.files.get(path.to_str().expect("utf-8 path")) {
            Some(File::Video {
                seconds,
                fps,
                key_every_s,
                width,
                height,
            }) => {
                let mut source = StubSource::new(*seconds, *fps, *key_every_s, *width, *height);
                source.seeks = Arc::clone(&self.seeks);
                Ok(Box::new(source))
            }
            Some(File::CutOff { at }) => {
                let mut source = StubSource::new(5, 2, 2, 1920, 1080);
                source.fail_at = Some(*at);
                Ok(Box::new(source))
            }
            Some(File::OpenFails(make)) => Err(make()),
            None => Err(VideoError::Container("no such stub file".into())),
        }
    }
}

/// One frame per packet. A packet whose number is `fail_at` makes the decoder fail with a
/// bitstream error, from `fail_from` on every packet does; the one at `damaged_at` is a picture
/// the card reports as failed (no frame, one counted error, no error returned).
struct StubDecoder {
    fail_at: Option<usize>,
    fail_from: Option<usize>,
    damaged_at: Option<usize>,
    seen: usize,
    info: StreamInfo,
}

impl Decoder for StubDecoder {
    fn decode(&mut self, packet: &Packet, sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        self.seen += 1;
        if self.fail_at == Some(self.seen) || self.fail_from.is_some_and(|n| self.seen >= n) {
            return Err(VideoError::Bitstream("the stub stream is damaged".into()));
        }
        if self.damaged_at == Some(self.seen) {
            sink.decode_errors(1);
            return Ok(());
        }
        sink.frame(&DecodedFrame {
            pts_us: packet.pts_us,
            format: PixelFormat::Nv12,
            coded_width: self.info.width,
            coded_height: self.info.height,
            display: Rect {
                left: 0,
                top: 0,
                right: self.info.width,
                bottom: self.info.height,
            },
            colour: ColourSpec::from_signal([0; 4], self.info.height),
            luma_ptr: 1,
            pitch: 2048,
            ready_event: 0,
            decode_surfaces: 0,
        })?;
        Ok(())
    }

    fn flush(&mut self, _sink: &mut dyn FrameSink) -> Result<(), VideoError> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        "stub"
    }
}

#[derive(Default)]
struct StubDecoders {
    fail_at: Option<usize>,
    fail_from: Option<usize>,
    damaged_at: Option<usize>,
    unsupported: bool,
}

impl Decoders for StubDecoders {
    fn create(&self, info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError> {
        if self.unsupported {
            return Err(VideoError::Unsupported("video codec ProRes".into()));
        }
        Ok(Box::new(StubDecoder {
            fail_at: self.fail_at,
            fail_from: self.fail_from,
            damaged_at: self.damaged_at,
            seen: 0,
            info: info.clone(),
        }))
    }
}

/// A person who stays in the middle of the displayed frame and is tracked as target 7: the decode
/// side numbers the frames and decides the stills, the track side hands each frame on.
struct StubDecode {
    frames: Arc<AtomicUsize>,
    /// Panics on the first frame, as a bug in the tracker or a model would.
    panics: bool,
    container: FrameSize,
    rotation: i32,
    schedule: StillSchedule,
    tx: crossbeam_channel::Sender<Next>,
    shown: u64,
    pending: u32,
    last_error: Option<VideoError>,
    clock: StageClock,
}

impl FrameSink for StubDecode {
    fn decode_errors(&mut self, count: u32) {
        self.pending += count;
    }

    fn frame(&mut self, frame: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        assert!(!self.panics, "the stub analyser's bug");
        if frame.pts_us < 0 {
            return Ok(None);
        }
        self.frames.fetch_add(1, Ordering::SeqCst);
        self.shown += 1;
        let t_s = frame.pts_us as f64 / 1e6;
        let d = frame.display;
        let geometry = frame_geometry(
            (d.left, d.top, d.right, d.bottom),
            self.container,
            self.rotation,
        );
        let (w, h) = (geometry.shown.width as f32, geometry.shown.height as f32);
        let (still, jpeg) = if self.schedule.due(t_s, true) {
            self.schedule.taken(t_s);
            (StillOutcome::Encoded, vec![0xFF, 0xD8, 0xFF, 0xD9])
        } else {
            (StillOutcome::None, Vec::new())
        };
        let obs = FrameObs {
            t_s,
            size: geometry.shown,
            inferred: true,
            objects: vec![ObjectObs {
                target_id: Some(7),
                parent_target_id: None,
                source: Source::Objects,
                class_id: 0,
                left: w / 2.0,
                top: h / 2.0,
                width: w / 2.0,
                height: h / 2.0,
                confidence: 0.9,
            }],
            terminated: Vec::new(),
            decode_errors: std::mem::take(&mut self.pending),
            ..FrameObs::default()
        };
        self.tx
            .send(Next::Frame { obs, still, jpeg })
            .map_err(|_| VideoError::Sink("the track side is gone".into()))?;
        Ok(None)
    }
}

impl DecodeStage for StubDecode {
    fn lose(&mut self, error: VideoError) {
        self.pending += 1;
        self.last_error = Some(error);
    }

    fn frames_shown(&self) -> u64 {
        self.shown
    }

    fn end(&mut self) -> Result<(), StageError> {
        let end = EndOfStream {
            trailing_errors: std::mem::take(&mut self.pending),
            last_error: self.last_error.take(),
        };
        self.tx.send(Next::End(end)).map_err(|_| StageError::Halted)
    }

    fn closer(&self) -> RingCloser {
        RingCloser::new(|| {})
    }

    fn clock(&mut self) -> &mut StageClock {
        &mut self.clock
    }

    fn totals(&self) -> DecodeTotals {
        DecodeTotals {
            clock: self.clock.clone(),
            frames: self.shown,
            ..DecodeTotals::default()
        }
    }
}

struct StubTrack {
    clock: StageClock,
    rx: crossbeam_channel::Receiver<Next>,
    halt: Halt,
}

impl TrackStage for StubTrack {
    fn next(&mut self) -> Result<Next, StageError> {
        loop {
            match self.rx.recv_timeout(POLL) {
                Ok(next) => return Ok(next),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => self.halt.check()?,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    return Err(StageError::Halted);
                }
            }
        }
    }

    fn closer(&self) -> RingCloser {
        RingCloser::new(|| {})
    }

    fn clock(&mut self) -> &mut StageClock {
        &mut self.clock
    }
}

/// The object detectors the stub holds: `served` serve calls, `NOT_DETECT` serves too but is a
/// segmentation model; every `load_model` adds one, up to the bound the engine has.
struct StubAnalysers {
    labels: Vec<String>,
    frames: Arc<AtomicUsize>,
    served: Mutex<Vec<String>>,
}

const NOT_DETECT: &str = "segmenter";
const DETECTOR: &str = "yolo";
const MAX_DETECTORS: usize = 8;

#[tonic::async_trait]
impl Analysers for StubAnalysers {
    fn check_tasks(&self, request: &AnalyseRequest) -> Result<(), TaskRefusal> {
        if !request.run_objects {
            return Ok(());
        }
        let name = &request.object_model;
        if name == NOT_DETECT {
            return Err(TaskRefusal::Invalid(format!(
                "object_model_not_detect: {name}"
            )));
        }
        if !self.served.lock().expect("served").contains(name) {
            return Err(TaskRefusal::Precondition(format!(
                "model_not_loaded: {name}"
            )));
        }
        Ok(())
    }

    async fn load_model(&self, name: &str) -> Result<bool, TaskRefusal> {
        if name == NOT_DETECT {
            return Err(TaskRefusal::Invalid(format!(
                "object_model_not_detect: {name}"
            )));
        }
        let mut served = self.served.lock().expect("served");
        if served.iter().any(|n| n == name) {
            return Ok(false);
        }
        if served.len() >= MAX_DETECTORS {
            return Err(TaskRefusal::Precondition(format!(
                "too_many_detectors: {name}"
            )));
        }
        served.push(name.to_owned());
        Ok(true)
    }

    fn create(&self, request: &AnalyseRequest, run: RunContext) -> Result<StagePair, StageError> {
        let (tx, rx) = crossbeam_channel::bounded(4);
        Ok(StagePair {
            decode: Box::new(StubDecode {
                frames: Arc::clone(&self.frames),
                panics: request.path.ends_with("panics.mp4"),
                container: run.container,
                rotation: request.rotation_deg,
                schedule: StillSchedule::new(request.sample_every_s, request.max_stills),
                tx,
                shown: 0,
                pending: 0,
                last_error: None,
                clock: StageClock::default(),
            }),
            track: Box::new(StubTrack {
                clock: StageClock::default(),
                rx,
                halt: run.halt,
            }),
        })
    }

    fn labels(&self, request: &AnalyseRequest) -> Vec<String> {
        if request.run_objects {
            self.labels.clone()
        } else {
            Vec::new()
        }
    }

    fn max_shadow_tracking_age(&self, _request: &AnalyseRequest) -> u32 {
        51
    }

    fn track_vectors(&self, _request: &AnalyseRequest) -> Result<TrackVectors, String> {
        Ok(TrackVectors::default())
    }
}

struct Rig {
    service: VideoService,
    seeks: Arc<Mutex<Vec<f64>>>,
    frames: Arc<AtomicUsize>,
    opens: Arc<AtomicUsize>,
}

fn rig_with(files: &[(&str, File)], decoders: StubDecoders, slots: u32, queue: usize) -> Rig {
    let seeks = Arc::new(Mutex::new(Vec::new()));
    let frames = Arc::new(AtomicUsize::new(0));
    let opens = Arc::new(AtomicUsize::new(0));
    let deps = Deps {
        sources: Arc::new(StubSources {
            files: files
                .iter()
                .map(|(p, f)| ((*p).to_owned(), f.clone()))
                .collect(),
            seeks: Arc::clone(&seeks),
            opens: Arc::clone(&opens),
        }),
        decoders: Arc::new(decoders),
        analysers: Arc::new(StubAnalysers {
            labels: vec!["person".into(), "car".into()],
            frames: Arc::clone(&frames),
            served: Mutex::new(vec![DETECTOR.into()]),
        }),
    };
    let service = VideoService::new(
        ServiceConfig {
            slots,
            fresh_slots: 0,
            media_roots: vec![ROOT.into()],
            idle: Duration::from_secs(5),
            queue,
            on_run_end: crate::video::metrics::log_sink(),
        },
        deps,
        Arc::new(|| Facts {
            ready: true,
            gpu_name: "stub card".into(),
            registry_ok: true,
            ..Facts::default()
        }),
    )
    .expect("slot counts");
    Rig {
        service,
        seeks,
        frames,
        opens,
    }
}

fn clip(seconds: u32, width: u32, height: u32) -> File {
    File::Video {
        seconds,
        fps: 2,
        key_every_s: 2,
        width,
        height,
    }
}

fn rig(files: &[(&str, File)]) -> Rig {
    rig_with(
        files,
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        2,
        16,
    )
}

fn request(path: &str) -> AnalyseRequest {
    AnalyseRequest {
        video_ref: format!("ref-{path}"),
        path: path.into(),
        sample_every_s: 1.0,
        duration_s: 5.0,
        frame_rate: 2.0,
        want_faces: true,
        tasks_version: TASKS_VERSION,
        run_objects: true,
        object_model: DETECTOR.into(),
        ..AnalyseRequest::default()
    }
}

async fn collect(rig: &Rig, request: AnalyseRequest) -> Result<Vec<AnalyseEvent>, Status> {
    let mut stream = VideoEngine::analyse(&rig.service, Request::new(request))
        .await?
        .into_inner();
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
    }
    Ok(events)
}

fn stills(events: &[AnalyseEvent]) -> Vec<&Still> {
    events
        .iter()
        .filter_map(|e| match &e.event {
            Some(analyse_event::Event::Still(s)) => Some(s),
            _ => None,
        })
        .collect()
}

fn windows(events: &[AnalyseEvent]) -> Vec<&WindowEnd> {
    events
        .iter()
        .filter_map(|e| match &e.event {
            Some(analyse_event::Event::WindowEnd(w)) => Some(w),
            _ => None,
        })
        .collect()
}

fn refusal_code(events: &[AnalyseEvent]) -> RefusalCode {
    assert_eq!(events.len(), 1, "a refusal is the only event: {events:?}");
    match &events[0].event {
        Some(analyse_event::Event::Refusal(r)) => RefusalCode::try_from(r.code).expect("a code"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

const VIDEO: &str = "/data/store/a.mp4";

// -- the run ------------------------------------------------------------------------------------

#[tokio::test]
async fn a_video_streams_its_stills_then_a_last_window_with_its_tracks() {
    let rig = rig(&[(VIDEO, clip(5, 1920, 1080))]);
    let events = collect(&rig, request(VIDEO)).await.expect("the call");
    assert_eq!(stills(&events).len(), 5);
    let w = windows(&events);
    assert_eq!(w.len(), 1);
    assert!(w[0].done);
    assert_eq!(w[0].counters.as_ref().expect("counters").decoder, "stub");
    assert_eq!(
        w[0].tracks.len(),
        1,
        "the one target ends in the last window"
    );
    assert_eq!(w[0].tracks[0].class_name, "person");
    assert_eq!(rig.frames.load(Ordering::SeqCst), 10);
    assert_eq!(rig.service.status().slots_free, 2, "the slot is back");
}

#[tokio::test]
async fn rotation_turns_the_still_and_its_boxes() {
    let rig = rig(&[(VIDEO, clip(2, 1920, 1080))]);
    let mut req = request(VIDEO);
    req.rotation_deg = 90;
    let events = collect(&rig, req).await.expect("the call");
    let first = stills(&events)[0];
    assert_eq!((first.width, first.height), (1080, 1920));
    let b = first.objects[0].r#box.expect("a box");
    assert_eq!((b.x1, b.y1, b.x2, b.y2), (0.5, 0.5, 1.0, 1.0));
}

#[tokio::test]
async fn a_container_size_on_the_same_grid_crops_the_shown_frame() {
    // set V's GoPro clips: coded 864x480, the sample entry says 854x480
    let rig = rig(&[(
        VIDEO,
        File::Video {
            seconds: 2,
            fps: 2,
            key_every_s: 2,
            width: 854,
            height: 480,
        },
    )]);
    let seeks = Arc::clone(&rig.seeks);
    let events = collect(&rig, request(VIDEO)).await.expect("the call");
    assert!(seeks.lock().unwrap().is_empty());
    assert_eq!(
        (stills(&events)[0].width, stills(&events)[0].height),
        (854, 480)
    );
}

#[tokio::test]
async fn a_resume_seeks_to_the_key_frame_at_or_before_the_asked_time() {
    let rig = rig(&[(VIDEO, clip(8, 1920, 1080))]);
    let mut req = request(VIDEO);
    req.start_s = 5.0;
    let events = collect(&rig, req).await.expect("the call");
    assert_eq!(*rig.seeks.lock().unwrap(), vec![5.0]);
    // key frames every 2 s: the run starts at 4 s, so the first still is at or before 5 s
    let first = stills(&events)[0].t_s;
    assert!((first - 4.0).abs() < 1e-9, "{first}");
    assert!(windows(&events)[0].done);
    assert_eq!(
        rig.frames.load(Ordering::SeqCst),
        8,
        "frames 4 s to 8 s only"
    );
}

#[tokio::test]
async fn no_seek_is_made_from_the_start() {
    let rig = rig(&[(VIDEO, clip(2, 1920, 1080))]);
    collect(&rig, request(VIDEO)).await.expect("the call");
    assert!(rig.seeks.lock().unwrap().is_empty());
}

// -- refusals -----------------------------------------------------------------------------------

#[tokio::test]
async fn an_unreadable_container_is_video_unreadable() {
    let rig = rig(&[(
        VIDEO,
        File::OpenFails(|| VideoError::Container("no moov".into())),
    )]);
    assert_eq!(
        refusal_code(&collect(&rig, request(VIDEO)).await.expect("call")),
        RefusalCode::VideoUnreadable
    );
}

#[tokio::test]
async fn no_video_stream_is_a_codec_refusal_when_registration_read_a_video_and_unreadable_when_it_did_not()
 {
    let rig = rig(&[(
        VIDEO,
        File::OpenFails(|| VideoError::NoVideo("a chapter track only".into())),
    )]);
    assert_eq!(
        refusal_code(&collect(&rig, request(VIDEO)).await.expect("call")),
        RefusalCode::VideoCodec
    );
    let mut blind = request(VIDEO);
    blind.duration_s = 0.0;
    blind.frame_rate = 0.0;
    assert_eq!(
        refusal_code(&collect(&rig, blind).await.expect("call")),
        RefusalCode::VideoUnreadable
    );
}

#[tokio::test]
async fn a_codec_the_card_lacks_is_video_codec_before_any_frame() {
    let rig = rig_with(
        &[(VIDEO, clip(2, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: true,
            ..StubDecoders::default()
        },
        2,
        16,
    );
    assert_eq!(
        refusal_code(&collect(&rig, request(VIDEO)).await.expect("call")),
        RefusalCode::VideoCodec
    );
    assert_eq!(rig.frames.load(Ordering::SeqCst), 0);
}

fn decode_errors_of(events: &[AnalyseEvent]) -> u64 {
    windows(events)
        .iter()
        .map(|w| w.counters.as_ref().expect("counters").decode_errors)
        .sum()
}

#[tokio::test]
async fn a_bitstream_error_is_counted_and_the_video_goes_on() {
    let rig = rig_with(
        &[(VIDEO, clip(5, 1920, 1080))],
        StubDecoders {
            fail_at: Some(3),
            ..StubDecoders::default()
        },
        2,
        16,
    );
    let events = collect(&rig, request(VIDEO)).await.expect("call");
    let w = windows(&events);
    assert!(w.last().expect("a window").done, "the video ran to its end");
    assert_eq!(decode_errors_of(&events), 1);
    assert_eq!(
        rig.frames.load(Ordering::SeqCst),
        9,
        "every other packet gave a frame"
    );
}

#[tokio::test]
async fn a_picture_the_card_reports_as_failed_is_counted_and_the_video_goes_on() {
    let rig = rig_with(
        &[(VIDEO, clip(5, 1920, 1080))],
        StubDecoders {
            damaged_at: Some(3),
            ..StubDecoders::default()
        },
        2,
        16,
    );
    let events = collect(&rig, request(VIDEO)).await.expect("call");
    assert!(windows(&events).last().expect("a window").done);
    assert_eq!(decode_errors_of(&events), 1);
    assert_eq!(rig.frames.load(Ordering::SeqCst), 9);
}

#[tokio::test]
async fn a_stream_that_never_gives_a_frame_is_video_corrupt() {
    let rig = rig_with(
        &[(VIDEO, clip(5, 1920, 1080))],
        StubDecoders {
            fail_from: Some(1),
            ..StubDecoders::default()
        },
        2,
        16,
    );
    let events = collect(&rig, request(VIDEO)).await.expect("call");
    assert_eq!(refusal_code(&events), RefusalCode::VideoCorrupt);
}

#[tokio::test]
async fn a_file_cut_off_after_some_frames_ends_with_one_counted_error() {
    let rig = rig(&[(VIDEO, File::CutOff { at: 8 })]);
    let events = collect(&rig, request(VIDEO)).await.expect("call");
    assert!(windows(&events).last().expect("a window").done);
    assert_eq!(decode_errors_of(&events), 1);
    assert_eq!(rig.frames.load(Ordering::SeqCst), 8);
}

#[tokio::test]
async fn a_file_cut_off_before_any_frame_is_unreadable() {
    let rig = rig(&[(VIDEO, File::CutOff { at: 0 })]);
    let events = collect(&rig, request(VIDEO)).await.expect("call");
    assert_eq!(refusal_code(&events), RefusalCode::VideoUnreadable);
}

#[tokio::test]
async fn a_panic_in_the_analysis_ends_the_stream_with_internal_not_with_silence() {
    let panics = "/data/store/panics.mp4";
    let rig = rig(&[(panics, clip(5, 1920, 1080))]);
    let status = collect(&rig, request(panics))
        .await
        .expect_err("a status, not a clean end of stream");
    assert_eq!(status.code(), Code::Internal, "{status}");
    assert!(status.message().contains("stub analyser's bug"), "{status}");
    // the error is the last thing the run sends; the slot comes back as the run's thread ends
    for _ in 0..200 {
        if rig.service.status().slots_free == 2 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the slot did not come back after the panic");
}

#[test]
fn every_refusal_kind_maps_to_its_code() {
    let e = |r: VideoError| refusal_of(&r, true).map(|x| x.code);
    assert_eq!(
        e(VideoError::Container("x".into())),
        Some(RefusalCode::VideoUnreadable as i32)
    );
    assert_eq!(
        e(VideoError::SampleTable("x".into())),
        Some(RefusalCode::VideoUnreadable as i32)
    );
    assert_eq!(
        e(VideoError::Unsupported("x".into())),
        Some(RefusalCode::VideoCodec as i32)
    );
    assert_eq!(
        e(VideoError::Bitstream("x".into())),
        Some(RefusalCode::VideoCorrupt as i32)
    );
    assert_eq!(
        e(VideoError::Driver {
            call: "cuvidCreateDecoder",
            code: 2
        }),
        None,
        "a card fault is not the video's"
    );
    assert_eq!(
        VideoError::Container("x".into()).refusal(),
        Some(VideoRefusal::Unreadable)
    );
}

mod call;
mod stages;
