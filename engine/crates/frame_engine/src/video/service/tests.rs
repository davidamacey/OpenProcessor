use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpu_video::demux::{Packet, PacketSource, StreamInfo, VideoCodec};
use gpu_video::session::{ColourSpec, DecodedFrame, Decoder, FrameSink, PixelFormat, Rect};
use gpu_video::{Refusal as VideoRefusal, VideoError};
use tokio_stream::StreamExt;
use tonic::Code;

use super::*;
use crate::video::proto::{StatusRequest, Still, WindowEnd};
use crate::video::sampling::{Source, StillSchedule};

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
}

impl Sources for StubSources {
    fn open(&self, path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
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
        })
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

/// A person who stays in the middle of the displayed frame and is tracked as target 7; a still on
/// the request's schedule.
struct StubAnalyser {
    frames: Arc<AtomicUsize>,
    /// Panics on the first frame, as a bug in the tracker or a model would.
    panics: bool,
    schedule: StillSchedule,
}

impl Analyser for StubAnalyser {
    fn observe(
        &mut self,
        _frame: &DecodedFrame,
        geometry: &Geometry,
        t_s: f64,
    ) -> Result<Seen, AnalyseError> {
        assert!(!self.panics, "the stub analyser's bug");
        self.frames.fetch_add(1, Ordering::SeqCst);
        let (w, h) = (geometry.shown.width as f32, geometry.shown.height as f32);
        let obs = Observation {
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
        };
        if !self.schedule.due(t_s, true) {
            return Ok(Seen::without_still(obs));
        }
        self.schedule.taken(t_s);
        Ok(Seen {
            obs,
            still: StillOutcome::Encoded,
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
        })
    }
}

struct StubAnalysers {
    labels: Vec<String>,
    frames: Arc<AtomicUsize>,
}

impl Analysers for StubAnalysers {
    fn create(&self, request: &AnalyseRequest) -> Result<Box<dyn Analyser>, AnalyseError> {
        Ok(Box::new(StubAnalyser {
            frames: Arc::clone(&self.frames),
            panics: request.path.ends_with("panics.mp4"),
            schedule: StillSchedule::new(request.sample_every_s, request.max_stills),
        }))
    }

    fn labels(&self) -> &[String] {
        &self.labels
    }

    fn max_shadow_tracking_age(&self) -> u32 {
        51
    }
}

struct Rig {
    service: VideoService,
    seeks: Arc<Mutex<Vec<f64>>>,
    frames: Arc<AtomicUsize>,
}

fn rig_with(files: &[(&str, File)], decoders: StubDecoders, slots: u32, queue: usize) -> Rig {
    let seeks = Arc::new(Mutex::new(Vec::new()));
    let frames = Arc::new(AtomicUsize::new(0));
    let deps = Deps {
        sources: Arc::new(StubSources {
            files: files
                .iter()
                .map(|(p, f)| ((*p).to_owned(), f.clone()))
                .collect(),
            seeks: Arc::clone(&seeks),
        }),
        decoders: Arc::new(decoders),
        analysers: Arc::new(StubAnalysers {
            labels: vec!["person".into(), "car".into()],
            frames: Arc::clone(&frames),
        }),
    };
    let service = VideoService::new(
        ServiceConfig {
            slots,
            fresh_slots: 0,
            media_roots: vec![ROOT.into()],
            idle: Duration::from_secs(5),
            queue,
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

// -- the call -----------------------------------------------------------------------------------

fn is_refused(edit: &dyn Fn(&mut AnalyseRequest)) -> bool {
    let mut r = request(VIDEO);
    edit(&mut r);
    check_request(&r, &[ROOT.to_owned()]).is_some()
}

#[test]
fn a_path_that_could_escape_the_media_mounts_is_invalid() {
    assert_eq!(check_request(&request(VIDEO), &[ROOT.to_owned()]), None);
    assert!(is_refused(&|r| r.video_ref.clear()));
    assert!(is_refused(&|r| r.video_ref = "x".repeat(257)));
    assert!(is_refused(&|r| r.path = "relative/a.mp4".into()));
    assert!(is_refused(&|r| r.path = "/data/store/../etc/passwd".into()));
    assert!(is_refused(&|r| r.path = "/data/store//a.mp4".into()));
    assert!(is_refused(&|r| r.path = "/data/store/./a.mp4".into()));
    assert!(is_refused(&|r| r.path = "/elsewhere/a.mp4".into()));
    assert!(
        is_refused(&|r| r.path = "/data/storefront/a.mp4".into()),
        "a prefix is not a folder"
    );
    assert!(is_refused(&|r| r.path = "/data/store/a\0.mp4".into()));
}

#[test]
fn numbers_and_rotation_of_a_request_are_checked() {
    assert!(is_refused(&|r| r.start_s = -1.0));
    assert!(is_refused(&|r| r.duration_s = f64::NAN));
    assert!(is_refused(&|r| r.sample_every_s = 0.0));
    assert!(is_refused(&|r| r.rotation_deg = 45));
    assert!(!is_refused(&|r| r.rotation_deg = 270));
}

#[tokio::test]
async fn an_invalid_request_is_invalid_argument_and_a_not_ready_engine_is_unavailable() {
    let rig = rig(&[(VIDEO, clip(2, 1920, 1080))]);
    let mut bad = request(VIDEO);
    bad.path = "/etc/passwd".into();
    let err = collect(&rig, bad).await.expect_err("refused");
    assert_eq!(err.code(), Code::InvalidArgument);

    let down = VideoService::new(
        ServiceConfig {
            slots: 1,
            fresh_slots: 0,
            media_roots: vec![ROOT.into()],
            idle: Duration::from_secs(1),
            queue: 4,
        },
        rig.service.shared.deps.clone(),
        Arc::new(|| Facts {
            ready: false,
            not_ready_reason: "engine for yolo26s is not built".into(),
            ..Facts::default()
        }),
    )
    .expect("slots");
    let status = VideoEngine::status(&down, Request::new(StatusRequest {}))
        .await
        .expect("status")
        .into_inner();
    assert!(!status.ready);
    let err = VideoEngine::analyse(&down, Request::new(request(VIDEO)))
        .await
        .map(|_| ())
        .expect_err("refused");
    assert_eq!(err.code(), Code::Unavailable);
    assert!(err.message().contains("not built"));
}

#[tokio::test]
async fn status_reports_slots_and_the_card() {
    let rig = rig(&[]);
    let s = VideoEngine::status(&rig.service, Request::new(StatusRequest {}))
        .await
        .expect("status")
        .into_inner();
    assert_eq!(
        (s.ready, s.slots_total, s.slots_free, s.waiting),
        (true, 2, 2, 0)
    );
    assert_eq!(s.gpu_name, "stub card");
    assert!(s.registry_ok);
}

#[tokio::test]
async fn cancel_of_an_unknown_video_is_not_found_and_of_a_running_one_ends_its_stream() {
    // A client that does not read keeps the run at its bounded queue, which is where Cancel finds it.
    let rig = rig_with(
        &[(VIDEO, clip(200, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        1,
        1,
    );
    let err = VideoEngine::cancel(
        &rig.service,
        Request::new(CancelRequest {
            video_ref: "nobody".into(),
        }),
    )
    .await
    .map(|_| ())
    .expect_err("unknown");
    assert_eq!(err.code(), Code::NotFound);
    let mut stream = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .expect("call")
        .into_inner();
    let first = stream.next().await.expect("an event").expect("ok");
    assert!(first.event.is_some());
    VideoEngine::cancel(
        &rig.service,
        Request::new(CancelRequest {
            video_ref: format!("ref-{VIDEO}"),
        }),
    )
    .await
    .expect("cancel");
    let mut ended = None;
    while let Some(item) = stream.next().await {
        if let Err(status) = item {
            ended = Some(status);
            break;
        }
    }
    assert_eq!(
        ended.expect("the stream ends with a status").code(),
        Code::Cancelled
    );
    assert!(
        rig.service
            .shared
            .admission
            .wait_idle(Duration::from_secs(5))
            .await
    );
}

#[tokio::test]
async fn a_second_run_of_the_same_reference_is_refused_and_a_full_line_is_resource_exhausted() {
    let rig = rig_with(
        &[(VIDEO, clip(200, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        1,
        1,
    );
    let _running = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .expect("first");
    let dup = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .map(|_| ())
        .expect_err("dup");
    assert_eq!(dup.code(), Code::AlreadyExists);
    // one waits (K = 1), the next finds the line full
    let service = rig.service.clone();
    let mut other = request(VIDEO);
    other.video_ref = "second".into();
    let waiting = tokio::spawn(async move {
        VideoEngine::analyse(&service, Request::new(other))
            .await
            .map(|_| ())
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut third = request(VIDEO);
    third.video_ref = "third".into();
    let full = VideoEngine::analyse(&rig.service, Request::new(third))
        .await
        .map(|_| ())
        .expect_err("full");
    assert_eq!(full.code(), Code::ResourceExhausted);
    waiting.abort();
}

#[tokio::test]
async fn a_draining_engine_ends_a_running_video_at_its_next_window_with_the_time_to_resume_at() {
    // 130 s of media at 2 fps: windows close at 60 s
    let rig = rig_with(
        &[(VIDEO, clip(130, 1920, 1080))],
        StubDecoders {
            fail_at: None,
            unsupported: false,
            ..StubDecoders::default()
        },
        1,
        // a queue of one holds the run at its second event until the test reads, so the drain
        // is set before the first window closes
        1,
    );
    let mut req = request(VIDEO);
    req.sample_every_s = 30.0;
    let mut stream = VideoEngine::analyse(&rig.service, Request::new(req))
        .await
        .expect("call")
        .into_inner();
    rig.service.begin_drain();
    let mut status = None;
    let mut windows = 0;
    while let Some(item) = stream.next().await {
        match item {
            Ok(e) if matches!(e.event, Some(analyse_event::Event::WindowEnd(_))) => windows += 1,
            Ok(_) => {}
            Err(s) => {
                status = Some(s);
                break;
            }
        }
    }
    let status = status.expect("ends with a status");
    assert_eq!(status.code(), Code::Unavailable);
    assert!(
        status.message().contains("resume at"),
        "{}",
        status.message()
    );
    assert_eq!(windows, 1, "the window that was running is the last");
    let refused = VideoEngine::analyse(&rig.service, Request::new(request(VIDEO)))
        .await
        .map(|_| ())
        .expect_err("draining");
    assert_eq!(refused.code(), Code::Unavailable);
}

#[tokio::test]
async fn the_service_answers_over_a_real_connection() {
    let rig = rig(&[(VIDEO, clip(5, 1920, 1080))]);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve(
        listener,
        rig.service.clone(),
        Duration::from_secs(2),
        async {
            let _ = stopped.await;
        },
    ));
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    let mut client = crate::video::proto::video_engine_client::VideoEngineClient::new(channel);
    let mut stream = client
        .analyse(request(VIDEO))
        .await
        .expect("call")
        .into_inner();
    let mut got = Vec::new();
    while let Some(event) = stream.message().await.expect("a message") {
        got.push(event);
    }
    assert_eq!(stills(&got).len(), 5);
    assert!(windows(&got).last().expect("a window").done);
    let status = client
        .status(StatusRequest {})
        .await
        .expect("status")
        .into_inner();
    assert!(status.ready);
    let _ = stop.send(());
    server.await.expect("joined").expect("served");
}
