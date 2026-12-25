//! The two stages of a run over the real halves ([`stages`]) with a scripted card (plan 06b
//! section 9.2, tests 6 to 10): cancel latency, a stage that dies, every slot and call released on
//! every way a run ends, the stop's precedence over the fault it causes, and the stall bound.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::time::Instant;

use gpu_frame::CallError;
use gpu_track::dcf::RgbFrame;
use gpu_video::session::{Picture, ReadsDone};

use super::*;
use crate::video::analyser::{
    AnalyserConfig, DeviceCall, FaceModel, FrontCard, ObjectModel, StageSetup, stages,
};
use crate::video::metrics::{DecodeTotals, StageClock};
use crate::video::ring::{Lease, SlotMemory};
use crate::video::settings::{DetectorInputs, TrackerProfile};
use crate::video::stage::{Answer, Bounds, POLL, Responder, StagePair};
use crate::video::test_support::SHIPPED_PROFILES;
use crate::video::test_support::{HostBuf, HostSlots, HostTrack, yolo};
use crate::video::wiring::tracker_profile;
use crate::wire::plan::FaceSpec;

/// How the scripted card answers a call.
#[derive(Debug, Clone)]
enum Answering {
    /// At once, with nothing found.
    Now,
    /// After a delay, with nothing found.
    After(Duration),
    /// After a delay, with this error.
    FailAfter(Duration, CallError),
    /// Never: the call stays in flight until its answer is dropped.
    Hang,
    /// With this error as soon as the flag is set.
    FailOn(Arc<AtomicBool>, CallError),
}

/// What the scripted card does, and what it counts.
struct Script {
    answering: Mutex<Answering>,
    /// Calls whose answer is neither given nor dropped.
    live: AtomicUsize,
    /// Detector frames submitted.
    submitted: AtomicU64,
    /// The submit of this detector frame (from 1) panics.
    panic_at: Option<u64>,
    /// The convert of this frame (from 1) fails.
    fail_convert_at: Option<u64>,
    converted: AtomicU64,
    slots: HostSlots,
}

impl Script {
    fn new(answering: Answering) -> Arc<Self> {
        Self::on(answering, HostSlots::default())
    }

    fn on(answering: Answering, slots: HostSlots) -> Arc<Self> {
        Arc::new(Self {
            answering: Mutex::new(answering),
            live: AtomicUsize::new(0),
            submitted: AtomicU64::new(0),
            panic_at: None,
            fail_convert_at: None,
            converted: AtomicU64::new(0),
            slots,
        })
    }
}

struct ScriptFront(Arc<Script>);

fn answer_with(script: &Arc<Script>) -> Answer {
    let (answer, responder) = Answer::channel();
    let Responder { result, cancel } = responder;
    let answering = script.answering.lock().expect("script").clone();
    script.live.fetch_add(1, Ordering::SeqCst);
    let script = Arc::clone(script);
    std::thread::spawn(move || {
        match answering {
            Answering::Now => {
                let _ = result.send(Ok(yolo(&[])));
            }
            Answering::After(d) => {
                std::thread::sleep(d);
                let _ = result.send(Ok(yolo(&[])));
            }
            Answering::FailAfter(d, e) => {
                std::thread::sleep(d);
                let _ = result.send(Err(e));
            }
            Answering::Hang => {
                let _ = cancel.blocking_recv();
            }
            Answering::FailOn(flag, e) => {
                while !flag.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let _ = result.send(Err(e));
            }
        }
        script.live.fetch_sub(1, Ordering::SeqCst);
    });
    answer
}

impl FrontCard for ScriptFront {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(self.0.slots.clone())
    }

    fn convert(
        &mut self,
        _frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        let n = self.0.converted.fetch_add(1, Ordering::SeqCst) + 1;
        if self.0.fail_convert_at == Some(n) {
            return Err(AnalyseError("the stub card failed".into()));
        }
        let (w, h) = (
            geometry.shown.width as usize,
            geometry.shown.height as usize,
        );
        into.frame = Some(RgbFrame::new(w, h, vec![90; w * h * 3]).expect("sized"));
        Ok(None)
    }

    fn submit(
        &mut self,
        _from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        let n = self.0.submitted.fetch_add(1, Ordering::SeqCst) + 1;
        assert!(self.0.panic_at != Some(n), "the stub card's submit bug");
        Ok(calls.iter().map(|_| answer_with(&self.0)).collect())
    }

    fn encode_still(
        &mut self,
        _from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        Ok(vec![0xFF, 0xD8])
    }
}

/// What a track side wrapper does on its `nth` call of `next` (from 1).
#[derive(Debug, Clone, Copy)]
enum TrackFault {
    None,
    Panic(u64),
    Fault(u64),
    /// Sleeps this long without looking at the halt, then goes on.
    Stuck(u64, Duration),
}

/// When each half of the last run was dropped.
#[derive(Default)]
struct Ends {
    decode: Mutex<Option<Instant>>,
    track: Mutex<Option<Instant>>,
}

struct TimedDecode {
    inner: Box<dyn DecodeStage>,
    ends: Arc<Ends>,
}

impl Drop for TimedDecode {
    fn drop(&mut self) {
        *self.ends.decode.lock().expect("ends") = Some(Instant::now());
    }
}

impl FrameSink for TimedDecode {
    fn wants(&mut self, picture: &Picture) -> Result<bool, VideoError> {
        self.inner.wants(picture)
    }

    fn frame(&mut self, frame: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        self.inner.frame(frame)
    }

    fn decode_errors(&mut self, count: u32) {
        self.inner.decode_errors(count);
    }
}

impl DecodeStage for TimedDecode {
    fn lose(&mut self, error: VideoError) {
        self.inner.lose(error);
    }

    fn frames_shown(&self) -> u64 {
        self.inner.frames_shown()
    }

    fn end(&mut self) -> Result<(), StageError> {
        self.inner.end()
    }

    fn closer(&self) -> RingCloser {
        self.inner.closer()
    }

    fn clock(&mut self) -> &mut StageClock {
        self.inner.clock()
    }

    fn totals(&self) -> DecodeTotals {
        self.inner.totals()
    }
}

struct TimedTrack {
    inner: Box<dyn TrackStage>,
    ends: Arc<Ends>,
    fault: TrackFault,
    calls: u64,
}

impl Drop for TimedTrack {
    fn drop(&mut self) {
        *self.ends.track.lock().expect("ends") = Some(Instant::now());
    }
}

impl TrackStage for TimedTrack {
    fn next(&mut self) -> Result<Next, StageError> {
        self.calls += 1;
        match self.fault {
            TrackFault::Panic(n) if n == self.calls => panic!("the stub tracker's bug"),
            TrackFault::Fault(n) if n == self.calls => {
                return Err(StageError::Fault("the stub tracker failed".into()));
            }
            TrackFault::Stuck(n, d) if n == self.calls => std::thread::sleep(d),
            _ => {}
        }
        self.inner.next()
    }

    fn closer(&self) -> RingCloser {
        self.inner.closer()
    }

    fn clock(&mut self) -> &mut StageClock {
        self.inner.clock()
    }
}

/// The real halves over the scripted card, wrapped to time their ends and to fail on cue.
struct ScriptAnalysers {
    config: Arc<AnalyserConfig>,
    script: Arc<Script>,
    bounds: Option<Bounds>,
    fault: TrackFault,
    ends: Arc<Ends>,
}

#[tonic::async_trait]
impl Analysers for ScriptAnalysers {
    fn check_tasks(&self, _request: &AnalyseRequest) -> Result<(), TaskRefusal> {
        Ok(())
    }

    async fn load_model(&self, _name: &str) -> Result<bool, TaskRefusal> {
        Ok(false)
    }

    fn create(&self, request: &AnalyseRequest, run: RunContext) -> Result<StagePair, StageError> {
        let pair = stages(
            ScriptFront(Arc::clone(&self.script)),
            HostTrack::default(),
            StageSetup {
                config: Arc::clone(&self.config),
                request: request.clone(),
                container: run.container,
                halt: run.halt,
                bounds: self.bounds.unwrap_or(run.bounds),
                active_videos: run.active_videos,
            },
        )?;
        Ok(StagePair {
            decode: Box::new(TimedDecode {
                inner: pair.decode,
                ends: Arc::clone(&self.ends),
            }),
            track: Box::new(TimedTrack {
                inner: pair.track,
                ends: Arc::clone(&self.ends),
                fault: self.fault,
                calls: 0,
            }),
        })
    }

    fn labels(&self, _request: &AnalyseRequest) -> Vec<String> {
        self.config.labels.clone()
    }

    fn max_shadow_tracking_age(&self, _request: &AnalyseRequest) -> u32 {
        51
    }

    fn track_vectors(&self, _request: &AnalyseRequest) -> Result<TrackVectors, String> {
        Ok(TrackVectors::default())
    }
}

fn analyser_config(visual: bool) -> AnalyserConfig {
    let profile = tracker_profile(
        &TrackerProfile::Shipped(if visual { "default" } else { "sort" }.to_owned()),
        Path::new(SHIPPED_PROFILES),
    )
    .expect("the shipped profile");
    AnalyserConfig {
        objects: Some(ObjectModel {
            name: "yolo".into(),
            input_size: 640,
            fill: 114,
            threshold: 0.25,
        }),
        faces: FaceModel {
            spec: FaceSpec {
                detector: "scrfd".into(),
                input_size: 640,
                recogniser: String::new(),
                batch: 1,
                score_min: 0.5,
                nms: 0.4,
                max_faces: 300,
                coarse: 0,
                tile_side: 0,
                overlap: 0,
                regions: Vec::new(),
            },
        },
        labels: vec!["person".into(), "car".into()],
        interval: 0,
        faces_interval: 0,
        profile: Arc::new(profile),
        encoders: Arc::default(),
        inputs: DetectorInputs::default(),
    }
}

struct Run {
    service: VideoService,
    script: Arc<Script>,
    ends: Arc<Ends>,
}

/// A service whose one video file at `VIDEO` is `seconds` of 160 x 120 at 2 frames a second.
fn run_with(
    script: Arc<Script>,
    visual: bool,
    queue: usize,
    idle: Duration,
    bounds: Option<Bounds>,
    fault: TrackFault,
) -> Run {
    let ends = Arc::new(Ends::default());
    let deps = Deps {
        sources: Arc::new(StubSources {
            files: [(VIDEO.to_owned(), clip(30, 160, 120))].into(),
            seeks: Arc::default(),
            opens: Arc::default(),
        }),
        decoders: Arc::new(StubDecoders::default()),
        analysers: Arc::new(ScriptAnalysers {
            config: Arc::new(analyser_config(visual)),
            script: Arc::clone(&script),
            bounds,
            fault,
            ends: Arc::clone(&ends),
        }),
    };
    let service = VideoService::new(
        ServiceConfig {
            slots: 2,
            fresh_slots: 0,
            media_roots: vec![ROOT.into()],
            idle,
            queue,
            on_run_end: crate::video::metrics::log_sink(),
        },
        deps,
        Arc::new(|| Facts {
            ready: true,
            registry_ok: true,
            ..Facts::default()
        }),
    )
    .expect("slot counts");
    Run {
        service,
        script,
        ends,
    }
}

fn plain_request() -> AnalyseRequest {
    AnalyseRequest {
        want_faces: false,
        ..request(VIDEO)
    }
}

/// Waits (bounded) until the service has no run: the run's thread ended.
async fn ended(service: &VideoService) {
    for _ in 0..500 {
        if service.status().slots_free == 2 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the run did not end");
}

/// The later of the two halves' ends, after `from`.
fn both_ended_after(ends: &Ends, from: Instant) -> Duration {
    let d = ends
        .decode
        .lock()
        .expect("ends")
        .expect("the decode side ended");
    let t = ends
        .track
        .lock()
        .expect("ends")
        .expect("the track side ended");
    d.max(t).saturating_duration_since(from)
}

/// Every slot of the ring and every call of the card is given back.
fn released(run: &Run) {
    assert_eq!(
        run.script.slots.live.load(Ordering::SeqCst),
        0,
        "a ring slot is still allocated"
    );
    assert_eq!(
        run.script.slots.cap.in_use.load(Ordering::SeqCst),
        0,
        "the decoder's charge or a slot's bytes are still counted"
    );
    for _ in 0..200 {
        if run.script.live.load(Ordering::SeqCst) == 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("a call is still in flight");
}

fn latency_bound() -> Duration {
    POLL + Duration::from_millis(50)
}

// -- test 6: cancel latency --------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_ends_both_stages_within_a_poll_while_the_ring_is_full_and_an_answer_hangs() {
    let run = run_with(
        Script::new(Answering::Hang),
        true,
        16,
        Duration::from_secs(5),
        None,
        TrackFault::None,
    );
    let stream = VideoEngine::analyse(&run.service, Request::new(plain_request()))
        .await
        .expect("admitted")
        .into_inner();
    // the track side waits on the first frame's answer; the decode side fills the ring and waits
    // in the display callback for a slot
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(run.ends.decode.lock().expect("ends").is_none());
    let cancelled = Instant::now();
    run.service
        .cancel(Request::new(CancelRequest {
            video_ref: plain_request().video_ref,
        }))
        .await
        .expect("cancel");
    ended(&run.service).await;
    let took = both_ended_after(&run.ends, cancelled);
    assert!(
        took <= latency_bound(),
        "both stages ended {took:?} after the cancel"
    );
    drop(stream);
    released(&run);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_reaches_a_track_side_blocked_on_a_client_that_does_not_read() {
    let run = run_with(
        Script::new(Answering::Now),
        false,
        1,
        Duration::from_secs(5),
        None,
        TrackFault::None,
    );
    let request = AnalyseRequest {
        sample_every_s: 0.1,
        ..plain_request()
    };
    let stream = VideoEngine::analyse(&run.service, Request::new(request))
        .await
        .expect("admitted")
        .into_inner();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        run.ends.track.lock().expect("ends").is_none(),
        "the client holds the run"
    );
    let cancelled = Instant::now();
    run.service
        .cancel(Request::new(CancelRequest {
            video_ref: plain_request().video_ref,
        }))
        .await
        .expect("cancel");
    // the halves end within a poll; the run's last word still waits for the client
    for _ in 0..100 {
        if run.ends.track.lock().expect("ends").is_some()
            && run.ends.decode.lock().expect("ends").is_some()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let took = both_ended_after(&run.ends, cancelled);
    assert!(
        took <= latency_bound(),
        "both stages ended {took:?} after the cancel"
    );
    drop(stream);
    ended(&run.service).await;
    released(&run);
}

// -- test 7: a stage that dies -----------------------------------------------------------------

async fn status_of(run: &Run, request: AnalyseRequest) -> Result<Vec<AnalyseEvent>, Status> {
    let mut stream = VideoEngine::analyse(&run.service, Request::new(request))
        .await?
        .into_inner();
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
    }
    Ok(events)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_panic_in_the_sinks_submit_is_internal_and_the_track_side_follows_within_a_poll() {
    // the track side waits on the first frame's answer when the second frame's submit panics
    let mut script = Script::new(Answering::Hang);
    Arc::get_mut(&mut script).expect("one owner").panic_at = Some(2);
    let run = run_with(
        script,
        true,
        16,
        Duration::from_secs(5),
        None,
        TrackFault::None,
    );
    let status = status_of(&run, plain_request())
        .await
        .expect_err("a status, never a refusal");
    assert_eq!(status.code(), Code::Internal, "{status}");
    ended(&run.service).await;
    let d = run.ends.decode.lock().expect("ends").expect("decode ended");
    let t = run.ends.track.lock().expect("ends").expect("track ended");
    assert!(
        t.saturating_duration_since(d) <= latency_bound(),
        "the track side ended {:?} after the decode side",
        t.saturating_duration_since(d)
    );
    released(&run);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_panic_in_the_track_stage_is_a_fault_naming_it_and_the_decode_side_follows() {
    let run = run_with(
        Script::new(Answering::Now),
        true,
        16,
        Duration::from_secs(5),
        None,
        TrackFault::Panic(3),
    );
    let status = status_of(&run, plain_request())
        .await
        .expect_err("a status");
    assert_eq!(status.code(), Code::Internal, "{status}");
    assert!(
        status.message().contains("the track stage panicked"),
        "{status}"
    );
    ended(&run.service).await;
    let d = run.ends.decode.lock().expect("ends").expect("decode ended");
    let t = run.ends.track.lock().expect("ends").expect("track ended");
    assert!(
        d.saturating_duration_since(t) <= latency_bound(),
        "the decode side ended {:?} after the track side",
        d.saturating_duration_since(t)
    );
    released(&run);
}

// -- test 8: everything is given back ----------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_slot_and_call_is_given_back_however_the_run_ends() {
    // a fault in the sink (the convert), in an answer, in the tracker
    let mut sink = Script::new(Answering::Now);
    Arc::get_mut(&mut sink).expect("one owner").fail_convert_at = Some(4);
    let cases = [
        ("sink", sink, TrackFault::None, "the stub card failed"),
        (
            "answer",
            Script::new(Answering::FailAfter(
                Duration::from_millis(5),
                CallError::Model {
                    code: "Internal".into(),
                    message: "the stub model failed".into(),
                },
            )),
            TrackFault::None,
            "the stub model failed",
        ),
        (
            "tracker",
            Script::new(Answering::Now),
            TrackFault::Fault(5),
            "the stub tracker failed",
        ),
    ];
    for (what, script, fault, text) in cases {
        let run = run_with(script, true, 16, Duration::from_secs(5), None, fault);
        let status = status_of(&run, plain_request())
            .await
            .expect_err("a status");
        assert_eq!(status.code(), Code::Internal, "{what}: {status}");
        assert!(status.message().contains(text), "{what}: {status}");
        ended(&run.service).await;
        released(&run);
    }
    // a client that goes away, and one that stops reading
    for (queue, idle, drop_client) in [
        (16, Duration::from_secs(5), true),
        (1, Duration::from_millis(200), false),
    ] {
        let run = run_with(
            Script::new(Answering::After(Duration::from_millis(5))),
            true,
            queue,
            idle,
            None,
            TrackFault::None,
        );
        let request = AnalyseRequest {
            sample_every_s: 0.1,
            ..plain_request()
        };
        let stream = VideoEngine::analyse(&run.service, Request::new(request))
            .await
            .expect("admitted")
            .into_inner();
        tokio::time::sleep(Duration::from_millis(100)).await;
        if drop_client {
            drop(stream);
            ended(&run.service).await;
        } else {
            ended(&run.service).await;
            drop(stream);
        }
        released(&run);
    }
    // a drain whose grace runs out
    let run = run_with(
        Script::new(Answering::Hang),
        true,
        16,
        Duration::from_secs(5),
        None,
        TrackFault::None,
    );
    let stream = VideoEngine::analyse(&run.service, Request::new(plain_request()))
        .await
        .expect("admitted")
        .into_inner();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!run.service.drain(Duration::from_millis(10)).await);
    ended(&run.service).await;
    drop(stream);
    released(&run);
}

// -- test 9: the stop wins over the fault it causes ----------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_shut_down_by_a_force_stop_ends_unavailable_stopped_not_internal() {
    // the model refuses the call the moment the drain's grace runs out, as a model the drain
    // unloads does: the track side sees that refusal, and the stop must win over it. Two frames
    // fit the ring and the channel, so the decode side has ended and the track side is the first
    // to see the stop, through the refusal.
    let shut = Arc::new(AtomicBool::new(false));
    let run = run_with(
        Script::new(Answering::FailOn(
            Arc::clone(&shut),
            CallError::Unavailable("yolo is shutting down".into()),
        )),
        false,
        16,
        Duration::from_secs(5),
        None,
        TrackFault::None,
    );
    let service = run.service.clone();
    let request = AnalyseRequest {
        duration_s: 1.0,
        ..plain_request()
    };
    let waiter = tokio::spawn(async move { status_of_service(&service, request).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!run.service.drain(Duration::ZERO).await);
    shut.store(true, Ordering::SeqCst);
    let status = waiter.await.expect("the client").expect_err("a status");
    assert_eq!(status.code(), Code::Unavailable, "{status}");
    assert!(status.message().contains("stopped"), "{status}");
    ended(&run.service).await;
    released(&run);
}

async fn status_of_service(
    service: &VideoService,
    request: AnalyseRequest,
) -> Result<Vec<AnalyseEvent>, Status> {
    let mut stream = VideoEngine::analyse(service, Request::new(request))
        .await?
        .into_inner();
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
    }
    Ok(events)
}

// -- test 10: the stall bound ------------------------------------------------------------------

/// A run with answers 150 ms late and a client that stops reading for a second after its first
/// event (inside its idle of 2 s), under `stall`; its status. The pause holds the track side in
/// the outbox while the decode side fills the ring and the channel and waits on it.
async fn slow_run(stall: Duration) -> Result<Vec<AnalyseEvent>, Status> {
    let run = run_with(
        Script::new(Answering::After(Duration::from_millis(150))),
        true,
        1,
        Duration::from_secs(2),
        Some(Bounds {
            answers: Duration::from_millis(250),
            busy: Duration::from_secs(1),
            stall,
        }),
        TrackFault::None,
    );
    let request = AnalyseRequest {
        sample_every_s: 0.1,
        duration_s: 15.0,
        ..plain_request()
    };
    let mut stream = VideoEngine::analyse(&run.service, Request::new(request))
        .await?
        .into_inner();
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item?);
        if events.len() == 1 {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
    ended(&run.service).await;
    released(&run);
    Ok(events)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slow_answers_inside_the_bound_and_a_slow_client_are_no_fault() {
    // the bound the service composes: the answer wait, the client's idle, a margin
    let stall = Duration::from_millis(250) + Duration::from_secs(2) + Duration::from_millis(100);
    let events = slow_run(stall).await.expect("no fault");
    assert!(windows(&events).last().is_some_and(|w| w.done));
}

/// The red proof of the bound's composition: without the client's idle in it, the same slow
/// client trips it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stall_bound_without_the_clients_idle_trips_on_a_slow_client() {
    let stall = Duration::from_millis(250) + Duration::from_millis(100);
    let status = slow_run(stall).await.expect_err("a stall");
    assert!(
        status.message().contains("the track stage stalled"),
        "{status}"
    );
}

#[test]
fn the_services_stall_bound_holds_the_track_sides_worst_ticket() {
    let idle = Duration::from_secs(7);
    let bounds = Bounds::for_idle(idle);
    assert!(bounds.stall > bounds.answers + idle, "{bounds:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_track_side_that_neither_progresses_nor_stops_is_a_stall_fault() {
    let run = run_with(
        Script::new(Answering::Now),
        true,
        16,
        Duration::from_secs(5),
        Some(Bounds {
            answers: Duration::from_millis(250),
            busy: Duration::from_secs(1),
            stall: Duration::from_millis(400),
        }),
        TrackFault::Stuck(2, Duration::from_millis(1500)),
    );
    let status = status_of(&run, plain_request())
        .await
        .expect_err("a status");
    assert_eq!(status.code(), Code::Internal, "{status}");
    assert!(
        status.message().contains("the track stage stalled"),
        "{status}"
    );
    ended(&run.service).await;
    released(&run);
}

// -- test 15: a busy card ----------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_card_that_stays_full_ends_unavailable_busy_with_no_resume_time() {
    // room for nothing: another holder has the whole cap, which a video of this size fits alone
    let slots = HostSlots::capped(64 << 20);
    let other = slots.charge(64 << 20).expect("the cap");
    let run = run_with(
        Script::on(Answering::Now, slots),
        true,
        16,
        Duration::from_secs(5),
        Some(Bounds {
            busy: Duration::from_millis(150),
            ..Bounds::for_idle(Duration::from_secs(5))
        }),
        TrackFault::None,
    );
    let start = Instant::now();
    let status = status_of_service(&run.service, plain_request())
        .await
        .expect_err("busy");
    assert!(start.elapsed() >= Duration::from_millis(150));
    assert_eq!(status.code(), Code::Unavailable, "{status}");
    assert!(
        status.message().starts_with("the card is busy: "),
        "{status}"
    );
    // the client's retry rule reads `resume at <seconds> s` only from a drain
    assert!(!status.message().contains("resume at"), "{status}");
    ended(&run.service).await;
    drop(other);
    released(&run);
}
