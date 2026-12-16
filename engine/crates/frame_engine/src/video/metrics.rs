//! The stage timers of a video run (plan 06b section 8): each thread keeps a [`StageClock`], and
//! the run's [`RunTotals`] go to the service's [`RunSink`] when the run ends: [`VideoMetrics::sink`]
//! in the engine (a debug log line and the `op_frame_engine_video_*` series on `/metrics`), the gate
//! rig's JSON lines in the device tests. The stage names line up with an `nsys --trace=cuda,osrt`
//! timeline by thread (`video-trk-<n>` and the run's blocking thread).
//!
//! The series follow the Prometheus guides "Metric and label naming" and "Instrumentation": base
//! units (seconds), counters for totals (`prometheus-client` 0.26 appends `_total`), every label a
//! closed list so the cardinality is bounded. A run's totals are added when it ends, so a rate over
//! a window reads the runs that ended in it; the two live gauges are read at each scrape.

use std::fmt;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use prometheus_client::collector::Collector;
use prometheus_client::encoding::{DescriptorEncoder, EncodeLabelSet, EncodeMetric};
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::{ConstGauge, Gauge};
use prometheus_client::registry::Registry;
use serde::Serialize;

use super::ring::RingStats;
use super::stage::{StopCause, lookahead};

/// One timed step of a video's two threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageName {
    /// `T_dec`: the next packet from the file.
    Demux,
    /// `T_dec`: the decoder's call, its display callbacks (the stages below) included.
    Decode,
    /// `T_dec`: a slot and the convert into it, the slot's wait included (one host wait).
    Convert,
    /// `T_dec`: the detector inputs written and submitted.
    Inputs,
    /// `T_dec`: the ticket handed to the track side, its wait included.
    Submit,
    /// `T_dec`: the still's encode (one host wait).
    Still,
    /// `T_trk`: the wait for the next ticket.
    Wait,
    /// `T_trk`: the frame's answers waited for (one host wait) and settled.
    Answers,
    /// `T_trk`: the tracker's step (with the visual tracker, its backend's waits: counted as one).
    Track,
    /// `T_trk`: the window builder.
    Windows,
    /// `T_trk`: the events handed to the client.
    Send,
}

const STAGES: [StageName; 11] = [
    StageName::Demux,
    StageName::Decode,
    StageName::Convert,
    StageName::Inputs,
    StageName::Submit,
    StageName::Still,
    StageName::Wait,
    StageName::Answers,
    StageName::Track,
    StageName::Windows,
    StageName::Send,
];

impl StageName {
    /// The stage's label, `vdec.*` on the decode thread and `vtrk.*` on the track thread.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Demux => "vdec.demux",
            Self::Decode => "vdec.decode",
            Self::Convert => "vdec.convert",
            Self::Inputs => "vdec.inputs",
            Self::Submit => "vdec.submit",
            Self::Still => "vdec.still",
            Self::Wait => "vtrk.wait",
            Self::Answers => "vtrk.answers",
            Self::Track => "vtrk.track",
            Self::Windows => "vtrk.windows",
            Self::Send => "vtrk.send",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// One thread's stage times for one run. `blocking` counts host waits for the card (a stream
/// synchronize, an answer wait, a blocking read): the "blocking calls per frame" of card D1.
#[derive(Debug, Clone, Default)]
pub struct StageClock {
    time: [Duration; 11],
    count: [u64; 11],
    blocking: u64,
    lost: u64,
}

impl StageClock {
    /// Runs `f`, adding its time to `stage`.
    pub fn time<R>(&mut self, stage: StageName, f: impl FnOnce() -> R) -> R {
        let started = Instant::now();
        let out = f();
        self.time[stage.index()] += started.elapsed();
        self.count[stage.index()] += 1;
        out
    }

    /// Adds `spent` to `stage`, timed by the caller.
    pub fn add(&mut self, stage: StageName, spent: Duration) {
        self.time[stage.index()] += spent;
        self.count[stage.index()] += 1;
    }

    /// One more host wait for the card.
    pub fn blocking(&mut self) {
        self.blocking += 1;
    }

    /// Hands over the lost pictures `pending` holds, counting them in the run's total.
    pub fn take_lost(&mut self, pending: &mut u32) -> u32 {
        let lost = std::mem::take(pending);
        self.lost += u64::from(lost);
        lost
    }

    /// Host waits for the card so far.
    #[must_use]
    pub fn blocking_calls(&self) -> u64 {
        self.blocking
    }

    /// Every stage this clock timed, with its time and count.
    #[must_use]
    pub fn totals(&self) -> Vec<(StageName, Duration, u64)> {
        STAGES
            .iter()
            .filter(|s| self.count[s.index()] > 0)
            .map(|&s| (s, self.time[s.index()], self.count[s.index()]))
            .collect()
    }
}

/// One stage's total over a run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StageTotal {
    /// The stage's label.
    pub stage: &'static str,
    /// Its time, seconds.
    pub seconds: f64,
    /// How often it ran.
    pub count: u64,
}

/// One run's figures: both threads' clocks, the frames, the ring.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunTotals {
    /// The request's video.
    pub video_ref: String,
    /// Shown frames ticketed.
    pub frames: u64,
    /// Frames a detector ran on.
    pub detector_frames: u64,
    /// Both threads' stage totals.
    pub stages: Vec<StageTotal>,
    /// Host waits for the card on the decode thread.
    pub blocking_dec: u64,
    /// Host waits for the card on the track thread.
    pub blocking_trk: u64,
    /// Pictures the decoder or the demuxer lost and the run went on without.
    pub decode_errors: u64,
    /// How the run ended, one of [`OUTCOMES`].
    pub outcome: &'static str,
    /// The ring at the end of the run (its peak bytes included).
    pub ring: RingTotals,
}

/// What the ring held, for the totals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct RingTotals {
    /// Slots at the end.
    pub slots: usize,
    /// The target at the end.
    pub target: usize,
    /// The most bytes the ring held at once.
    pub bytes_peak: usize,
    /// Growths the frame pool refused.
    pub growth_refused: u64,
}

impl From<RingStats> for RingTotals {
    fn from(s: RingStats) -> Self {
        Self {
            slots: s.slots,
            target: s.target,
            bytes_peak: s.bytes_peak,
            growth_refused: s.growth_refused,
        }
    }
}

/// Where the totals go at the end of a run.
pub type RunSink = Arc<dyn Fn(&RunTotals) + Send + Sync>;

/// The sink that logs: the totals as one debug log line.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn log_sink() -> RunSink {
    Arc::new(log_totals)
}

fn log_totals(totals: &RunTotals) {
    tracing::debug!(
        totals = %serde_json::to_string(totals).unwrap_or_default(),
        "video run totals"
    );
}

/// How a run can end: the closed list of the `outcome` label of `op_frame_engine_video_runs`.
pub const OUTCOMES: [&str; 9] = [
    "finished",
    "cancelled",
    "client_gone",
    "idle",
    "draining",
    "busy",
    "stopped",
    "refused",
    "fault",
];

/// The outcome of a run that ended with `cause` (`None`: it ran to its end).
#[must_use]
pub fn outcome_label(cause: Option<&StopCause>) -> &'static str {
    match cause {
        None => OUTCOMES[0],
        Some(StopCause::Cancelled) => OUTCOMES[1],
        Some(StopCause::ClientGone) => OUTCOMES[2],
        Some(StopCause::Idle) => OUTCOMES[3],
        Some(StopCause::Draining { .. }) => OUTCOMES[4],
        Some(StopCause::Busy(_)) => OUTCOMES[5],
        Some(StopCause::Stopped) => OUTCOMES[6],
        Some(StopCause::Refused(_)) => OUTCOMES[7],
        Some(StopCause::Fault(_)) => OUTCOMES[8],
    }
}

type Seconds = Counter<f64, AtomicU64>;

/// Label set of a series split by what was counted.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByKind {
    /// `shown` (frames ticketed to the track side) or `detector` (frames a detector ran on).
    pub kind: &'static str,
}

/// Label set of a series split by the stage of a video's two threads.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByVideoStage {
    /// A [`StageName::label`].
    pub stage: &'static str,
}

/// Label set of a series split by the video's thread.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByThread {
    /// `dec` (the decode thread) or `trk` (the track thread).
    pub thread: &'static str,
}

/// Label set of a series split by how a run ended.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByRunOutcome {
    /// One of [`OUTCOMES`].
    pub outcome: &'static str,
}

const FRAME_KINDS: [&str; 2] = ["shown", "detector"];
const THREADS: [&str; 2] = ["dec", "trk"];

/// The videos running now, read at each scrape: set once the service exists.
type RunningCount = Box<dyn Fn() -> u32 + Send + Sync>;

/// The video series of the engine process. Cheap to clone: clones share the counts.
#[derive(Clone)]
pub struct VideoMetrics {
    frames: Family<ByKind, Counter>,
    stage_seconds: Family<ByVideoStage, Seconds>,
    stage_calls: Family<ByVideoStage, Counter>,
    blocking_calls: Family<ByThread, Counter>,
    decode_errors: Counter,
    runs: Family<ByRunOutcome, Counter>,
    ring_slots: Gauge,
    running: Arc<OnceLock<RunningCount>>,
}

impl Default for VideoMetrics {
    /// Every series with each of its labels at zero, so a scrape sees the whole list before the
    /// first video runs.
    fn default() -> Self {
        let m = Self {
            frames: Family::default(),
            stage_seconds: Family::default(),
            stage_calls: Family::default(),
            blocking_calls: Family::default(),
            decode_errors: Counter::default(),
            runs: Family::default(),
            ring_slots: Gauge::default(),
            running: Arc::new(OnceLock::new()),
        };
        for kind in FRAME_KINDS {
            drop(m.frames.get_or_create(&ByKind { kind }));
        }
        for stage in STAGES {
            let label = ByVideoStage {
                stage: stage.label(),
            };
            drop(m.stage_seconds.get_or_create(&label));
            drop(m.stage_calls.get_or_create(&label));
        }
        for thread in THREADS {
            drop(m.blocking_calls.get_or_create(&ByThread { thread }));
        }
        for outcome in OUTCOMES {
            drop(m.runs.get_or_create(&ByRunOutcome { outcome }));
        }
        m
    }
}

impl VideoMetrics {
    /// Registers every series (the engine's `Metrics` calls this once).
    pub fn register(&self, registry: &mut Registry) {
        registry.register(
            "op_frame_engine_video_frames",
            "Frames of finished video runs, by kind: shown (ticketed to the track side) or \
             detector (a detector ran on it)",
            self.frames.clone(),
        );
        registry.register(
            "op_frame_engine_video_stage_seconds",
            "Wall seconds a finished video run's threads spent in each stage (vdec.* on the \
             decode thread, vtrk.* on the track thread); a rate over these seconds is the \
             stage's busy share, summed over the runs of the window",
            self.stage_seconds.clone(),
        );
        registry.register(
            "op_frame_engine_video_stage_calls",
            "Times each stage ran in finished video runs (the count behind the stage seconds)",
            self.stage_calls.clone(),
        );
        registry.register(
            "op_frame_engine_video_blocking_calls",
            "Host waits for the card in finished video runs, by thread: dec (decode) or trk \
             (track); divide by the shown frames for the waits per frame",
            self.blocking_calls.clone(),
        );
        registry.register(
            "op_frame_engine_video_decode_errors",
            "Pictures the decoder or the demuxer lost in finished video runs, which went on \
             without them",
            self.decode_errors.clone(),
        );
        registry.register(
            "op_frame_engine_video_runs",
            "Finished video runs, by how they ended",
            self.runs.clone(),
        );
        registry.register(
            "op_frame_engine_video_ring_slots",
            "Shown-frame slots the ring of the video run that ended last held at its end",
            self.ring_slots.clone(),
        );
        registry.register_collector(Box::new(LiveVideo(Arc::clone(&self.running))));
    }

    /// Gives the scrape the count of the videos running now (`op_frame_engine_video_slots_busy`,
    /// and from it `op_frame_engine_video_lookahead`). Set once; a later call changes nothing.
    pub fn set_running(&self, running: impl Fn() -> u32 + Send + Sync + 'static) {
        let _ = self.running.set(Box::new(running));
    }

    /// Adds one finished run's totals to the series. A stage or outcome outside the closed lists
    /// is logged and left out, never a new label value.
    pub fn record(&self, totals: &RunTotals) {
        for (kind, count) in [
            (FRAME_KINDS[0], totals.frames),
            (FRAME_KINDS[1], totals.detector_frames),
        ] {
            if let Some(series) = self.frames.get(&ByKind { kind }) {
                series.inc_by(count);
            }
        }
        for stage in &totals.stages {
            let label = ByVideoStage { stage: stage.stage };
            if let (Some(seconds), Some(calls)) =
                (self.stage_seconds.get(&label), self.stage_calls.get(&label))
            {
                seconds.inc_by(stage.seconds);
                calls.inc_by(stage.count);
            } else {
                tracing::error!(stage = stage.stage, "a video stage with no series");
            }
        }
        for (thread, count) in [
            (THREADS[0], totals.blocking_dec),
            (THREADS[1], totals.blocking_trk),
        ] {
            if let Some(series) = self.blocking_calls.get(&ByThread { thread }) {
                series.inc_by(count);
            }
        }
        self.decode_errors.inc_by(totals.decode_errors);
        if let Some(series) = self.runs.get(&ByRunOutcome {
            outcome: totals.outcome,
        }) {
            series.inc();
        } else {
            tracing::error!(outcome = totals.outcome, "a video outcome with no series");
        }
        self.ring_slots
            .set(i64::try_from(totals.ring.slots).unwrap_or(i64::MAX));
    }

    /// The engine's sink: the totals as one debug log line, then into the series.
    #[must_use]
    pub fn sink(&self) -> RunSink {
        let metrics = self.clone();
        Arc::new(move |totals: &RunTotals| {
            log_totals(totals);
            metrics.record(totals);
        })
    }
}

/// The gauges of the videos running now, read at each scrape (a gauge set when a run ends would
/// keep its last value long after the videos stopped).
struct LiveVideo(Arc<OnceLock<RunningCount>>);

impl fmt::Debug for LiveVideo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LiveVideo")
    }
}

impl Collector for LiveVideo {
    fn encode(&self, mut encoder: DescriptorEncoder) -> Result<(), fmt::Error> {
        let running = self.0.get().map_or(0, |count| count());
        for (name, help, value) in [
            (
                "op_frame_engine_video_slots_busy",
                "Videos running now (slots held)",
                running,
            ),
            (
                "op_frame_engine_video_lookahead",
                "Detector frames each video looks ahead (W) with the videos running now",
                lookahead(running),
            ),
        ] {
            let gauge = ConstGauge::new(i64::from(value));
            gauge.encode(encoder.encode_descriptor(name, help, None, gauge.metric_type())?)?;
        }
        Ok(())
    }
}

/// What the decode side counted over a run.
#[derive(Debug, Clone, Default)]
pub struct DecodeTotals {
    /// Its clock.
    pub clock: StageClock,
    /// Shown frames ticketed.
    pub frames: u64,
    /// Frames a detector ran on.
    pub detector_frames: u64,
    /// The ring at the end.
    pub ring: RingStats,
}

impl RunTotals {
    /// The totals of a run of `video_ref` from both sides' counts.
    #[must_use]
    pub fn of(
        video_ref: &str,
        outcome: &'static str,
        dec: &DecodeTotals,
        trk: &StageClock,
    ) -> Self {
        Self {
            video_ref: video_ref.to_owned(),
            frames: dec.frames,
            detector_frames: dec.detector_frames,
            stages: stage_totals(&dec.clock, trk),
            blocking_dec: dec.clock.blocking_calls(),
            blocking_trk: trk.blocking_calls(),
            decode_errors: dec.clock.lost,
            outcome,
            ring: dec.ring.into(),
        }
    }
}

/// The stage totals of both clocks, in stage order.
#[must_use]
pub fn stage_totals(dec: &StageClock, trk: &StageClock) -> Vec<StageTotal> {
    dec.totals()
        .into_iter()
        .chain(trk.totals())
        .map(|(s, t, count)| StageTotal {
            stage: s.label(),
            seconds: t.as_secs_f64(),
            count,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_adds_each_stage_and_counts_its_blocking_waits() {
        let mut dec = StageClock::default();
        let out = dec.time(StageName::Convert, || 7);
        dec.time(StageName::Convert, || ());
        dec.blocking();
        let mut trk = StageClock::default();
        trk.time(StageName::Answers, || ());
        assert_eq!(out, 7);
        assert_eq!(dec.blocking_calls(), 1);
        let totals = stage_totals(&dec, &trk);
        let labels: Vec<_> = totals.iter().map(|t| (t.stage, t.count)).collect();
        assert_eq!(labels, [("vdec.convert", 2), ("vtrk.answers", 1)]);
    }

    fn totals() -> RunTotals {
        let mut dec = StageClock::default();
        dec.add(StageName::Convert, Duration::from_millis(1500));
        dec.add(StageName::Convert, Duration::from_millis(500));
        dec.blocking();
        dec.blocking();
        dec.take_lost(&mut 2);
        let mut trk = StageClock::default();
        trk.add(StageName::Answers, Duration::from_millis(250));
        trk.blocking();
        let decoded = DecodeTotals {
            clock: dec,
            frames: 30,
            detector_frames: 15,
            ring: RingStats {
                slots: 5,
                ..RingStats::default()
            },
        };
        RunTotals::of("clip", "finished", &decoded, &trk)
    }

    fn text(metrics: &VideoMetrics) -> String {
        let mut registry = Registry::default();
        metrics.register(&mut registry);
        let mut text = String::new();
        prometheus_client::encoding::text::encode(&mut text, &registry).expect("encodes");
        text
    }

    #[test]
    fn a_runs_totals_become_the_series() {
        let metrics = VideoMetrics::default();
        let sink = metrics.sink();
        sink(&totals());
        sink(&totals());
        let text = text(&metrics);
        for line in [
            "op_frame_engine_video_frames_total{kind=\"shown\"} 60\n",
            "op_frame_engine_video_frames_total{kind=\"detector\"} 30\n",
            "op_frame_engine_video_stage_seconds_total{stage=\"vdec.convert\"} 4.0\n",
            "op_frame_engine_video_stage_calls_total{stage=\"vdec.convert\"} 4\n",
            "op_frame_engine_video_stage_seconds_total{stage=\"vtrk.answers\"} 0.5\n",
            "op_frame_engine_video_blocking_calls_total{thread=\"dec\"} 4\n",
            "op_frame_engine_video_blocking_calls_total{thread=\"trk\"} 2\n",
            "op_frame_engine_video_decode_errors_total 4\n",
            "op_frame_engine_video_runs_total{outcome=\"finished\"} 2\n",
            "op_frame_engine_video_runs_total{outcome=\"fault\"} 0\n",
            "op_frame_engine_video_ring_slots 5\n",
        ] {
            assert!(text.contains(line), "{line} in:\n{text}");
        }
    }

    #[test]
    fn every_stage_has_a_series_and_no_other_label_value_appears() {
        let metrics = VideoMetrics::default();
        let mut run = totals();
        run.stages.push(StageTotal {
            stage: "vdec.invented",
            seconds: 9.0,
            count: 9,
        });
        run.outcome = "invented";
        metrics.record(&run);
        let text = text(&metrics);
        for stage in STAGES {
            assert!(
                text.contains(&format!(
                    "op_frame_engine_video_stage_seconds_total{{stage=\"{}\"}}",
                    stage.label()
                )),
                "{}",
                stage.label()
            );
        }
        assert!(!text.contains("invented"), "{text}");
        let stage_series = text
            .lines()
            .filter(|l| l.starts_with("op_frame_engine_video_stage_seconds_total{"))
            .count();
        assert_eq!(stage_series, STAGES.len());
    }

    #[test]
    fn an_outcome_is_the_cause_that_ended_the_run() {
        use crate::video::proto::Refusal;
        let causes = [
            (None, "finished"),
            (Some(StopCause::Cancelled), "cancelled"),
            (Some(StopCause::ClientGone), "client_gone"),
            (Some(StopCause::Idle), "idle"),
            (Some(StopCause::Draining { resume_s: 1.0 }), "draining"),
            (Some(StopCause::Busy("pool".into())), "busy"),
            (Some(StopCause::Stopped), "stopped"),
            (Some(StopCause::Refused(Refusal::default())), "refused"),
            (Some(StopCause::Fault("x".into())), "fault"),
        ];
        for (cause, want) in &causes {
            assert_eq!(outcome_label(cause.as_ref()), *want);
        }
        let seen: Vec<&str> = causes.iter().map(|(_, label)| *label).collect();
        assert_eq!(seen, OUTCOMES);
    }

    #[test]
    fn the_live_gauges_are_read_at_each_scrape() {
        let metrics = VideoMetrics::default();
        let before = text(&metrics);
        assert!(
            before.contains("op_frame_engine_video_slots_busy 0\n"),
            "{before}"
        );
        assert!(
            before.contains("op_frame_engine_video_lookahead 4\n"),
            "{before}"
        );
        let running = Arc::new(std::sync::atomic::AtomicU32::new(3));
        let source = Arc::clone(&running);
        metrics.set_running(move || source.load(std::sync::atomic::Ordering::Relaxed));
        let busy = text(&metrics);
        assert!(
            busy.contains("op_frame_engine_video_slots_busy 3\n"),
            "{busy}"
        );
        assert!(
            busy.contains("op_frame_engine_video_lookahead 2\n"),
            "{busy}"
        );
        running.store(16, std::sync::atomic::Ordering::Relaxed);
        let full = text(&metrics);
        assert!(
            full.contains("op_frame_engine_video_slots_busy 16\n"),
            "{full}"
        );
        assert!(
            full.contains("op_frame_engine_video_lookahead 1\n"),
            "{full}"
        );
    }
}
