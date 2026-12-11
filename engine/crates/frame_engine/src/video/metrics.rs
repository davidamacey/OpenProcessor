//! The stage timers of a video run (plan 06b section 8): each thread keeps a [`StageClock`], and
//! the run's [`RunTotals`] go to the service's [`RunSink`] when the run ends (a debug log in the
//! engine; the gate rig writes them as JSON lines). No Prometheus series: the video's series are
//! plan 05's P7.5. The stage names line up with an `nsys --trace=cuda,osrt` timeline by thread
//! (`video-trk-<n>` and the run's blocking thread).

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;

use super::ring::RingStats;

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

/// The engine's sink: the totals as one debug log line.
#[must_use]
pub fn log_sink() -> RunSink {
    Arc::new(|totals: &RunTotals| {
        tracing::debug!(
            totals = %serde_json::to_string(totals).unwrap_or_default(),
            "video run totals"
        );
    })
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
    pub fn of(video_ref: &str, dec: &DecodeTotals, trk: &StageClock) -> Self {
        Self {
            video_ref: video_ref.to_owned(),
            frames: dec.frames,
            detector_frames: dec.detector_frames,
            stages: stage_totals(&dec.clock, trk),
            blocking_dec: dec.clock.blocking_calls(),
            blocking_trk: trk.blocking_calls(),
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
}
