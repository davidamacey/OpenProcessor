//! A run whose frames were picked before it started: a clip of the task layer. The container's times
//! are known, so the run analyses the frames of a range and no others, runs its detectors on every
//! picked one, makes a still of each, and reads the file no further than they need. The product's
//! videos take their stills by a rate ([`super::sampling::StillSchedule`]) and do not come here.

use std::path::Path;
use std::sync::Arc;

use gpu_frame::CallTurn;
use gpu_video::VideoError;
use gpu_video::demux::{Packet, PacketSource, StreamInfo};

/// The file of a clip, which stays as long as anyone holds this: a read that was given up still has it.
pub type ClipFile = Arc<dyn AsRef<Path> + Send + Sync>;

/// A clip as the service runs it.
#[derive(Clone)]
pub struct ClipRun {
    /// Its frames.
    pub frames: Arc<ClipFrames>,
    /// How its model calls are queued: in its caller's share and class.
    pub turn: CallTurn,
    /// The name of the caller, whose clips have a share of the slots.
    pub client: String,
    /// The file, held until the run lets go of it.
    pub file: ClipFile,
}

/// The frames of a run, by presentation time in microseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipFrames {
    /// The frames that are answered, ascending, each once.
    pub picked: Vec<i64>,
    /// The first frame that is analysed. Those before it, back to their key frame, are decoded alone.
    pub first_us: i64,
    /// The last frame that is analysed.
    pub last_us: i64,
    /// The time of the last packet, in the order of the file, the decoder needs for them.
    pub feed_until_us: i64,
}

impl ClipFrames {
    /// Whether the frame at `at_us` is analysed.
    #[must_use]
    pub fn holds(&self, at_us: i64) -> bool {
        (self.first_us..=self.last_us).contains(&at_us)
    }

    /// Whether the frame at `at_us` is answered.
    #[must_use]
    pub fn picks(&self, at_us: i64) -> bool {
        self.picked.binary_search(&at_us).is_ok()
    }

    /// Where the file is read from, in seconds: half a microsecond after the first frame, so that a key
    /// frame of that very time is not passed over for its rounding.
    #[must_use]
    pub fn start_s(&self) -> f64 {
        (self.first_us as f64 + 0.5) / 1e6
    }
}

/// The packets of a file up to the last one a run needs.
pub(super) struct ClipSource {
    inner: Box<dyn PacketSource>,
    frames: Arc<ClipFrames>,
    fed: bool,
}

impl ClipSource {
    pub(super) fn new(inner: Box<dyn PacketSource>, frames: Arc<ClipFrames>) -> Self {
        Self {
            inner,
            frames,
            fed: false,
        }
    }
}

impl PacketSource for ClipSource {
    fn info(&self) -> &StreamInfo {
        self.inner.info()
    }

    fn seek(&mut self, t_s: f64) -> f64 {
        self.inner.seek(t_s)
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        if self.fed {
            return Ok(None);
        }
        let packet = self.inner.next_packet()?;
        self.fed = packet
            .as_ref()
            .is_some_and(|packet| packet.pts_us == self.frames.feed_until_us);
        Ok(packet)
    }
}

#[cfg(test)]
mod tests;
