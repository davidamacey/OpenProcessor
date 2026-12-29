//! `AnalyzeVideo`: a clip sent as bytes in, what is on each sampled frame out, in time order.
//!
//! ```text
//! chunks -> scratch file -> facts, picked frames -> the video service of this process
//!        -> a still and its boxes -> the photo path (faces, text, plates, the frame's vector) -> frames in order
//! ```
//!
//! | Module | Concern |
//! |---|---|
//! | `call` | one call: the start, the chunks, the frames in order, its end |
//! | `spool` | the scratch file of a clip |
//! | `shares` | the part of the calls and of the scratch room one caller may hold |
//! | `frames` | which frames of the clip are answered |
//! | `tracks` | the boxes and tracks of the video service as the contract states them |
//! | `run` | the clip in the video service |
//! | `settings` | the switch and the scratch folder |
//!
//! [`Clips`] is the seam between the call and what looks at the frames: the video service on a card, a
//! stand-in ([`crate::stub_clips`]) in the stub.

mod call;
pub(crate) mod frames;
mod run;
pub(super) mod settings;
mod shares;
mod spool;
mod tracks;

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use gpu_frame::CallTurn;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{Sampling, TrackEnded, TrackedDetection};
use op_vision_server::refusal::Refusal;
use tokio::sync::watch;
use tokio_stream::Stream;

pub(super) use self::call::analyze_video;
use self::run::SERVING_IDLE;
pub use self::run::VideoClips;
use self::shares::{NoShare, Share, Shares};
use self::spool::{MAX_HELD_BYTES, Spool};
use super::plan::VisionError;
pub use crate::video::clip::ClipFile;

/// The longest clip: an hour of media.
pub(crate) const MAX_MEDIA: Duration = Duration::from_secs(3600);
/// The most calls that send, wait or are answered at once, however many clips find a place.
const MAX_CALLS: usize = 64;
/// How long the calls that still run get to end once the engine stops serving.
const STOP_WAIT: Duration = Duration::from_secs(10);

/// What is asked of the frames of a clip.
#[derive(Debug, Clone)]
pub struct ClipAsk {
    /// Which frames.
    pub sampling: Sampling,
    /// The most frames that are answered.
    pub most: usize,
    /// The objects of each frame; `None` when no detector runs.
    pub objects: Option<ObjectAsk>,
    /// Whose turn the clip is: the share and the class its model calls are queued in.
    pub turn: CallTurn,
    /// The caller's name.
    pub client: String,
}

/// The objects of the frames of a clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectAsk {
    /// The detector.
    pub model: String,
    /// The class names that are kept; empty keeps every class.
    pub classes: Vec<String>,
    /// Whether they are followed from frame to frame.
    pub follow: bool,
    /// The encoder of the tracks' appearance vectors.
    pub encoder: Option<String>,
}

/// One event of a clip.
#[derive(Debug, Clone, PartialEq)]
pub enum ClipEvent {
    /// A frame that was picked, in time order.
    Frame(ClipFrame),
    /// A track that ended.
    Track(TrackEnded),
    /// The last event.
    End(ClipEnd),
}

/// A picked frame, turned as it is shown.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipFrame {
    /// Its time, in microseconds from the start of the presentation.
    pub at_us: i64,
    /// Its width and height.
    pub size: (u32, u32),
    /// The frame as a picture file; `None` when none could be made.
    pub picture: Option<Bytes>,
    /// Every object found, by the class names of its detector.
    pub objects: Vec<TrackedDetection>,
}

/// How a clip ended.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClipEnd {
    /// The frames the decoder showed.
    pub decoded: u64,
    /// The first sample time that picks a frame over the most that may be answered.
    pub next: Option<Duration>,
    /// The time of the first missing frame of a file that breaks off.
    pub cut_us: Option<i64>,
    /// When the last frame of the video stops being shown.
    pub end_us: i64,
}

/// The events of a clip, [`ClipEvent::End`] last, or the refusal that ends them. Dropped, the clip is
/// let go of within a frame.
pub type ClipEvents = Pin<Box<dyn Stream<Item = Result<ClipEvent, Refusal>> + Send>>;

/// What looks at the frames of a clip.
#[tonic::async_trait]
pub trait Clips: Send + Sync {
    /// Starts on `clip`, and holds the file as long as it is read.
    ///
    /// # Errors
    ///
    /// Why the clip gives no event at all.
    async fn run(&self, clip: ClipFile, ask: ClipAsk) -> Result<ClipEvents, Refusal>;

    /// The most clips it takes at once, those that wait for their turn included: a clip above them would be
    /// refused once it was sent.
    fn places(&self) -> usize {
        MAX_CALLS
    }

    /// Takes no more clips, and returns when none is looked at any more.
    async fn finished(&self);
}

/// What takes the clips of this engine: what looks at them, the scratch files, and the calls that run.
pub struct Desk {
    clips: Arc<dyn Clips>,
    spool: Spool,
    calls: Shares,
    stop: watch::Sender<bool>,
}

impl Desk {
    /// A desk over `clips`, its scratch files in `spool`.
    #[must_use]
    pub fn new(clips: Arc<dyn Clips>, spool: ClipSpool) -> Self {
        let places = clips.places().min(MAX_CALLS);
        Self {
            clips,
            spool: spool.0,
            calls: Shares::new(places as u64),
            stop: watch::Sender::new(false),
        }
    }

    /// The place of one more call of `client`.
    fn call(&self, client: &str) -> Result<Share, Refusal> {
        let taken = self.calls.take(client, 1);
        taken.map_err(|none| {
            Refusal::new(match none {
                NoShare::All => Reason::QueueFull,
                NoShare::Own => Reason::ClientInFlightLimit,
            })
        })
    }

    /// Completes when the engine stops.
    async fn stopped(&self) {
        // the sender is this desk's own, so it is not gone while the desk is asked
        let _ = self.stop.subscribe().wait_for(|stop| *stop).await;
    }

    /// Ends the calls that run, each with its reason, and takes no more. A clip may take minutes: it is not
    /// waited for.
    pub(in crate::front) fn stop(&self) {
        self.stop.send_replace(true);
    }

    /// Ends the calls that still run, and returns when none of them holds the engine and no clip is
    /// looked at.
    pub async fn finished(&self) {
        self.stop();
        let ended = tokio::time::timeout(STOP_WAIT, self.calls.returned());
        if ended.await.is_err() {
            tracing::warn!("a clip's call did not end in time");
        }
        self.clips.finished().await;
    }
}

/// The scratch folder of the clips, opened and emptied.
#[derive(Debug)]
pub struct ClipSpool(Spool);

impl ClipSpool {
    /// The folder the settings name; `None` when this engine takes no clips. A folder that cannot be used is
    /// a line of the log and `None` too: the engine serves everything else.
    ///
    /// # Errors
    ///
    /// A setting that cannot be read.
    pub fn from_settings(
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, VisionError> {
        if !settings::on(lookup)? {
            return Ok(None);
        }
        let dir = settings::dir(lookup)?;
        let opened = Spool::open(&dir, MAX_HELD_BYTES)
            .inspect_err(|e| tracing::error!("this engine takes no clips: {}: {e}", dir.display()));
        Ok(opened.ok().map(Self))
    }

    /// The folder, as the video service of the clips is told its media root.
    #[must_use]
    pub fn root(&self) -> String {
        self.0.dir().display().to_string()
    }
}
