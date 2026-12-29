//! `SegmentPrompt`: a photo and prompts in (words, or points on an object), a mask for each out (plan 39
//! sections B and D5). The model, SAM 3, runs in another process, the segmenter.
//!
//! ```text
//! prompts, checked -> one decode -> the 1008x1008 square -> the segmenter -> boxes, scores, run lengths
//! ```
//!
//! | Module | Concern |
//! |---|---|
//! | `still` | one call on one picture: the order of the checks, the places, the square |
//! | `answer` | the answer, and the size rules of the contract |
//! | `remote` | the segmenter over gRPC: its state, polled, and one call |
//!
//! [`Masks`] is the seam between the call and what makes the masks: the segmenter beside a card, a
//! stand-in ([`crate::stub_masks`]) in the stub. The engine keeps nothing of a picture between two
//! calls; the segmenter does, and answers a later click on the same square from it.

mod answer;
mod remote;
mod still;

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use gpu_frame::TurnClass;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use op_vision_server::refusal::Refusal;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub use self::remote::{Polling, RemoteMasks};
pub(super) use self::still::segment_prompt;
use super::plan::VisionError;
use crate::admission::LIMIT_RETRY_AFTER;
use crate::settings::{Env, refuse};

/// The address of the segmenter; empty, this engine answers no prompt.
const SEGMENTER: &str = "OP_FRAME_ENGINE_SEGMENTER";
/// The mask calls of each of the segmenter's two queues that are with it or on their way at once: as many
/// as that queue holds. One more is refused before its photo is decoded.
const PLACES: usize = 16;
/// The hint of a segmenter that is not there yet, or is loading.
const SEGMENTER_RETRY: Duration = Duration::from_secs(5);

/// The segmenter's address as `lookup` sets it; `None` where it is empty or not set.
///
/// # Errors
///
/// A value that is no `host:port`.
pub(super) fn address(
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<String>, VisionError> {
    let Some(address) = Env(lookup).raw(SEGMENTER) else {
        return Ok(None);
    };
    let port = address
        .rsplit_once(':')
        .filter(|(host, _)| !host.is_empty() && !host.contains(['/', '@', ' ']))
        .and_then(|(_, port)| port.parse::<u16>().ok());
    if port.is_none() {
        refuse(format!("{SEGMENTER} is not host:port"))?;
    }
    Ok(Some(address))
}

/// One thing to find. It holds what a caller said, so it has no `Debug`.
#[derive(Clone)]
pub enum MaskPrompt {
    /// Everything that matches the words: at most `most` of them, those that score above `score_min`.
    Words {
        /// The words.
        text: String,
        /// The most candidates.
        most: u32,
        /// The score a candidate is above.
        score_min: f32,
    },
    /// The one object that is pointed at.
    Shape {
        /// Points on the object, in shares of the displayed picture.
        include: Vec<pb::Point>,
        /// Points that are not on it.
        exclude: Vec<pb::Point>,
        /// The least score its mask is answered with.
        score_min: f32,
    },
}

/// What is asked of the masks of one picture.
pub struct MaskAsk {
    /// The whole displayed picture as [`crate::branches::square`] makes it.
    pub square: Bytes,
    /// The size the run lengths are written for: the displayed picture's, smaller only where no run
    /// length is wanted and the picture is above the largest side of a mask.
    pub display: (u32, u32),
    /// What to find, in the order the results come back.
    pub prompts: Vec<MaskPrompt>,
    /// Whether each mask carries its run lengths.
    pub want_runs: bool,
    /// Whether each mask carries its outline.
    pub want_outlines: bool,
    /// What is left of the call's time.
    pub within: Duration,
    /// The call's class: it picks the segmenter's queue.
    pub class: TurnClass,
}

/// What the segmenter last said of itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskState {
    /// Nothing answers at its address, yet or any more.
    Unreachable,
    /// The model is loaded when a call needs it: not in memory now, or on its way there. A call is sent,
    /// and the segmenter waits for the load a while.
    OnDemand(String),
    /// The model is being loaded, and takes no call until it is.
    Loading(String),
    /// The model takes calls.
    Ready(String),
    /// The model did not load or has stopped, and serves nothing until an operator sees to it.
    Failed(String),
}

impl MaskState {
    /// The name of the model, once the segmenter has said it.
    pub(super) fn model(&self) -> Option<&str> {
        match self {
            Self::Unreachable => None,
            Self::OnDemand(model)
            | Self::Loading(model)
            | Self::Ready(model)
            | Self::Failed(model) => Some(model),
        }
    }

    /// Why no prompt is answered in this state; `None` while one is.
    pub(super) fn refusal(&self) -> Option<Refusal> {
        let waited = |reason| Refusal::new(reason).retry_after(SEGMENTER_RETRY);
        match self {
            Self::Unreachable => Some(waited(Reason::EngineNotReady)),
            Self::Loading(_) => Some(waited(Reason::ModelLoading)),
            Self::Failed(_) => Some(Refusal::new(Reason::ModelNotInstalled)),
            Self::OnDemand(_) | Self::Ready(_) => None,
        }
    }
}

/// What makes masks. A call that is dropped is let go of: its job does not run for nobody.
#[tonic::async_trait]
pub trait Masks: Send + Sync {
    /// The result of every prompt of `ask`, in its order.
    ///
    /// # Errors
    ///
    /// Why the call has no result at all.
    async fn shapes(&self, ask: MaskAsk) -> Result<Vec<pb::PromptResult>, Refusal>;

    /// The last thing known of it. It calls nobody and waits for nothing.
    fn state(&self) -> MaskState;
}

/// What takes the mask calls of this engine: what makes the masks, and the places of the calls.
pub struct MaskDesk {
    masks: Arc<dyn Masks>,
    /// The places of `live` and `interactive` calls.
    first: Arc<Semaphore>,
    /// The places of `bulk` and `backfill` calls, so that they never take a person's.
    second: Arc<Semaphore>,
}

impl MaskDesk {
    /// A desk over `masks`.
    #[must_use]
    pub fn new(masks: Arc<dyn Masks>) -> Self {
        Self {
            masks,
            first: Arc::new(Semaphore::new(PLACES)),
            second: Arc::new(Semaphore::new(PLACES)),
        }
    }

    pub(super) fn state(&self) -> MaskState {
        self.masks.state()
    }

    /// The place of one more call of `class`.
    fn place(&self, class: TurnClass) -> Result<OwnedSemaphorePermit, Refusal> {
        let places = if class.gives_way() {
            &self.second
        } else {
            &self.first
        };
        let taken = Arc::clone(places).try_acquire_owned();
        taken.map_err(|_| Refusal::new(Reason::QueueFull).retry_after(LIMIT_RETRY_AFTER))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(value: &'static str) -> Result<Option<String>, VisionError> {
        address(&move |name| (name == SEGMENTER).then(|| value.to_owned()))
    }

    #[test]
    fn the_segmenter_is_off_until_it_has_an_address() {
        assert_eq!(address(&|_| None).ok(), Some(None));
        assert_eq!(set("").ok(), Some(None));
        assert_eq!(set("  ").ok(), Some(None));
        let set_to = set(" segmenter:8001 ").ok();
        assert_eq!(set_to, Some(Some("segmenter:8001".to_owned())));
    }

    #[test]
    fn a_value_that_is_no_host_and_port_refuses_the_start() {
        for wrong in [
            "segmenter",
            ":8001",
            "segmenter:",
            "segmenter:port",
            "segmenter:99999",
            "http://segmenter:8001",
            "a b:1",
        ] {
            assert!(set(wrong).is_err(), "{wrong}");
        }
    }
}
