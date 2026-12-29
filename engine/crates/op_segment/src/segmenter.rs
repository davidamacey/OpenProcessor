//! The interface the service holds: one model behind two bounded queues.

use tokio::sync::{oneshot, watch};

use crate::candidate::{Candidate, DEFAULT_MAX_CANDIDATES, DEFAULT_MIN_SCORE, MAX_CANDIDATES};
use crate::decode::DecodedImage;
use crate::error::SegmentError;
use crate::masks::{MaskJob, MaskOutcome};
use crate::queue::Priority;
use crate::residency::CardFacts;

/// The longest prompt text accepted, in bytes (the model's tokenizer reads far fewer).
pub const MAX_PROMPT_BYTES: usize = 512;

/// One text prompt of a job.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptSpec {
    /// What to segment for.
    pub text: String,
    /// Keep instances scoring strictly above this. The model itself keeps only scores above
    /// [`DEFAULT_MIN_SCORE`], so a lower floor changes nothing.
    pub min_score: f32,
    /// Keep at most this many, best first.
    pub max_candidates: usize,
}

impl PromptSpec {
    /// A prompt with the defaults of a request that sets neither number.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            min_score: DEFAULT_MIN_SCORE,
            max_candidates: DEFAULT_MAX_CANDIDATES,
        }
    }

    /// Refuse a prompt the model cannot take.
    ///
    /// # Errors
    ///
    /// [`SegmentError::BadPrompt`] for empty or over-long text, a `max_candidates` of 0 or above
    /// [`MAX_CANDIDATES`], or a `min_score` outside `[0, 1]`.
    pub fn validate(&self) -> Result<(), SegmentError> {
        if self.text.trim().is_empty() {
            return Err(SegmentError::BadPrompt("text_prompt is empty".into()));
        }
        if self.text.len() > MAX_PROMPT_BYTES {
            return Err(SegmentError::BadPrompt(format!(
                "text_prompt is over {MAX_PROMPT_BYTES} bytes"
            )));
        }
        if !(1..=MAX_CANDIDATES).contains(&self.max_candidates) {
            return Err(SegmentError::BadPrompt(format!(
                "max_candidates must be 1 to {MAX_CANDIDATES}"
            )));
        }
        if !(0.0..=1.0).contains(&self.min_score) {
            return Err(SegmentError::BadPrompt("min_score must be 0 to 1".into()));
        }
        Ok(())
    }
}

/// One image and the prompts to run on it: the image is encoded once, every prompt reads that encoding.
#[derive(Debug)]
pub struct Job {
    /// The image.
    pub image: DecodedImage,
    /// The prompts, in the order their results come back.
    pub prompts: Vec<PromptSpec>,
    /// Whether each candidate carries its polygon.
    pub return_masks: bool,
}

/// One prompt's result: its candidates, or why this prompt alone failed.
pub type PromptOutcome = Result<Vec<Candidate>, SegmentError>;
/// A job's results, one per prompt in order, or why the whole job failed.
pub type JobResult = Result<Vec<PromptOutcome>, SegmentError>;
/// The pending answer of a submitted job. It resolves once; dropping it takes a job that has not started
/// out of its queue.
pub type Reply = oneshot::Receiver<JobResult>;
/// A mask job's results, one per prompt in order, or why the whole job failed.
pub type MasksResult = Result<Vec<MaskOutcome>, SegmentError>;
/// The pending answer of a mask job, as [`Reply`] is of a job.
pub type MasksReply = oneshot::Receiver<MasksResult>;

/// Where the model is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// The weights are still loading. A model loaded at its start takes no job yet; one loaded on demand
    /// does, and runs it when it is there.
    Loading,
    /// The model will not load or has stopped, and will not without an operator. The text is the reason.
    NotReady(String),
    /// The model is loaded, and jobs are accepted.
    Ready,
    /// A model loaded on demand that is not on the card: a job loads it.
    Idle,
    /// As [`Status::Idle`], and the last load was refused for memory: the next job asks again.
    WaitingForMemory,
}

/// The model behind the service. The real one is [`crate::SegmentModel`]; the service's tests use a stub.
///
/// The methods with a body are those of a model that is loaded at its start and stays.
pub trait Segmenter: Send + Sync + 'static {
    /// Where the model is now.
    fn status(&self) -> Status;

    /// Whether the model is loaded when it is needed and given back when it is not.
    fn on_demand(&self) -> bool {
        false
    }

    /// The status, and every change of it.
    fn changes(&self) -> watch::Receiver<Status> {
        watch::channel(self.status()).1
    }

    /// Whether a job waits for a model that is not on the card and not loading.
    fn load_wanted(&self) -> bool {
        false
    }

    /// The card, and the memory a load is booked with.
    fn card(&self) -> CardFacts {
        CardFacts::default()
    }

    /// The caller that books the card's memory (`leases`) asked for the state, or has no room for the load
    /// that is wanted (`load_refused`).
    fn polled(&self, _leases: bool, _load_refused: bool) {}

    /// Start the load of a model that is on demand and not on the card, without waiting for it.
    fn load(&self) {}

    /// Give the card memory of an on-demand model back. Resolves to whether the model holds none; a model
    /// with a job, one that is loading and one that is loaded at its start are left as they are.
    fn unload(&self) -> oneshot::Receiver<bool> {
        let (reply, receive) = oneshot::channel();
        let _ = reply.send(false);
        receive
    }

    /// The device label `GET /health` reports.
    fn device(&self) -> String;

    /// Whether a job runs or waits now.
    fn busy(&self) -> bool;

    /// Queue a job in the second queue, without waiting for room.
    ///
    /// # Errors
    ///
    /// [`SegmentError::NotReady`] while the model takes no job ([`Status`]), [`SegmentError::QueueFull`]
    /// when the job's queue has no room (the caller answers 503, never waits), [`SegmentError::Stopped`]
    /// when the model thread is gone.
    fn submit(&self, job: Job) -> Result<Reply, SegmentError>;

    /// Queue a mask job in the queue of `priority`, with the refusals of [`Self::submit`].
    ///
    /// # Errors
    ///
    /// As [`Self::submit`].
    fn submit_masks(&self, job: MaskJob, priority: Priority) -> Result<MasksReply, SegmentError>;
}
