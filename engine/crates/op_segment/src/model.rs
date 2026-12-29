//! The model thread: SAM 3 on one OS thread behind a bounded queue.
//!
//! `sam3rs::Sam3` runs its calls one at a time on the GPU's single stream and is `Send` but not `Sync`
//! (docs.rs/sam3rs/0.4.0), so one thread owns it and reads jobs from a `crossbeam-channel` bounded
//! queue (docs.rs/crossbeam-channel/0.5.17). A full queue refuses the job at once. The contour work of
//! [`crate::build_candidates`] runs on this thread too: it keeps the masks (up to a few MB each) on one
//! thread and off the request path. Whether moving it to a blocking pool pays is measured at Gate 2.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, TrySendError, bounded};
use sam3rs::{Embedding, Precision, RgbImage, Sam3};
use tokio::sync::oneshot;

use crate::candidate::{Detected, Rules, build_candidates};
use crate::error::SegmentError;
use crate::masks::{Kept, MaskJob, run_masks};
use crate::segmenter::{
    Job, JobResult, MasksReply, MasksResult, PromptOutcome, Reply, Segmenter, Status,
};

/// The model thread's stack: Douglas-Peucker recurses along a contour.
const THREAD_STACK_BYTES: usize = 16 << 20;

/// Where the SAM 3 weights are and how they run.
#[derive(Debug, Clone)]
pub struct Sam3Config {
    /// The directory with `model.safetensors`, `vocab.json` and `merges.txt`.
    pub dir: PathBuf,
    /// `bf16` (default of the service), `tf32` or `fp32`.
    pub precision: Precision,
    /// How many jobs wait for the model thread.
    pub queue_capacity: usize,
}

/// What the model thread runs a job with; the real one is SAM 3, the tests' is a fake.
pub trait Engine: 'static {
    /// Run one job. A prompt that fails alone fails in its own slot of the answer.
    ///
    /// # Errors
    ///
    /// The error of the whole job (the image could not be encoded).
    fn run(&mut self, job: Job) -> JobResult;

    /// Run one mask job, as [`run_masks`] does.
    ///
    /// # Errors
    ///
    /// The error of the whole job.
    fn masks(&mut self, job: MaskJob) -> MasksResult;
}

/// What waits for the model thread.
enum Work {
    /// Words on a picture of any size.
    Words(Job, oneshot::Sender<JobResult>),
    /// Words and clicks on a square.
    Masks(MaskJob, oneshot::Sender<MasksResult>),
}

/// One model on one thread behind a bounded queue. Dropping it stops the thread after the job it runs.
pub struct SegmentModel {
    sender: Option<Sender<Work>>,
    status: Arc<RwLock<Status>>,
    thread: Option<JoinHandle<()>>,
    device: String,
}

impl SegmentModel {
    /// Load SAM 3 from `config.dir` on CUDA device 0 (the first visible GPU; the container's GPU
    /// placement chooses the card) and serve jobs from a queue of `config.queue_capacity`.
    /// Loading happens on the new thread: [`Status::Loading`] until it ends, [`Status::NotReady`] with
    /// the reason if it fails.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Stopped`] when the thread cannot be started.
    pub fn start_sam3(config: Sam3Config) -> Result<Self, SegmentError> {
        let Sam3Config {
            dir,
            precision,
            queue_capacity,
        } = config;
        Self::start("cuda:0", queue_capacity, move || {
            tracing::info!(dir = %dir.display(), %precision, "loading SAM 3");
            Sam3::load(&dir, 0, precision)
                .map(|model| Sam3Engine {
                    kept: Kept::default(),
                    model,
                })
                .map_err(|e| format!("SAM 3 did not load from {}: {e:#}", dir.display()))
        })
    }

    /// Start a model thread whose engine `load` builds on that thread.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Stopped`] when the thread cannot be started.
    pub fn start<E, L>(device: &str, queue_capacity: usize, load: L) -> Result<Self, SegmentError>
    where
        E: Engine,
        L: FnOnce() -> Result<E, String> + Send + 'static,
    {
        let (sender, receiver) = bounded::<Work>(queue_capacity.max(1));
        let status = Arc::new(RwLock::new(Status::Loading));
        let shared = Arc::clone(&status);
        let thread = std::thread::Builder::new()
            .name("segment-model".into())
            .stack_size(THREAD_STACK_BYTES)
            .spawn(move || match load() {
                Ok(engine) => {
                    set(&shared, Status::Ready);
                    tracing::info!("segmenter ready");
                    run_jobs(engine, &receiver, &shared);
                }
                Err(reason) => {
                    tracing::error!("{reason}");
                    set(&shared, Status::NotReady(reason));
                }
            })
            .map_err(|_| SegmentError::Stopped)?;
        Ok(Self {
            sender: Some(sender),
            status,
            thread: Some(thread),
            device: device.to_owned(),
        })
    }
}

/// Run jobs until the queue closes. A job whose caller already gave up is skipped; a panic in the
/// engine answers its job and ends the loop, with the model marked not ready.
fn run_jobs<E: Engine>(mut engine: E, receiver: &Receiver<Work>, status: &RwLock<Status>) {
    for work in receiver {
        let serving = match work {
            Work::Words(job, reply) => answer(job, reply, status, |job| engine.run(job)),
            Work::Masks(job, reply) => answer(job, reply, status, |job| engine.masks(job)),
        };
        if !serving {
            return;
        }
    }
}

/// Run one job and answer its caller, if there still is one. False once the engine has panicked.
fn answer<J, T>(
    job: J,
    reply: oneshot::Sender<Result<T, SegmentError>>,
    status: &RwLock<Status>,
    run: impl FnOnce(J) -> Result<T, SegmentError>,
) -> bool {
    if reply.is_closed() {
        return true;
    }
    if let Ok(result) = catch_unwind(AssertUnwindSafe(|| run(job))) {
        let _ = reply.send(result);
        return true;
    }
    // CUDA state after a panic is unknown: stop serving rather than answer from it.
    let reason = "the model thread panicked".to_owned();
    tracing::error!("{reason}");
    set(status, Status::NotReady(reason.clone()));
    let _ = reply.send(Err(SegmentError::Model(reason)));
    false
}

fn set(status: &RwLock<Status>, to: Status) {
    // A poisoned lock still holds a whole `Status`: the writers only assign.
    *status
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = to;
}

impl SegmentModel {
    /// Put `work` in the queue, or say why not.
    fn queue(&self, work: Work) -> Result<(), SegmentError> {
        match self.status() {
            Status::Ready => {}
            Status::Loading => return Err(SegmentError::NotReady("model still loading".into())),
            Status::NotReady(reason) => return Err(SegmentError::NotReady(reason)),
        }
        let sender = self.sender.as_ref().ok_or(SegmentError::Stopped)?;
        sender.try_send(work).map_err(|refused| match refused {
            TrySendError::Full(_) => SegmentError::QueueFull,
            TrySendError::Disconnected(_) => match self.status() {
                Status::NotReady(reason) => SegmentError::NotReady(reason),
                _ => SegmentError::Stopped,
            },
        })
    }
}

impl Segmenter for SegmentModel {
    fn status(&self) -> Status {
        self.status
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn device(&self) -> String {
        self.device.clone()
    }

    fn submit(&self, job: Job) -> Result<Reply, SegmentError> {
        let (reply, receive) = oneshot::channel();
        self.queue(Work::Words(job, reply))?;
        Ok(receive)
    }

    fn submit_masks(&self, job: MaskJob) -> Result<MasksReply, SegmentError> {
        let (reply, receive) = oneshot::channel();
        self.queue(Work::Masks(job, reply))?;
        Ok(receive)
    }
}

impl Drop for SegmentModel {
    fn drop(&mut self) {
        self.sender = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// SAM 3 through sam3rs: encode the image once, run each prompt on the encoding.
struct Sam3Engine {
    /// The last square's embedding; declared, and so dropped, before its model.
    kept: Kept<Embedding>,
    model: Sam3,
}

impl Engine for Sam3Engine {
    fn run(&mut self, job: Job) -> JobResult {
        let Job {
            image,
            prompts,
            return_masks,
        } = job;
        let (width, height) = (image.width, image.height);
        let rgb = RgbImage::new(width, height, image.rgb)
            .map_err(|e| SegmentError::BadImage(format!("{e:#}")))?;
        let embedding = self
            .model
            .encode(&rgb)
            .map_err(|e| SegmentError::Model(format!("{e:#}")))?;
        Ok(prompts
            .iter()
            .map(|prompt| -> PromptOutcome {
                let detections = self
                    .model
                    .detect(&embedding, &prompt.text, &[])
                    .map_err(|e| SegmentError::Model(format!("{e:#}")))?;
                let detected: Vec<Detected<'_>> = detections
                    .iter()
                    .enumerate()
                    .map(|(i, d)| Detected {
                        score: d.score,
                        bbox_px: d.bbox,
                        mask: detections.mask(i),
                    })
                    .collect();
                let rules = Rules {
                    min_score: prompt.min_score,
                    max_candidates: prompt.max_candidates,
                };
                build_candidates(&detected, width, height, rules, return_masks)
            })
            .collect())
    }

    fn masks(&mut self, job: MaskJob) -> MasksResult {
        run_masks(&self.model, &mut self.kept, job)
    }
}
