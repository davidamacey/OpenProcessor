//! The model thread: SAM 3 on one OS thread behind two bounded queues ([`crate::queue`]).
//!
//! `sam3rs::Sam3` runs its calls one at a time on the GPU's single stream and is `Send` but not `Sync`
//! (docs.rs/sam3rs/0.4.0), so one thread owns it and takes jobs from the queues. A full queue refuses the
//! job at once. The contour work of [`crate::build_candidates`] runs on this thread too: it keeps the
//! masks (up to a few MB each) on one thread and off the request path. Whether moving it to a blocking
//! pool pays is measured at Gate 2.
//!
//! After a panic the thread runs nothing more: it answers its job and the waiting ones, and says so
//! ([`SegmentModel::panicked`]), for the process to end and be started again.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;

use sam3rs::{Embedding, Precision, RgbImage, Sam3};
use tokio::sync::{oneshot, watch};

use crate::candidate::{Detected, Rules, build_candidates};
use crate::error::SegmentError;
use crate::masks::{Kept, MaskJob, run_masks};
use crate::queue::{Priority, Queue, Refused, Waiting};
use crate::segmenter::{
    Job, JobResult, MasksReply, MasksResult, PromptOutcome, Reply, Segmenter, Status,
};

/// The model thread's stack: Douglas-Peucker recurses along a contour.
const THREAD_STACK_BYTES: usize = 16 << 20;
const PANICKED: &str = "the model thread panicked";

/// Where the SAM 3 weights are and how they run.
#[derive(Debug, Clone)]
pub struct Sam3Config {
    /// The directory with `model.safetensors`, `vocab.json` and `merges.txt`.
    pub dir: PathBuf,
    /// `bf16` (default of the service), `tf32` or `fp32`.
    pub precision: Precision,
    /// How many jobs wait for the model thread, in each of its two queues.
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

impl Work {
    /// Answer a job that will not run.
    fn stopped(self) {
        // a caller that has left needs no answer
        match self {
            Self::Words(_, reply) => drop(reply.send(Err(SegmentError::Stopped))),
            Self::Masks(_, reply) => drop(reply.send(Err(SegmentError::Stopped))),
        }
    }
}

impl Waiting for Work {
    fn abandoned(&self) -> bool {
        match self {
            Self::Words(_, reply) => reply.is_closed(),
            Self::Masks(_, reply) => reply.is_closed(),
        }
    }
}

/// What the model thread and its holder both see.
struct Shared {
    queue: Queue<Work>,
    status: RwLock<Status>,
    panicked: watch::Sender<bool>,
}

impl Shared {
    fn set(&self, to: Status) {
        // A poisoned lock still holds a whole `Status`: the writers only assign.
        *self
            .status
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = to;
    }

    /// The model thread panicked, and CUDA state after a panic is unknown: nothing more is served. Returns
    /// the jobs that were waiting, for the thread to answer.
    fn halt(&self) -> Vec<Work> {
        tracing::error!("{PANICKED}");
        self.set(Status::NotReady(PANICKED.to_owned()));
        let waiting = self.queue.fail();
        self.panicked.send_replace(true);
        waiting
    }
}

/// One model on one thread behind two bounded queues. Dropping it stops the thread once it has run the
/// jobs that are still waited for.
pub struct SegmentModel {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    device: String,
}

impl SegmentModel {
    /// Load SAM 3 from `config.dir` on CUDA device 0 (the first visible GPU; the container's GPU
    /// placement chooses the card) and serve jobs from two queues of `config.queue_capacity` each.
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
        let shared = Arc::new(Shared {
            queue: Queue::new(queue_capacity.max(1)),
            status: RwLock::new(Status::Loading),
            panicked: watch::Sender::new(false),
        });
        let served = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("segment-model".into())
            .stack_size(THREAD_STACK_BYTES)
            .spawn(move || match catch_unwind(AssertUnwindSafe(load)) {
                Ok(Ok(engine)) => {
                    served.set(Status::Ready);
                    tracing::info!("segmenter ready");
                    run_jobs(engine, &served);
                }
                Ok(Err(reason)) => {
                    tracing::error!("{reason}");
                    served.set(Status::NotReady(reason));
                }
                Err(_) => served.halt().into_iter().for_each(Work::stopped),
            })
            .map_err(|_| SegmentError::Stopped)?;
        Ok(Self {
            shared,
            thread: Some(thread),
            device: device.to_owned(),
        })
    }

    /// Reads true once the model thread has panicked: it serves nothing more, and the process that holds
    /// the model ends, so that it is started again.
    #[must_use]
    pub fn panicked(&self) -> watch::Receiver<bool> {
        self.shared.panicked.subscribe()
    }
}

/// Run jobs until the queues close or the engine panics.
fn run_jobs<E: Engine>(mut engine: E, shared: &Shared) {
    while let Some(work) = shared.queue.pop() {
        let serving = match work {
            Work::Words(job, reply) => answer(job, reply, shared, |job| engine.run(job)),
            Work::Masks(job, reply) => answer(job, reply, shared, |job| engine.masks(job)),
        };
        if !serving {
            // its drop may hang or panic with the card in an unknown state, and the process is ending
            std::mem::forget(engine);
            return;
        }
    }
}

/// Run one job and answer its caller. False once the engine has panicked; the waiting jobs are then
/// answered too.
fn answer<J, T>(
    job: J,
    reply: oneshot::Sender<Result<T, SegmentError>>,
    shared: &Shared,
    run: impl FnOnce(J) -> Result<T, SegmentError>,
) -> bool {
    if let Ok(result) = catch_unwind(AssertUnwindSafe(|| run(job))) {
        shared.queue.done();
        let _ = reply.send(result);
        return true;
    }
    let waiting = shared.halt();
    let _ = reply.send(Err(SegmentError::Model(PANICKED.to_owned())));
    waiting.into_iter().for_each(Work::stopped);
    false
}

impl SegmentModel {
    /// Put `work` in its queue, or say why not.
    fn queue(&self, priority: Priority, work: Work) -> Result<(), SegmentError> {
        match self.status() {
            Status::Ready => {}
            Status::Loading => return Err(SegmentError::NotReady("model still loading".into())),
            Status::NotReady(reason) => return Err(SegmentError::NotReady(reason)),
        }
        self.shared
            .queue
            .push(priority, work)
            .map_err(|refused| match refused {
                Refused::Full => SegmentError::QueueFull,
                Refused::Closed => match self.status() {
                    Status::NotReady(reason) => SegmentError::NotReady(reason),
                    _ => SegmentError::Stopped,
                },
            })
    }
}

impl Segmenter for SegmentModel {
    fn status(&self) -> Status {
        self.shared
            .status
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn device(&self) -> String {
        self.device.clone()
    }

    fn busy(&self) -> bool {
        self.shared.queue.busy()
    }

    fn submit(&self, job: Job) -> Result<Reply, SegmentError> {
        let (reply, receive) = oneshot::channel();
        self.queue(Priority::Second, Work::Words(job, reply))?;
        Ok(receive)
    }

    fn submit_masks(&self, job: MaskJob, priority: Priority) -> Result<MasksReply, SegmentError> {
        let (reply, receive) = oneshot::channel();
        self.queue(priority, Work::Masks(job, reply))?;
        Ok(receive)
    }
}

impl Drop for SegmentModel {
    fn drop(&mut self) {
        self.shared.queue.close();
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
