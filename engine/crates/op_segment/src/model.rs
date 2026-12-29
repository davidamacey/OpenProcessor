//! The model thread: SAM 3 on one OS thread behind two bounded queues ([`crate::queue`]).
//!
//! `sam3rs::Sam3` runs its calls one at a time on the GPU's single stream and is `Send` but not `Sync`
//! (docs.rs/sam3rs/0.4.0), so one thread owns it and takes jobs from the queues. A full queue refuses the
//! job at once. The contour work of [`crate::build_candidates`] runs on this thread too: it keeps the
//! masks (up to a few MB each) on one thread and off the request path. Whether moving it to a blocking
//! pool pays is measured at Gate 2.
//!
//! A model loaded on demand ([`SegmentModel::start_on_demand`]) is loaded and given back by the same
//! thread, as [`crate::residency`] decides: jobs wait in their queues for it, and one that comes while it
//! is given back waits for the next load.
//!
//! After a panic the thread runs nothing more: it answers its job and the waiting ones, and says so
//! ([`SegmentModel::panicked`]), for the process to end and be started again.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use sam3rs::{Embedding, Precision, RgbImage, Sam3};
use tokio::sync::{oneshot, watch};

use crate::candidate::{Detected, Rules, build_candidates};
use crate::error::SegmentError;
use crate::masks::{Kept, MaskJob, run_masks};
use crate::queue::{Decision, Next, Priority, Queue, Refused, Waiting};
use crate::residency::{CardFacts, LoadError, OnDemand, Residency, Step, room};
use crate::segmenter::{
    Job, JobResult, MasksReply, MasksResult, PromptOutcome, Reply, Segmenter, Status,
};

/// The model thread's stack: Douglas-Peucker recurses along a contour.
const THREAD_STACK_BYTES: usize = 16 << 20;
const PANICKED: &str = "the model thread panicked";
const STILL_LOADING: &str = "model still loading";
/// The files of a weights directory.
const WEIGHT_FILES: [&str; 3] = ["model.safetensors", "vocab.json", "merges.txt"];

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
    fn fail(self, why: impl FnOnce() -> SegmentError) {
        // a caller that has left needs no answer
        match self {
            Self::Words(_, reply) => drop(reply.send(Err(why()))),
            Self::Masks(_, reply) => drop(reply.send(Err(why()))),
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
    status: watch::Sender<Status>,
    panicked: watch::Sender<bool>,
    residency: Mutex<Residency>,
    on_demand: bool,
}

impl Shared {
    fn set(&self, to: Status) {
        self.status.send_replace(to);
    }

    fn status(&self) -> Status {
        self.status.borrow().clone()
    }

    /// Never held while the queue is asked for: the queue's decision takes it.
    fn residency(&self) -> MutexGuard<'_, Residency> {
        // a poisoned lock still holds whole flags: the writers only assign
        self.residency
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The model thread panicked, and CUDA state after a panic is unknown: nothing more is served. Answers
    /// the jobs that were waiting.
    fn halt(&self) {
        tracing::error!("{PANICKED}");
        self.set(Status::NotReady(PANICKED.to_owned()));
        let waiting = self.queue.fail();
        self.panicked.send_replace(true);
        waiting.into_iter().for_each(stopped);
    }

    /// The card has no room for the model: the jobs that waited for it are told, and the next asks again.
    fn refuse(&self) {
        self.residency().settle();
        self.set(Status::WaitingForMemory);
        for work in self.queue.drain() {
            work.fail(|| SegmentError::WaitingForMemory);
        }
    }
}

fn stopped(work: Work) {
    work.fail(|| SegmentError::Stopped);
}

/// What loads a model that is loaded on demand, on the model thread.
struct Loader<E> {
    rules: OnDemand,
    load: Box<dyn FnMut() -> Result<E, LoadError>>,
}

/// One model on one thread behind two bounded queues. Dropping it stops the thread once it has run the
/// jobs that are still waited for; a model that is not loaded runs none.
pub struct SegmentModel {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    device: String,
    card: CardFacts,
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
            load_sam3(&dir, precision).map_err(|e| match e {
                LoadError::Memory(reason) | LoadError::Broken(reason) => reason,
            })
        })
    }

    /// As [`Self::start_sam3`], with the model loaded when a job needs it and given back as `rules` says.
    /// A directory that does not hold the weights is [`Status::NotReady`] from the start.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Stopped`] when the thread cannot be started.
    pub fn start_sam3_on_demand(
        config: Sam3Config,
        mut rules: OnDemand,
    ) -> Result<Self, SegmentError> {
        let Sam3Config {
            dir,
            precision,
            queue_capacity,
        } = config;
        rules.fault = rules.fault.or_else(|| {
            let missing = WEIGHT_FILES.iter().find(|file| !dir.join(file).is_file())?;
            Some(format!("SAM 3 has no {missing} in {}", dir.display()))
        });
        Self::start_on_demand("cuda:0", queue_capacity, rules, move || {
            load_sam3(&dir, precision)
        })
    }

    /// Start a model thread whose engine `load` builds on that thread, once, now.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Stopped`] when the thread cannot be started.
    pub fn start<E, L>(device: &str, queue_capacity: usize, load: L) -> Result<Self, SegmentError>
    where
        E: Engine,
        L: FnOnce() -> Result<E, String> + Send + 'static,
    {
        let residency = Residency::new(Arc::new(Instant::now), None);
        Self::spawn(
            device,
            queue_capacity,
            (Status::Loading, residency, false),
            move |shared| match catch_unwind(AssertUnwindSafe(load)) {
                Ok(Ok(engine)) => {
                    shared.set(Status::Ready);
                    tracing::info!("segmenter ready");
                    serve(Some(engine), None, shared);
                }
                Ok(Err(reason)) => {
                    tracing::error!("{reason}");
                    shared.set(Status::NotReady(reason));
                }
                Err(_) => shared.halt(),
            },
        )
    }

    /// Start a model thread whose engine `load` builds on that thread each time `rules` says so.
    ///
    /// # Errors
    ///
    /// [`SegmentError::Stopped`] when the thread cannot be started.
    pub fn start_on_demand<E, L>(
        device: &str,
        queue_capacity: usize,
        rules: OnDemand,
        load: L,
    ) -> Result<Self, SegmentError>
    where
        E: Engine,
        L: FnMut() -> Result<E, LoadError> + Send + 'static,
    {
        let residency = Residency::new(Arc::clone(&rules.clock), rules.idle_unload);
        let status = match &rules.fault {
            Some(reason) => {
                tracing::error!("{reason}");
                Status::NotReady(reason.clone())
            }
            None => Status::Idle,
        };
        Self::spawn(
            device,
            queue_capacity,
            (status, residency, true),
            move |shared| {
                let loader = Loader {
                    rules,
                    load: Box::new(load),
                };
                serve(None, Some(loader), shared);
            },
        )
    }

    fn spawn(
        device: &str,
        queue_capacity: usize,
        (status, residency, on_demand): (Status, Residency, bool),
        run: impl FnOnce(&Shared) + Send + 'static,
    ) -> Result<Self, SegmentError> {
        let shared = Arc::new(Shared {
            queue: Queue::new(queue_capacity.max(1)),
            status: watch::Sender::new(status),
            panicked: watch::Sender::new(false),
            residency: Mutex::new(residency),
            on_demand,
        });
        let served = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("segment-model".into())
            .stack_size(THREAD_STACK_BYTES)
            .spawn(move || run(&served))
            .map_err(|_| SegmentError::Stopped)?;
        Ok(Self {
            shared,
            thread: Some(thread),
            device: device.to_owned(),
            card: CardFacts::default(),
        })
    }

    /// The same model, saying this of its card.
    #[must_use]
    pub fn with_card(mut self, card: CardFacts) -> Self {
        self.card = card;
        self
    }

    /// Reads true once the model thread has panicked: it serves nothing more, and the process that holds
    /// the model ends, so that it is started again.
    #[must_use]
    pub fn panicked(&self) -> watch::Receiver<bool> {
        self.shared.panicked.subscribe()
    }
}

/// SAM 3 of `dir` on device 0. A card with no room is told apart from a load that will never work.
fn load_sam3(dir: &Path, precision: Precision) -> Result<Sam3Engine, LoadError> {
    tracing::info!(dir = %dir.display(), %precision, "loading SAM 3");
    Sam3::load(dir, 0, precision)
        .map(|model| Sam3Engine {
            kept: Kept::default(),
            model,
        })
        .map_err(|e| {
            let fault = format!("{e:#}");
            let reason = format!("SAM 3 did not load from {}: {fault}", dir.display());
            if out_of_memory(&fault) {
                LoadError::Memory(reason)
            } else {
                LoadError::Broken(reason)
            }
        })
}

/// Whether the driver's or cuBLAS' error says the card had no room: `CUDA_ERROR_OUT_OF_MEMORY` (cudarc
/// writes the code's name), `CUBLAS_STATUS_ALLOC_FAILED`.
fn out_of_memory(error: &str) -> bool {
    error.contains("OUT_OF_MEMORY") || error.contains("ALLOC_FAILED")
}

/// Run jobs, and load and give back an on-demand model, until the queues close or the engine panics.
fn serve<E: Engine>(mut engine: Option<E>, mut loader: Option<Loader<E>>, shared: &Shared) {
    loop {
        let loaded = engine.is_some();
        let next = shared.queue.next(|waiting| {
            let decision = shared.residency().next(loaded, waiting);
            // said under the queue's lock: a job that gets in from here on waits for the next load
            if loaded && decision == Decision::Act(Step::Unload) {
                shared.set(Status::Idle);
            }
            decision
        });
        match next {
            Next::Job(work) => {
                // somebody came before the model was given back
                shared.residency().answer_unloads(false);
                let Some(model) = engine.as_mut() else {
                    stopped(work);
                    continue;
                };
                let serving = match work {
                    Work::Words(job, reply) => answer(job, reply, shared, |job| model.run(job)),
                    Work::Masks(job, reply) => answer(job, reply, shared, |job| model.masks(job)),
                };
                if !serving {
                    // its drop may hang or panic with the card in an unknown state, and the process is
                    // ending
                    std::mem::forget(engine);
                    return;
                }
                shared.residency().used();
            }
            Next::Act(Step::Load) => {
                if let Some(loader) = loader.as_mut() {
                    engine = load(loader, shared);
                }
            }
            Next::Act(Step::Refuse) => shared.refuse(),
            Next::Act(Step::Unload) => {
                if let Some(model) = engine.take() {
                    if catch_unwind(AssertUnwindSafe(move || drop(model))).is_err() {
                        shared.halt();
                        shared.residency().answer_unloads(false);
                        return;
                    }
                    tracing::info!("the model is unloaded");
                }
                shared.residency().answer_unloads(true);
            }
            Next::Closed => break,
        }
    }
    // they waited for a load that will not happen
    shared.queue.fail().into_iter().for_each(stopped);
    shared.residency().answer_unloads(false);
}

/// One load of an on-demand model, if the card has room for it.
fn load<E>(loader: &mut Loader<E>, shared: &Shared) -> Option<E> {
    shared.residency().settle();
    shared.set(Status::Loading);
    if let Err(why) = room(&*loader.rules.card, loader.rules.need_bytes) {
        tracing::warn!("the model is not loaded: {why}");
        shared.refuse();
        return None;
    }
    match catch_unwind(AssertUnwindSafe(|| (loader.load)())) {
        Ok(Ok(engine)) => {
            shared.set(Status::Ready);
            let mut residency = shared.residency();
            // a `Load` that came while this one ran is answered by it
            residency.settle();
            residency.used();
            drop(residency);
            tracing::info!("segmenter ready");
            Some(engine)
        }
        Ok(Err(LoadError::Memory(why))) => {
            tracing::warn!("{why}");
            shared.refuse();
            None
        }
        Ok(Err(LoadError::Broken(reason))) => {
            tracing::error!("{reason}");
            shared.set(Status::NotReady(reason.clone()));
            for work in shared.queue.fail() {
                work.fail(|| SegmentError::NotReady(reason.clone()));
            }
            None
        }
        Err(_) => {
            shared.halt();
            None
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
    shared.halt();
    let _ = reply.send(Err(SegmentError::Model(PANICKED.to_owned())));
    false
}

impl SegmentModel {
    /// Put `work` in its queue, or say why not.
    fn queue(&self, priority: Priority, work: Work) -> Result<(), SegmentError> {
        match self.shared.status() {
            Status::NotReady(reason) => return Err(SegmentError::NotReady(reason)),
            // a model loaded on demand takes the job and is loaded for it
            Status::Loading | Status::Idle | Status::WaitingForMemory if !self.shared.on_demand => {
                return Err(SegmentError::NotReady(STILL_LOADING.to_owned()));
            }
            _ => {}
        }
        self.shared
            .queue
            .push(priority, work)
            .map_err(|refused| match refused {
                Refused::Full => SegmentError::QueueFull,
                Refused::Closed => match self.shared.status() {
                    Status::NotReady(reason) => SegmentError::NotReady(reason),
                    _ => SegmentError::Stopped,
                },
            })
    }
}

impl Segmenter for SegmentModel {
    fn status(&self) -> Status {
        self.shared.status()
    }

    fn on_demand(&self) -> bool {
        self.shared.on_demand
    }

    fn changes(&self) -> watch::Receiver<Status> {
        self.shared.status.subscribe()
    }

    fn load_wanted(&self) -> bool {
        matches!(
            self.shared.status(),
            Status::Idle | Status::WaitingForMemory
        ) && self.shared.queue.waiting()
    }

    fn card(&self) -> CardFacts {
        self.card.clone()
    }

    fn polled(&self, leases: bool, load_refused: bool) {
        if !self.shared.on_demand || !(leases || load_refused) {
            return;
        }
        let wanted = self.load_wanted();
        {
            let mut residency = self.shared.residency();
            if leases {
                residency.leased();
            }
            if load_refused && wanted {
                residency.refuse();
            }
        }
        self.shared.queue.wake();
    }

    fn load(&self) {
        // said before the thread takes it up, so that whoever asks next does not read it as idle
        let told = self.shared.status.send_if_modified(|status| {
            let absent = matches!(status, Status::Idle | Status::WaitingForMemory);
            if absent {
                *status = Status::Loading;
            }
            absent
        });
        if told {
            self.shared.residency().ask();
            self.shared.queue.wake();
        }
    }

    fn unload(&self) -> oneshot::Receiver<bool> {
        let (reply, receive) = oneshot::channel();
        let left_as_it_is = !self.shared.on_demand
            || self.shared.queue.busy()
            || matches!(self.shared.status(), Status::NotReady(_) | Status::Loading);
        if left_as_it_is {
            let _ = reply.send(false);
        } else {
            // the thread answers, so that "unloaded" is said only once a model being dropped is gone
            self.shared.residency().unload_wanted(reply);
            self.shared.queue.wake();
        }
        receive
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
