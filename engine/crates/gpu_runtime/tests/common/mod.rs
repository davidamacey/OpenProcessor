//! Shared fixtures: a fake card with its whole runtime stack, safetensors files, and a test model.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{
    EvictingGovernor, Fault, Job, JobError, LoadContext, LoadError, Model, ModelBuilder,
    ModelRegistry, NoSink, PinnedPool, PlanError, ResidentTensor, RuntimeSettings, ScratchArena,
    ScratchSlot, Sha256Digest, VramBudget, WeightFile, WeightStore,
};
use gpu_sched::{Batch, BatcherConfig, Class, FairnessKey, Submission, SystemClock};

pub const MIB: u64 = 1 << 20;

/// A fake card and everything the runtime builds on it.
pub struct Stack {
    pub dev: Arc<FakeDevice>,
    pub gov: Arc<EvictingGovernor>,
    pub store: Arc<WeightStore<FakeDevice>>,
    pub arena: ScratchArena<FakeDevice>,
    pub registry: ModelRegistry<FakeDevice>,
}

pub fn stack(budget_bytes: u64, slots: usize) -> Stack {
    let dev = Arc::new(FakeDevice::new(budget_bytes, budget_bytes));
    let budget = VramBudget {
        budget_bytes,
        headroom_bytes: 0,
        reserved_external_bytes: 0,
    };
    let probe = Arc::new(FakeProbe::new(budget_bytes, budget_bytes));
    let gov = Arc::new(EvictingGovernor::new(budget, probe).unwrap());
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 64, 2).unwrap());
    let store = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        Arc::clone(&gov),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(2),
    ));
    let arena = ScratchArena::new(Arc::clone(&dev), Arc::clone(&gov), slots).unwrap();
    let registry = ModelRegistry::new(
        Arc::clone(&dev),
        Arc::clone(&gov),
        Arc::clone(&store),
        arena.clone(),
        Arc::new(SystemClock),
        RuntimeSettings {
            slot_wait: Duration::from_millis(500),
            resize_wait: Duration::from_millis(500),
            setup_timeout: Duration::from_secs(5),
            shutdown_timeout: Duration::from_secs(5),
        },
    );
    Stack {
        dev,
        gov,
        store,
        arena,
        registry,
    }
}

/// A tensor of `len` bytes, each `fill`.
pub fn tensor(name: &str, len: usize, fill: u8) -> (String, Vec<u8>) {
    (name.to_owned(), vec![fill; len])
}

/// Write `tensors` as a safetensors file of u8 vectors in `dir`, and return its path and the
/// digest of each tensor.
pub fn write_file(
    dir: &Path,
    file: &str,
    tensors: &[(String, Vec<u8>)],
) -> (PathBuf, Vec<(String, Sha256Digest)>) {
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
        .iter()
        .map(|(n, b)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![b.len()], b)
                    .unwrap(),
            )
        })
        .collect();
    let path = dir.join(file);
    safetensors::serialize_to_file(views, None, &path).unwrap();
    let digests = tensors
        .iter()
        .map(|(n, b)| (n.clone(), Sha256Digest::of(b)))
        .collect();
    (path, digests)
}

/// One test job: a number to double, answered on a channel.
pub struct TestJob {
    pub value: u32,
    pub reply: Sender<Result<u32, JobError>>,
}

impl Job for TestJob {
    type Output = u32;

    fn finish(self, result: Result<u32, JobError>) {
        let _ = self.reply.send(result);
    }
}

pub fn job(value: u32) -> (TestJob, Receiver<Result<u32, JobError>>) {
    let (reply, rx) = mpsc::channel();
    (TestJob { value, reply }, rx)
}

pub fn submission(job: TestJob) -> Submission<TestJob, u32> {
    Submission {
        class: Class::Interactive,
        fairness: FairnessKey::default(),
        key: 0,
        deadline: None,
        item: job,
    }
}

/// What a test sets on the model and reads back from it.
#[derive(Default)]
pub struct Behaviour {
    /// A batch of more jobs than this runs out of device memory.
    pub oom_above: AtomicU32,
    /// Every batch runs out of device memory.
    pub always_oom: AtomicBool,
    /// A job with this value makes the model panic.
    pub panic_value: AtomicU32,
    pub batches: Mutex<Vec<usize>>,
    pub warmups: Mutex<Vec<u32>>,
}

impl Behaviour {
    pub fn new() -> Arc<Self> {
        let b = Self::default();
        b.oom_above.store(u32::MAX, Ordering::SeqCst);
        b.panic_value.store(u32::MAX, Ordering::SeqCst);
        Arc::new(b)
    }
}

pub struct TestModel {
    pub behaviour: Arc<Behaviour>,
    pub tensors: Vec<Arc<ResidentTensor<FakeDevice>>>,
}

impl Model<FakeDevice> for TestModel {
    type Job = TestJob;
    type Key = u32;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<FakeDevice>,
        batch: &Batch<TestJob, u32>,
    ) -> Result<Vec<u32>, Fault> {
        let n = batch.items.len();
        self.behaviour.batches.lock().unwrap().push(n);
        if self.behaviour.always_oom.load(Ordering::SeqCst)
            || n as u32 > self.behaviour.oom_above.load(Ordering::SeqCst)
        {
            return Err(Fault::OutOfMemory);
        }
        let panic_value = self.behaviour.panic_value.load(Ordering::SeqCst);
        assert!(
            batch.items.iter().all(|i| i.item.value != panic_value),
            "planted model panic"
        );
        Ok(batch.items.iter().map(|i| i.item.value * 2).collect())
    }

    fn warm_up(
        &mut self,
        _scratch: &mut ScratchSlot<FakeDevice>,
        batch_size: u32,
    ) -> Result<(), Fault> {
        self.behaviour.warmups.lock().unwrap().push(batch_size);
        Ok(())
    }
}

/// Builds a [`TestModel`] from a safetensors file; scratch grows with the batch size.
pub struct TestBuilder {
    pub path: PathBuf,
    pub manifest: Vec<(String, Sha256Digest)>,
    pub scratch_per_job: u64,
    pub behaviour: Arc<Behaviour>,
}

impl ModelBuilder<FakeDevice> for TestBuilder {
    type Model = TestModel;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        Ok(self.scratch_per_job * u64::from(batch_size))
    }

    fn build(&self, ctx: &LoadContext<'_, FakeDevice>) -> Result<TestModel, LoadError> {
        let file = WeightFile::open(&self.path)?;
        let tensors = file.tensors()?;
        let mut resident = Vec::new();
        for (name, digest) in &self.manifest {
            let view = tensors
                .tensor(name)
                .map_err(|_| gpu_runtime::WeightError::Missing(name.clone()))?;
            resident.push(ctx.weights.load(ctx.id, name, &view, *digest)?);
        }
        Ok(TestModel {
            behaviour: Arc::clone(&self.behaviour),
            tensors: resident,
        })
    }
}

pub fn batcher(max_batch: u32, preferred: &[u32]) -> BatcherConfig {
    BatcherConfig {
        preferred_batch_sizes: preferred.to_vec(),
        max_batch,
        max_queue_delay: Duration::from_millis(2),
        max_queue_size: 64,
    }
}

pub fn recv(rx: &Receiver<Result<u32, JobError>>) -> Result<u32, JobError> {
    rx.recv_timeout(Duration::from_secs(5)).expect("a reply")
}
