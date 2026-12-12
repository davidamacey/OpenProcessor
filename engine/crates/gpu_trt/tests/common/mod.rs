//! Helpers shared by the test files: a governor, device memory that hands out addresses, and a
//! detector-shaped fake plan.

#![allow(dead_code, reason = "each test file uses part of the helpers")]
#![expect(
    clippy::unwrap_used,
    reason = "the helpers outside #[test] functions are test code too, shared by every test file"
)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gpu_runtime::fake::FakeProbe;
use gpu_runtime::{EvictingGovernor, GpuError, ModelId, VramBudget};
use gpu_trt::fake::{FakePlan, FakeProfile, FakeTensor, FakeTrt};
use gpu_trt::{
    Allocator, DataType, DeviceBlock, DeviceMemory, IoMode, Logger, ProfileShape, Runtime,
    Severity, TensorFormat,
};

pub const MIB: u64 = 1 << 20;
pub const PLAN: &[u8] = b"fake detector plan";

pub fn governor(budget: u64) -> Arc<EvictingGovernor> {
    Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: budget,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(budget, budget)),
        )
        .unwrap(),
    )
}

/// How the fake device memory answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// 256-byte aligned blocks.
    Aligned,
    /// Blocks 16 bytes past a 256-byte boundary.
    Misaligned,
    /// Out of memory.
    Full,
    /// Panics.
    Panics,
}

/// Device memory that hands out increasing addresses and counts what is live.
pub struct Memory {
    next: AtomicU64,
    live: Arc<AtomicU64>,
    mode: Mutex<Mode>,
}

struct Held(u64, Arc<AtomicU64>);

impl Drop for Held {
    fn drop(&mut self) {
        self.1.fetch_sub(self.0, Ordering::SeqCst);
    }
}

impl Memory {
    pub fn new(mode: Mode) -> Arc<Self> {
        Arc::new(Self {
            next: AtomicU64::new(0x10_0000),
            live: Arc::default(),
            mode: Mutex::new(mode),
        })
    }

    pub fn live_bytes(&self) -> u64 {
        self.live.load(Ordering::SeqCst)
    }

    pub fn set_mode(&self, mode: Mode) {
        *self.mode.lock().unwrap() = mode;
    }
}

impl DeviceMemory for Memory {
    fn allocate(&self, bytes: u64) -> Result<DeviceBlock, GpuError> {
        let mode = *self.mode.lock().unwrap();
        match mode {
            Mode::Full => {
                return Err(GpuError::OutOfMemory {
                    bytes: bytes as usize,
                });
            }
            Mode::Panics => panic!("device memory callback panics"),
            Mode::Aligned | Mode::Misaligned => {}
        }
        let size = bytes.div_ceil(256).max(1) * 256;
        let mut address = self.next.fetch_add(size + 256, Ordering::SeqCst);
        if mode == Mode::Misaligned {
            address += 16;
        }
        self.live.fetch_add(bytes, Ordering::SeqCst);
        Ok(DeviceBlock::new(
            address,
            Held(bytes, Arc::clone(&self.live)),
        ))
    }
}

pub fn shape(name: &str, min: [i64; 4], opt: [i64; 4], max: [i64; 4]) -> ProfileShape {
    ProfileShape {
        name: name.to_owned(),
        min: min.to_vec(),
        opt: opt.to_vec(),
        max: max.to_vec(),
    }
}

/// A detector: a `uint8` image input, two map outputs, two profiles (640 square and 384 by 640), two
/// weight allocations.
pub fn detector_plan() -> FakePlan {
    let tensor = |name: &str, mode, dtype, shape: &[i64]| FakeTensor {
        name: name.to_owned(),
        mode,
        dtype,
        shape: shape.to_vec(),
        format: TensorFormat::Linear,
    };
    FakePlan {
        tensors: vec![
            tensor("images", IoMode::Input, DataType::Uint8, &[-1, 3, -1, -1]),
            tensor("boxes", IoMode::Output, DataType::Float, &[-1, 64, 8400]),
            tensor("scores", IoMode::Output, DataType::Float, &[-1, 80, 8400]),
        ],
        profiles: vec![
            FakeProfile {
                inputs: vec![shape(
                    "images",
                    [1, 3, 640, 640],
                    [8, 3, 640, 640],
                    [32, 3, 640, 640],
                )],
                device_memory: 3 * MIB,
            },
            FakeProfile {
                inputs: vec![shape(
                    "images",
                    [1, 3, 384, 640],
                    [8, 3, 384, 640],
                    [32, 3, 384, 640],
                )],
                device_memory: 2 * MIB,
            },
        ],
        weights: vec![4 * MIB, MIB],
        weight_alignment: 256,
    }
}

/// A fake with the detector plan registered, whose one logger is `logger`.
pub fn fake_logging(logger: Logger) -> FakeTrt {
    let fake = FakeTrt::with_logger(logger);
    fake.add_plan(PLAN, detector_plan());
    fake
}

/// A fake with the detector plan registered.
pub fn fake() -> FakeTrt {
    fake_logging(Logger::new(|_, _| {}))
}

/// Messages the logger received.
pub type Messages = Arc<Mutex<Vec<(Severity, String)>>>;

pub fn recording_logger() -> (Logger, Messages) {
    let messages: Messages = Arc::default();
    let sink = Arc::clone(&messages);
    let logger = Logger::new(move |severity, message| {
        sink.lock().unwrap().push((severity, message.to_owned()));
    });
    (logger, messages)
}

/// A runtime of `fake` over `memory` with a budget of `budget` bytes.
pub fn runtime(
    fake: &FakeTrt,
    memory: &Arc<Memory>,
    budget: u64,
) -> (Runtime, Arc<EvictingGovernor>) {
    let governor = governor(budget);
    let allocator = Allocator::new(
        Arc::clone(&governor),
        ModelId::new("detector"),
        Arc::clone(memory) as Arc<dyn DeviceMemory>,
    );
    let runtime = Runtime::new(fake, allocator).unwrap();
    (runtime, governor)
}
