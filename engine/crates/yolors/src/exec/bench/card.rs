//! The card side of `yolors bench`: open the card, load the model once at the largest batch asked,
//! and time every batch size on its captured graph.
//!
//! Docs read: cudakit 0.3.0 `Gpu::device`/`compute_capability`;
//! the setup follows `tests/device_gpu.rs`.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::CapturedSession;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};

use super::{
    CUDAKIT_VERSION, Evidence, PSEUDO_RANDOM, Pin, PinError, Row, StatsError, sample, summarize,
};
use crate::SpecError;
use crate::arch::Spec;
use crate::exec::{DeviceError, DeviceSession, ModelFiles};
use crate::manifest::Manifest;

/// What to time.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    /// The model folder.
    pub model: &'a Path,
    /// Batch sizes, each timed on its own graph.
    pub batches: &'a [usize],
    /// The precision of the session.
    pub precision: Precision,
    /// Discarded runs.
    pub warmup: usize,
    /// Timed runs.
    pub samples: usize,
    /// The card's ordinal (`CUDA_DEVICE_ORDER=PCI_BUS_ID` numbering).
    pub device: u32,
    /// A pin of real preprocessed photos to feed; `None` feeds fixed pseudo-random pixels.
    pub inputs: Option<&'a Path>,
}

/// Why a bench could not run.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BenchError {
    /// The manifest or architecture was refused.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// The weights, the plan or the card refused or failed.
    #[error(transparent)]
    Device(#[from] DeviceError),
    /// The card or its runtime could not be opened.
    #[error("{0}")]
    Card(String),
    /// The `--inputs` file was refused.
    #[error(transparent)]
    Input(#[from] PinError),
    /// A figure was unusable.
    #[error(transparent)]
    Stats(#[from] StatsError),
    /// Zero timed runs.
    #[error("--samples must be at least 1")]
    NoSamples,
}

impl BenchError {
    /// Whether the fault is in what the caller passed (a usage error), not in the model or card.
    #[must_use]
    pub fn is_usage(&self) -> bool {
        matches!(self, Self::Input(_))
    }
}

fn card_error(what: &str, e: impl std::fmt::Display) -> BenchError {
    BenchError::Card(format!("{what}: {e}"))
}

/// Deterministic planar pixels, the same for every batch size and run.
fn pixels(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

/// Times every batch of `request`, calling `emit` with each finished row.
///
/// # Errors
///
/// [`BenchError`] for a refused model, a card that cannot be opened, a kernel area that is not
/// built into the binary, FP16 on a card below compute capability 8.0, or a failed run.
pub fn run(request: &Request<'_>, mut emit: impl FnMut(&Row)) -> Result<(), BenchError> {
    if request.samples == 0 {
        return Err(BenchError::NoSamples);
    }
    let manifest = Manifest::read(request.model)?;
    let spec = Spec::from_manifest(&manifest)?;
    let hw = manifest.input_hw()?;
    let pin = request.inputs.map(|path| Pin::read(path, hw)).transpose()?;
    let max_batch = request.batches.iter().copied().max().unwrap_or(1);

    let selected = DeviceSelection::new(request.device)
        .resolve_system()
        .map_err(|e| card_error("card", e))?;
    let runtime = Arc::new(
        NnRuntime::open(request.device as usize, Options::default())
            .map_err(|e| card_error("kernel runtime", e))?,
    );
    let device = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone())
            .map_err(|e| card_error("device", e))?,
    );
    let (_, total) = gpu_runtime::VramProbe::mem_info(device.as_ref())
        .map_err(|e| card_error("device memory", e))?;
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            device.clone(),
        )
        .map_err(|e| card_error("memory governor", e))?,
    );
    let staging = Arc::new(
        PinnedPool::new(device.clone(), 1 << 20, 2).map_err(|e| card_error("staging", e))?,
    );
    let store = WeightStore::new(
        device,
        governor,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(5),
    );

    let mut session = DeviceSession::with_precision(
        &runtime,
        (&store, &ModelId::new(&manifest.name)),
        ModelFiles {
            folder: request.model,
            manifest: &manifest,
            spec: &spec,
        },
        (hw, max_batch),
        (request.precision, &TuneTable::new()),
    )?;

    let capability = runtime.gpu().compute_capability();
    let evidence = Evidence {
        model: manifest.name.clone(),
        sha256: manifest.file.sha256,
        precision: request.precision.name().to_owned(),
        device: runtime.gpu().device().name().to_owned(),
        compute_capability: format!("{}.{}", capability.major, capability.minor),
        driver: CapturedSession::driver_release(),
        cudakit: CUDAKIT_VERSION.to_owned(),
        warmup: request.warmup,
        samples: request.samples,
    };

    for &batch in request.batches {
        let (input, label) = match &pin {
            Some(pin) => (pin.batch(batch), pin.label(batch)),
            None => (pixels(batch * 3 * hw.0 * hw.1), PSEUDO_RANDOM.to_owned()),
        };
        session.stage(batch, &input)?;
        let replay = sample(request.warmup, request.samples, || {
            session.time_replay(batch)
        })?;
        let (mut calls, mut reruns) = (0usize, 0usize);
        let full = sample(request.warmup, request.samples, || {
            let started = Instant::now();
            let outcome = session.run_at(request.precision, batch, &input)?;
            let ms = started.elapsed().as_secs_f32() * 1e3;
            // The warm-up's reruns are not part of the timed figure.
            if calls >= request.warmup {
                reruns += outcome.reran;
            }
            calls += 1;
            Ok::<_, DeviceError>(ms)
        })?;
        emit(&Row::new(
            &evidence,
            batch,
            label,
            summarize(&replay)?,
            summarize(&full)?,
            reruns,
        ));
    }
    Ok(())
}
