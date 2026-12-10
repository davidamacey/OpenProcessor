//! `yolors bench`: the timing of a model's captured graphs on a card, as rows of evidence.
//!
//! Per model, precision and batch size, two figures sit side by side: the **replay** (CUDA events
//! around the graph launch only, the input already on the card; the quantity a `TensorRT` arm timed
//! with a CUDA graph and a device input reports) and the full **run** (upload, replay, overflow
//! flag, read-back, FP32 rerun of an overflowed image; host clock). Each is the median of
//! `samples` runs after `warmup` discarded ones, with the 10th and 90th percentile beside it.
//!
//! This file holds what needs no card (the statistics, the sampling loop, the row schema); the
//! card side is the private `card` module.

mod card;
mod pin;

use serde::Serialize;

pub use card::{BenchError, Request, run};
pub use pin::{Pin, PinError};

/// The `input` of a row fed the fixed pseudo-random pixels.
pub const PSEUDO_RANDOM: &str = "pseudo-random";

/// The batch sizes of plan 05's row D0.
pub const DEFAULT_BATCHES: [usize; 5] = [1, 8, 16, 32, 64];

/// The cudakit the workspace pins (`engine/Cargo.toml`; a test keeps the two equal).
pub const CUDAKIT_VERSION: &str = "0.3.0";

/// Why a batch list was refused.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("{0}")]
pub struct BatchList(String);

/// Parses `1,8,16`: whole numbers of at least 1, each once, in the order given.
///
/// # Errors
///
/// [`BatchList`] naming the entry that is not a batch size.
pub fn parse_batches(text: &str) -> Result<Vec<usize>, BatchList> {
    let mut out = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        let n: usize = part
            .parse()
            .map_err(|_| BatchList(format!("{part:?} is not a whole number of images")))?;
        if n == 0 {
            return Err(BatchList("a batch holds at least 1 image".into()));
        }
        if out.contains(&n) {
            return Err(BatchList(format!("batch {n} is listed twice")));
        }
        out.push(n);
    }
    Ok(out)
}

/// Median and the 10th and 90th percentile of a set of times, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Stats {
    /// The middle value (the mean of the two middle ones for an even count).
    pub median: f32,
    /// The 10th percentile.
    pub p10: f32,
    /// The 90th percentile.
    pub p90: f32,
}

/// Why no statistics could be made.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum StatsError {
    /// No samples.
    #[error("no samples to summarise")]
    Empty,
    /// A time that is not a finite number.
    #[error("a sample is not a finite time")]
    NotFinite,
}

/// The statistics of `times`: percentiles by linear interpolation between ranks (the default of
/// `NumPy`'s `percentile`).
///
/// # Errors
///
/// [`StatsError`] for no samples or a non-finite one.
pub fn summarize(times: &[f32]) -> Result<Stats, StatsError> {
    if times.is_empty() {
        return Err(StatsError::Empty);
    }
    if times.iter().any(|t| !t.is_finite()) {
        return Err(StatsError::NotFinite);
    }
    let mut sorted = times.to_vec();
    sorted.sort_by(f32::total_cmp);
    let at = |q: f64| {
        let rank = q * (sorted.len() - 1) as f64;
        let (lo, frac) = (rank.floor() as usize, rank.fract());
        let hi = (lo + 1).min(sorted.len() - 1);
        (f64::from(sorted[lo]) * (1.0 - frac) + f64::from(sorted[hi]) * frac) as f32
    };
    Ok(Stats {
        median: at(0.5),
        p10: at(0.1),
        p90: at(0.9),
    })
}

/// Calls `once` `warmup` times, discarding the results, then `samples` times keeping them.
///
/// # Errors
///
/// The first error of `once`.
pub fn sample<E>(
    warmup: usize,
    samples: usize,
    mut once: impl FnMut() -> Result<f32, E>,
) -> Result<Vec<f32>, E> {
    for _ in 0..warmup {
        once()?;
    }
    (0..samples).map(|_| once()).collect()
}

/// What every row of one model at one precision on one card shares.
#[derive(Debug, Clone)]
pub struct Evidence {
    /// The model's name (its manifest's).
    pub model: String,
    /// The SHA-256 of its weight file, from the manifest the weights were verified against.
    pub sha256: String,
    /// `fp32` or `fp16`.
    pub precision: String,
    /// The driver's device name.
    pub device: String,
    /// `major.minor`.
    pub compute_capability: String,
    /// The driver release (NVML, else the CUDA API level).
    pub driver: String,
    /// The cudakit version.
    pub cudakit: String,
    /// Runs discarded before the timed ones.
    pub warmup: usize,
    /// Timed runs.
    pub samples: usize,
}

/// One line of output: one batch size. The names are the contract of `--help`.
#[derive(Debug, Clone, Serialize)]
pub struct Row {
    /// See [`Evidence::model`].
    pub model: String,
    /// See [`Evidence::sha256`].
    pub sha256: String,
    /// See [`Evidence::precision`].
    pub precision: String,
    /// Images per replay.
    pub batch: usize,
    /// The pixels: `pseudo-random`, or the `--inputs` file with its row count (and the repetition
    /// when the batch is larger than the file).
    pub input: String,
    /// See [`Evidence::device`].
    pub device: String,
    /// See [`Evidence::compute_capability`].
    pub compute_capability: String,
    /// See [`Evidence::driver`].
    pub driver: String,
    /// See [`Evidence::cudakit`].
    pub cudakit: String,
    /// See [`Evidence::warmup`].
    pub warmup: usize,
    /// See [`Evidence::samples`].
    pub samples: usize,
    /// Graph replay, device time, median ms per batch.
    pub replay_median_ms: f32,
    /// Its 10th percentile.
    pub replay_p10_ms: f32,
    /// Its 90th percentile.
    pub replay_p90_ms: f32,
    /// `replay_median_ms / batch`.
    pub replay_ms_per_image: f32,
    /// Full run (upload, replay, flag, read-back, rerun), host clock, median ms per batch.
    pub run_median_ms: f32,
    /// Its 10th percentile.
    pub run_p10_ms: f32,
    /// Its 90th percentile.
    pub run_p90_ms: f32,
    /// `run_median_ms / batch`.
    pub run_ms_per_image: f32,
    /// Images rerun in FP32 after an FP16 overflow, summed over the timed full runs (always 0 at
    /// `fp32`).
    pub fp16_reruns: usize,
}

impl Row {
    /// The row of `batch` images from the replay and full-run statistics.
    #[must_use]
    pub fn new(
        evidence: &Evidence,
        batch: usize,
        input: String,
        replay: Stats,
        run: Stats,
        fp16_reruns: usize,
    ) -> Self {
        let per_image = |ms: f32| ms / batch as f32;
        Self {
            model: evidence.model.clone(),
            sha256: evidence.sha256.clone(),
            precision: evidence.precision.clone(),
            batch,
            input,
            device: evidence.device.clone(),
            compute_capability: evidence.compute_capability.clone(),
            driver: evidence.driver.clone(),
            cudakit: evidence.cudakit.clone(),
            warmup: evidence.warmup,
            samples: evidence.samples,
            replay_median_ms: replay.median,
            replay_p10_ms: replay.p10,
            replay_p90_ms: replay.p90,
            replay_ms_per_image: per_image(replay.median),
            run_median_ms: run.median,
            run_p10_ms: run.p10,
            run_p90_ms: run.p90,
            run_ms_per_image: per_image(run.median),
            fp16_reruns,
        }
    }
}
