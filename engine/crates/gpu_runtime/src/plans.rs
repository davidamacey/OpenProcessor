//! The cuBLASLt plan cache of one card, with its algorithms persisted.
//!
//! cudakit's `MatmulCache` keeps one `MatmulPlan` per product shape; each plan runs one fixed
//! algorithm (<https://docs.rs/cudakit/0.3.0>). [`PlanStore`] adds the persistence the plan asks for
//! (6.3: "cuBLASLt algorithms persisted per card and library version"): it starts the cache from
//! the tune file, records the algorithm of every product it builds, and writes the file back.
//! A stale entry (cuBLASLt refuses the algorithm for the product) falls back to a fresh choice, as
//! cudakit's `matmul_plan_with` intends.
//!
//! Every shape must be planned once before a graph capture: a new shape during a capture fails with
//! `Capturing` rather than synchronising inside it (the model's warm-up batches do this).

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use cudakit::{Gpu, Library, Matmul, MatmulAlgo, MatmulCache, MatmulPlan, Tuning};

use crate::gated;
use crate::tune::{self, TuneEntry, TuneError, TuneKey, TuneLoad};

/// Why the plan store could not start or save.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlanStoreError {
    /// cuBLASLt could not be prepared on the card.
    #[error("cuBLASLt: {0}")]
    Cublaslt(#[from] cudakit::Error),
    /// The tune file could not be read or written.
    #[error(transparent)]
    Tune(#[from] TuneError),
}

/// The plans of one card, and the file they persist to (module docs).
pub struct PlanStore {
    cache: MatmulCache,
    key: TuneKey,
    path: Option<PathBuf>,
    known: Mutex<HashMap<Matmul, MatmulAlgo>>,
}

impl fmt::Debug for PlanStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanStore")
            .field("key", &self.key)
            .field("path", &self.path)
            .field("plans", &self.cache.len())
            .finish_non_exhaustive()
    }
}

impl PlanStore {
    /// Prepare cuBLASLt on `gpu`, then load the plans `path` holds for this card and library
    /// version. A product tuned for another version or card is ignored, not trusted; one cuBLASLt
    /// refuses is dropped. `tuning` times new products; `None` takes cuBLASLt's first choice.
    ///
    /// # Errors
    ///
    /// [`PlanStoreError::Cublaslt`] when the library is missing; [`PlanStoreError::Tune`] when the
    /// file is damaged.
    pub fn open(
        gpu: &Gpu,
        path: Option<PathBuf>,
        tuning: Option<Tuning>,
    ) -> Result<Self, PlanStoreError> {
        gated::prepare(gpu, Library::CublasLt)?;
        let capability = gpu.compute_capability();
        let key = TuneKey {
            cublaslt_version: gpu.cublaslt_version()?,
            device_name: gpu.device().name().to_owned(),
            compute_capability: (capability.major, capability.minor),
        };
        let store = Self {
            cache: MatmulCache::new(tuning),
            key,
            path,
            known: Mutex::default(),
        };
        store.restore(gpu)?;
        Ok(store)
    }

    fn restore(&self, gpu: &Gpu) -> Result<(), PlanStoreError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        match tune::read(path, &self.key)? {
            TuneLoad::Absent => {}
            TuneLoad::Stale(why) => {
                tracing::info!(path = %path.display(), %why, "the cuBLASLt tune file is stale; products are tuned again");
            }
            TuneLoad::Entries(entries) => {
                for TuneEntry { matmul, algo } in entries {
                    match gpu
                        .matmul_plan_with(matmul, algo)
                        .and_then(|plan| self.cache.insert(gpu, plan))
                    {
                        Ok(plan) => self.record(&plan),
                        Err(e) => {
                            tracing::warn!(?matmul, error = %e, "a persisted cuBLASLt algorithm was refused; the product is tuned again");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The plan for `spec`, built (and tuned) on first use and shared after.
    ///
    /// # Errors
    ///
    /// cuBLASLt's error, including `Capturing` for a new shape during a graph capture.
    pub fn plan(&self, gpu: &Gpu, spec: Matmul) -> Result<Arc<MatmulPlan>, cudakit::Error> {
        let plan = self.cache.plan(gpu, spec)?;
        self.record(&plan);
        Ok(plan)
    }

    fn record(&self, plan: &MatmulPlan) {
        self.known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(plan.spec(), plan.algo());
    }

    /// Plans held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Whether no plan is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Write every recorded algorithm to the tune file; a store opened without a path writes
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`TuneError`] when the file cannot be written.
    pub fn save(&self) -> Result<(), TuneError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let entries: Vec<TuneEntry> = self
            .known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(&matmul, &algo)| TuneEntry { matmul, algo })
            .collect();
        tune::write(path, &self.key, &entries)
    }
}
