// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/governor/external.rs`, branch
// release/v0.8.0 at 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the doc names this project's allocators; the events trait has its new name.

//! Leases for allocators the engine does not own: the nvJPEG lane buffers and the frame pool of
//! `gpu_frame`, or any library that sizes its own caches.
//!
//! The engine cannot ask those allocators what they hold, so the adapter declares a figure, that
//! figure is leased, and after every batch-class change the adapter calls [`ExternalLease::check`]
//! with what NVML attributes to the owner (the process memory delta). More than 10% over the
//! declaration is counted and shrinks the owner's batch-class cap, so the next unit is smaller.

use std::fmt;
use std::sync::Arc;

use super::{Lease, ModelId, RuntimeEvents};
use crate::GpuError;
use crate::caps::ClassCap;

/// How far a model may exceed its declaration before it counts as an overrun: 10%.
const OVERRUN_PERCENT: u64 = 110;

/// What an allocator the engine does not own holds now: compared with its declaration by
/// [`ExternalLease::check`], and read by the ledger's device check, which keeps the rest of the
/// declaration free. The governor holds its lock while it asks there, so an implementation must not
/// call the governor or drop a lease.
pub trait MemoryProbe: Send + Sync {
    /// Device bytes attributed to the model (for example NVML's per-process figure minus the
    /// figure read before the model loaded).
    ///
    /// # Errors
    ///
    /// The NVML call failed.
    fn bytes(&self) -> Result<u64, GpuError>;
}

/// A measured overrun of a declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Overrun {
    /// What the probe measured.
    pub measured: u64,
    /// What was declared and leased.
    pub declared: u64,
    /// The model's batch-class cap after the shrink.
    pub class_cap: u32,
}

/// A lease of declared bytes for an external allocator; released when dropped.
#[must_use = "dropping an external lease releases it at once"]
pub struct ExternalLease {
    model: ModelId,
    lease: Lease,
    probe: Arc<dyn MemoryProbe>,
    cap: ClassCap,
    events: Arc<dyn RuntimeEvents>,
}

impl fmt::Debug for ExternalLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalLease")
            .field("model", &self.model)
            .field("declared", &self.lease.bytes())
            .finish_non_exhaustive()
    }
}

impl ExternalLease {
    pub(super) fn new(
        model: ModelId,
        lease: Lease,
        probe: Arc<dyn MemoryProbe>,
        cap: ClassCap,
        events: Arc<dyn RuntimeEvents>,
    ) -> Self {
        Self {
            model,
            lease,
            probe,
            cap,
            events,
        }
    }

    /// Bytes declared and leased.
    pub fn declared_bytes(&self) -> u64 {
        self.lease.bytes()
    }

    /// Compare what the allocator holds with its declaration, after a batch of `batch_size`
    /// items ran at a new class. An overrun shrinks the cap below `batch_size` and is counted.
    ///
    /// # Errors
    ///
    /// The probe failed; nothing is recorded.
    pub fn check(&self, batch_size: u32) -> Result<Option<Overrun>, GpuError> {
        let measured = self.probe.bytes()?;
        let declared = self.lease.bytes();
        let limit = u128::from(declared) * u128::from(OVERRUN_PERCENT);
        if u128::from(measured) * 100 <= limit {
            return Ok(None);
        }
        self.events.vram_overrun(&self.model);
        let class_cap = self.cap.shrink_below(batch_size);
        tracing::warn!(
            model = %self.model, measured, declared, class_cap,
            "an external allocator holds more than 10% over its declaration; batch class shrunk"
        );
        Ok(Some(Overrun {
            measured,
            declared,
            class_cap,
        }))
    }
}
