// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/governor.rs` and `governor/external.rs`,
// branch release/v0.8.0 at 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: figures are bytes, not MiB of an engine config; the governor is one concrete type and the
// eviction pressure, residency (pinned or lazy) and the registry hooks are gone, because the engine
// never evicts by itself (the policy lives in Python and calls load and unload); a refusal names
// what was asked, what is leased and what the budget is.

//! The VRAM governor: one accounting of what the engine holds on the card (plan 6.3).
//!
//! [`EvictingGovernor`] sums leases against a budget that shrinks by whatever other processes hold
//! beyond what the deployment declared (NVML, fed by [`crate::NvmlSampler`]); each lease is also
//! checked against what the device reports free. A lease beyond the budget is **refused, never
//! over-committed**, and the refusal says by how much. The governor never frees anything: unloading
//! is the registry's, called by the policy that knows which model is idle.
//!
//! Leases follow Triton's rate limiter model (`docs/user_guide/rate_limiter.md`): a request names what
//! it needs, is granted a lease or refused, and gives the lease back when done.

mod external;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub use external::{ExternalLease, MemoryProbe, Overrun};

use crate::GpuError;
use crate::caps::ClassCap;

/// The name of a model in the engine's repository.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelId(Arc<str>);

impl ModelId {
    /// A model id from its repository name.
    #[must_use]
    pub fn new(id: &str) -> Self {
        Self(Arc::from(id))
    }

    /// The repository name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a lease holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LeaseKind {
    /// Model weights.
    Weights,
    /// Scratch, pools and buffers a model or the engine needs while it runs.
    Workspace,
}

impl fmt::Display for LeaseKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Weights => "weights",
            Self::Workspace => "workspace",
        })
    }
}

/// The figures the budget is computed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBudget {
    /// What the engine may use on this card, normally the card's total.
    pub budget_bytes: u64,
    /// Held back for the CUDA context, fragmentation and spikes.
    pub headroom_bytes: u64,
    /// What other processes are expected to hold; only what they hold beyond this shrinks the
    /// budget further.
    pub reserved_external_bytes: u64,
}

impl VramBudget {
    /// Bytes leases may sum to: budget minus headroom and the external reservation.
    ///
    /// # Errors
    ///
    /// [`VramError::BudgetTooSmall`] when the deductions exceed the budget.
    pub fn usable_bytes(&self) -> Result<u64, VramError> {
        let deducted = self
            .headroom_bytes
            .saturating_add(self.reserved_external_bytes);
        self.budget_bytes
            .checked_sub(deducted)
            .ok_or(VramError::BudgetTooSmall {
                budget: self.budget_bytes,
                deducted,
            })
    }
}

/// Reads what the device itself reports, so the governor notices memory it does not account
/// for.
pub trait VramProbe: Send + Sync {
    /// Free and total device memory in bytes.
    ///
    /// # Errors
    ///
    /// The driver or NVML call failed.
    fn mem_info(&self) -> Result<(u64, u64), GpuError>;
}

/// Why a lease was refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VramError {
    /// The leases would exceed the budget.
    #[error(
        "{model} {kind}: {requested} bytes requested, {leased} leased of a {usable}-byte budget"
    )]
    OverBudget {
        /// The model asking.
        model: ModelId,
        /// What it asked for.
        kind: LeaseKind,
        /// Bytes requested.
        requested: u64,
        /// Bytes already leased.
        leased: u64,
        /// The usable budget, after what other processes hold.
        usable: u64,
    },
    /// The device has less free memory than the request, whatever the budget says.
    #[error(
        "{model} {kind}: {requested} bytes requested but the device reports {free} free; \
         another process holds more than was declared"
    )]
    DeviceFull {
        /// The model asking.
        model: ModelId,
        /// What it asked for.
        kind: LeaseKind,
        /// Bytes requested.
        requested: u64,
        /// Bytes the device reports free.
        free: u64,
    },
    /// The device could not be asked.
    #[error("reading device memory: {0}")]
    Probe(#[from] GpuError),
    /// Headroom and the external reservation add up to more than the budget.
    #[error("the {budget}-byte budget is smaller than the {deducted} bytes deducted from it")]
    BudgetTooSmall {
        /// The configured budget.
        budget: u64,
        /// Headroom plus external reservation.
        deducted: u64,
    },
}

/// One live lease, as listed in a snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeaseInfo {
    /// The model holding it.
    pub model: ModelId,
    /// Weights or workspace.
    pub kind: LeaseKind,
    /// Bytes held.
    pub bytes: u64,
}

/// What the governor accounts for, and what the device says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramSnapshot {
    /// Bytes leases may sum to, after what other processes hold beyond their reservation.
    pub usable_bytes: u64,
    /// Bytes leased for weights.
    pub leased_weights_bytes: u64,
    /// Bytes leased for workspaces.
    pub leased_workspace_bytes: u64,
    /// Every live lease, in grant order.
    pub leases: Vec<LeaseInfo>,
    /// Free and total device bytes, if the probe answered.
    pub device: Option<(u64, u64)>,
}

impl VramSnapshot {
    /// Weights plus workspaces.
    #[must_use]
    pub fn leased_bytes(&self) -> u64 {
        self.leased_weights_bytes
            .saturating_add(self.leased_workspace_bytes)
    }

    /// Device bytes in use that no lease explains: other processes, the CUDA context and
    /// allocations nobody leased. `None` when the probe did not answer.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn held_by_others_bytes(&self) -> Option<u64> {
        self.device.map(|(free, total)| {
            total
                .saturating_sub(free)
                .saturating_sub(self.leased_bytes())
        })
    }
}

/// Model lifecycle events the engine's metrics record. The server binds it to its registry.
pub trait RuntimeEvents: Send + Sync {
    /// A model's allocator used more than 10% over what it declared.
    fn vram_overrun(&self, model: &ModelId);
    /// A model became ready (`true`) or was unloaded (`false`).
    fn model_loaded(&self, model: &ModelId, loaded: bool);
}

/// Records nothing: the governor and registry of tests and of a server without metrics.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoEvents;

impl RuntimeEvents for NoEvents {
    fn vram_overrun(&self, _model: &ModelId) {}
    fn model_loaded(&self, _model: &ModelId, _loaded: bool) {}
}

/// A grant of device memory; released when dropped.
#[derive(Debug)]
#[must_use = "dropping a lease releases it at once"]
pub struct Lease {
    ledger: Arc<Mutex<Ledger>>,
    id: u64,
    bytes: u64,
}

impl Lease {
    /// Bytes this lease holds.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        lock(&self.ledger).leases.remove(&self.id);
    }
}

#[derive(Debug, Default)]
struct Ledger {
    next_id: u64,
    leases: BTreeMap<u64, LeaseInfo>,
}

impl Ledger {
    fn total(&self, keep: impl Fn(&LeaseInfo) -> bool) -> u64 {
        self.leases
            .values()
            .filter(|e| keep(e))
            .map(|e| e.bytes)
            .fold(0, u64::saturating_add)
    }
}

/// A lock that survives a panic elsewhere: the ledger's state is a map whose every update is
/// a single insert or remove, so it is never left half-written.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The VRAM governor (module docs). Share it behind an `Arc`.
pub struct EvictingGovernor {
    usable: u64,
    reserved_external: u64,
    external: AtomicU64,
    probe: Arc<dyn VramProbe>,
    ledger: Arc<Mutex<Ledger>>,
    caps: Mutex<BTreeMap<ModelId, ClassCap>>,
    events: Arc<dyn RuntimeEvents>,
}

impl fmt::Debug for EvictingGovernor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvictingGovernor")
            .field("usable", &self.usable)
            .field("external", &self.external.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl EvictingGovernor {
    /// A governor over `budget`, checking each lease against what `probe` reports free.
    ///
    /// # Errors
    ///
    /// [`VramError::BudgetTooSmall`] when the deductions exceed the budget.
    pub fn new(budget: VramBudget, probe: Arc<dyn VramProbe>) -> Result<Self, VramError> {
        Ok(Self {
            usable: budget.usable_bytes()?,
            reserved_external: budget.reserved_external_bytes,
            external: AtomicU64::new(0),
            probe,
            ledger: Arc::default(),
            caps: Mutex::default(),
            events: Arc::new(NoEvents),
        })
    }

    /// The same governor, reporting overruns and loads to `events`.
    #[must_use]
    pub fn with_events(mut self, events: Arc<dyn RuntimeEvents>) -> Self {
        self.events = events;
        self
    }

    /// Where model events go; the registry reports loads here too.
    #[must_use]
    pub fn events(&self) -> &Arc<dyn RuntimeEvents> {
        &self.events
    }

    /// The budget now: the usable bytes minus what other processes hold beyond the declared
    /// reservation (that reservation is already deducted, so only the excess counts; deducting
    /// both would count the other process twice).
    #[must_use]
    pub fn effective_budget(&self) -> u64 {
        let excess = self
            .external
            .load(Ordering::Relaxed)
            .saturating_sub(self.reserved_external);
        self.usable.saturating_sub(excess)
    }

    /// Bytes a new lease may still take under the budget.
    #[must_use]
    pub fn available_bytes(&self) -> u64 {
        let leased = lock(&self.ledger).total(|_| true);
        self.effective_budget().saturating_sub(leased)
    }

    /// The batch-class cap of `model`, shared by its runner (a unit out of memory) and its
    /// external lease (an overrun). Unbounded until something shrinks it.
    #[must_use]
    pub fn class_cap(&self, model: &ModelId) -> ClassCap {
        lock(&self.caps).entry(model.clone()).or_default().clone()
    }

    /// Lease memory for a model's weights.
    ///
    /// # Errors
    ///
    /// [`VramError`]: the budget or the device cannot hold `bytes` more.
    pub fn lease_weights(&self, model: &ModelId, bytes: u64) -> Result<Lease, VramError> {
        self.lease(model, LeaseKind::Weights, bytes)
    }

    /// Lease memory for a model's or the engine's workspace.
    ///
    /// # Errors
    ///
    /// [`VramError`]: the budget or the device cannot hold `bytes` more.
    pub fn lease_workspace(&self, model: &ModelId, bytes: u64) -> Result<Lease, VramError> {
        self.lease(model, LeaseKind::Workspace, bytes)
    }

    /// Lease `declared_bytes` for an allocator the engine does not own (the nvJPEG lane buffers,
    /// the frame pool) and watch it with `probe`: more than 10% over the declaration shrinks the
    /// owner's class cap and is counted.
    ///
    /// # Errors
    ///
    /// [`VramError`]: the budget or the device cannot hold `declared_bytes` more.
    pub fn register_external(
        &self,
        model: &ModelId,
        declared_bytes: u64,
        probe: Arc<dyn MemoryProbe>,
    ) -> Result<ExternalLease, VramError> {
        let lease = self.lease(model, LeaseKind::Workspace, declared_bytes)?;
        Ok(ExternalLease::new(
            model.clone(),
            lease,
            probe,
            self.class_cap(model),
            Arc::clone(&self.events),
        ))
    }

    fn lease(&self, model: &ModelId, kind: LeaseKind, bytes: u64) -> Result<Lease, VramError> {
        // The lock is held across the probe so two leases cannot both pass the free check
        // for the same bytes.
        let mut ledger = lock(&self.ledger);
        let leased = ledger.total(|_| true);
        let usable = self.effective_budget();
        if leased.saturating_add(bytes) > usable {
            return Err(VramError::OverBudget {
                model: model.clone(),
                kind,
                requested: bytes,
                leased,
                usable,
            });
        }
        let (free, _total) = self.probe.mem_info()?;
        if bytes > free {
            return Err(VramError::DeviceFull {
                model: model.clone(),
                kind,
                requested: bytes,
                free,
            });
        }
        let id = ledger.next_id;
        ledger.next_id = ledger.next_id.wrapping_add(1);
        ledger.leases.insert(
            id,
            LeaseInfo {
                model: model.clone(),
                kind,
                bytes,
            },
        );
        Ok(Lease {
            ledger: Arc::clone(&self.ledger),
            id,
            bytes,
        })
    }

    /// Budget, leases by kind, and what the device reports.
    #[must_use]
    pub fn snapshot(&self) -> VramSnapshot {
        let device = self.probe.mem_info().ok();
        let ledger = lock(&self.ledger);
        VramSnapshot {
            usable_bytes: self.effective_budget(),
            leased_weights_bytes: ledger.total(|e| e.kind == LeaseKind::Weights),
            leased_workspace_bytes: ledger.total(|e| e.kind == LeaseKind::Workspace),
            leases: ledger.leases.values().cloned().collect(),
            device,
        }
    }

    /// What other processes hold on the card now (NVML used minus this process's own use), from
    /// each NVML sample. The part beyond the declared reservation comes off the budget.
    pub fn observe_external(&self, bytes: u64) {
        self.external.store(bytes, Ordering::Relaxed);
    }
}
