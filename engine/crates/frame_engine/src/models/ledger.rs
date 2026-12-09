//! One ledger for the card (plan 6.3): the frame pool's device cap is a lease of the same
//! [`EvictingGovernor`] the weights and the sessions' arenas lease from, so a load that does not fit
//! beside the frame pool is refused with the governor's arithmetic, and a pool that does not fit
//! beside the loaded models refuses the start, instead of two budgets that each say yes.
//!
//! The pool's allocator is [`gpu_frame::DeviceCap`]: a hard cap on every frame-pool charge, which
//! stays the per-allocation gate. This module sizes it from the ledger: the cap's limit is
//! leased once, the lease is the cap's backing and returns to the governor when the cap drops.
//! What NVML attributes to the process is checked against the declaration by
//! [`gpu_runtime::ExternalLease::check`] (the GPU tier).

use std::any::Any;
use std::sync::Arc;

use gpu_frame::DeviceCap;
use gpu_runtime::{EvictingGovernor, ExternalLease, MemoryProbe, ModelId, VramError};

/// The name the frame pool's lease carries in the governor's snapshot.
pub const FRAME_POOL: &str = "frame_pool";

/// The frame pool's cap and the lease behind it.
pub struct FramePool {
    /// The cap the frame pool charges against.
    pub cap: Arc<DeviceCap>,
    /// The ledger's lease, to be checked against NVML's per-process figure.
    pub lease: Arc<ExternalLease>,
}

/// Lease `bytes` for the frame pool from the card's one ledger and cap the pool at them.
///
/// # Errors
///
/// [`VramError`] with the budget arithmetic when the pool does not fit beside what is leased.
pub fn lease_frame_pool(
    governor: &EvictingGovernor,
    bytes: u64,
    probe: Arc<dyn MemoryProbe>,
) -> Result<FramePool, VramError> {
    let lease = Arc::new(governor.register_external(&ModelId::new(FRAME_POOL), bytes, probe)?);
    let limit = usize::try_from(bytes).unwrap_or(usize::MAX);
    let backing: Arc<dyn Any + Send + Sync> = lease.clone();
    let cap = DeviceCap::backed(limit, backing);
    Ok(FramePool { cap, lease })
}

#[cfg(test)]
mod tests {
    use gpu_runtime::fake::{FakeMemoryProbe, FakeProbe};
    use gpu_runtime::{VramBudget, VramError};

    use super::*;

    const MIB: u64 = 1 << 20;

    fn governor(budget: u64) -> EvictingGovernor {
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: budget,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            Arc::new(FakeProbe::new(budget, budget)),
        )
        .expect("a budget")
    }

    fn probe() -> Arc<FakeMemoryProbe> {
        Arc::new(FakeMemoryProbe::new(0))
    }

    #[test]
    fn the_pool_and_the_models_share_one_budget() {
        let gov = governor(10 * MIB);
        let pool = lease_frame_pool(&gov, 6 * MIB, probe()).expect("fits");
        assert_eq!(
            pool.cap.limit(),
            usize::try_from(6 * MIB).expect("fits usize")
        );
        let held = gov.snapshot();
        assert_eq!(held.leased_workspace_bytes, 6 * MIB);
        assert_eq!(held.leases[0].model.as_str(), FRAME_POOL);

        // a model's weights are refused beside the pool, with the arithmetic of the one ledger
        let refused = gov
            .lease_weights(&ModelId::new("m"), 5 * MIB)
            .expect_err("over budget");
        assert!(
            matches!(
                refused,
                VramError::OverBudget { requested, leased, usable, .. }
                    if (requested, leased, usable) == (5 * MIB, 6 * MIB, 10 * MIB)
            ),
            "{refused}"
        );
        // and a second pool is refused the same way
        assert!(matches!(
            lease_frame_pool(&gov, 5 * MIB, probe()),
            Err(VramError::OverBudget { .. })
        ));

        // the pool still gates each charge at its own limit
        let charge = pool
            .cap
            .charge(usize::try_from(MIB).expect("fits"))
            .expect("charge");
        drop(charge);
        assert!(
            pool.cap
                .reserve(usize::try_from(7 * MIB).expect("fits"))
                .is_err()
        );
    }

    #[test]
    fn the_lease_returns_to_the_ledger_when_the_pool_is_dropped() {
        let gov = governor(10 * MIB);
        let pool = lease_frame_pool(&gov, 6 * MIB, probe()).expect("fits");
        let FramePool { cap, lease } = pool;
        drop(lease);
        assert_eq!(
            gov.snapshot().leased_bytes(),
            6 * MIB,
            "the cap still holds it"
        );
        drop(cap);
        assert_eq!(gov.snapshot().leased_bytes(), 0);
        let _room = gov
            .lease_weights(&ModelId::new("m"), 9 * MIB)
            .expect("the room is back");
    }

    #[test]
    fn what_the_process_holds_beyond_the_declaration_is_reported() {
        let gov = governor(10 * MIB);
        let measured = probe();
        let pool = lease_frame_pool(&gov, 6 * MIB, measured.clone()).expect("fits");
        assert_eq!(pool.lease.check(8).expect("probe"), None);
        measured.set(7 * MIB);
        assert!(
            pool.lease.check(8).expect("probe").is_some(),
            "over 110% of the declaration"
        );
    }
}
