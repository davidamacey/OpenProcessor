// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/caps.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the doc names this crate's runner and registry; the shrink rule is unchanged.

//! The batch-class cap of one model: the largest unit its runner executes at once.
//!
//! Two things lower it, and both share one [`ClassCap`] per model through the governor: a unit
//! that ran out of device memory (the runner) and an external allocator that overran its
//! declaration ([`crate::ExternalLease`]). It only goes down during a process's life: a size that
//! did not fit once is not retried on a guess. Triton has no equivalent (its `max_batch_size` is
//! static); halving is the smallest rule that converges in `log2(max_batch)` steps.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// A shared, shrink-only batch-size cap. Clones share the value.
#[derive(Debug, Clone)]
pub struct ClassCap(Arc<AtomicU32>);

impl Default for ClassCap {
    fn default() -> Self {
        Self(Arc::new(AtomicU32::new(u32::MAX)))
    }
}

impl ClassCap {
    /// The cap now (`u32::MAX` until something shrinks it).
    #[must_use]
    pub fn get(&self) -> u32 {
        self.0.load(Ordering::Acquire)
    }

    /// Lower the cap to half of `size` (at least 1) if that is below the cap now. Returns the
    /// cap after the call.
    #[must_use]
    pub fn shrink_below(&self, size: u32) -> u32 {
        let target = (size / 2).max(1);
        let before = self.0.fetch_min(target, Ordering::AcqRel);
        before.min(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_unbounded_and_only_goes_down() {
        let cap = ClassCap::default();
        assert_eq!(cap.get(), u32::MAX);
        assert_eq!(cap.shrink_below(8), 4);
        assert_eq!(
            cap.shrink_below(64),
            4,
            "a larger size never raises the cap"
        );
        assert_eq!(cap.shrink_below(1), 1, "the cap never reaches zero");
        assert_eq!(cap.get(), 1);
    }

    #[test]
    fn clones_share_one_value() {
        let a = ClassCap::default();
        let b = a.clone();
        let _ = a.shrink_below(10);
        assert_eq!(b.get(), 5);
    }
}
