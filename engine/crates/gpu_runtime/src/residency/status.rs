use gpu_sched::ResidencyState;

/// A model's standing as the registry knows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    /// Where the model is in its life on the card.
    pub state: ResidencyState,
    /// Why the model is not ready, when the registry knows: the refusal of its last load (a
    /// refused lease with the budget arithmetic, a hash mismatch naming both digests, a failed
    /// warm-up). Cleared by the next load that succeeds.
    pub reason: Option<String>,
    /// Calls holding the model now.
    pub leases: usize,
}
