//! The engine's status words as the contract's reasons (plan 37, table C3). A word this module does
//! not know is a defect, never a success.

use op_vision_proto::reason::Reason;

use crate::wire::branch_status::{
    BranchState, DEPENDENCY_FAILED, IMAGE_FAILED, MODEL_ERROR, UNSUPPORTED_BRANCH,
};

/// Why a photo of this `status` has no result; `None` for `ok`. `derived_failed` cannot happen
/// here (layer 2 writes no file), so it is a fault like any unknown word.
pub fn photo_refusal(status: &str) -> Option<Reason> {
    Some(match status {
        "ok" => return None,
        "corrupt" | "decoder" => Reason::ImageCorrupt,
        "huge" | "over_budget" | "too_large" => Reason::ImageTooLarge,
        "gpu_memory" => Reason::MemoryBudget,
        "missing" => Reason::SourceMissing,
        "changed" => Reason::SourceChanged,
        "unreadable" => Reason::SourceUnreadable,
        _ => Reason::EngineFault,
    })
}

/// Why a branch has no result; `None` when it ran, or was not asked to.
pub fn branch_outcome(state: &BranchState) -> Option<Reason> {
    let BranchState::Error(word) = state else {
        return None;
    };
    Some(match *word {
        MODEL_ERROR => Reason::ModelError,
        DEPENDENCY_FAILED => Reason::DependencyFailed,
        IMAGE_FAILED => Reason::ImageCorrupt,
        UNSUPPORTED_BRANCH => Reason::TaskNotBuilt,
        _ => Reason::EngineFault,
    })
}
