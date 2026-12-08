//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch
//! size (plan section 6.3).
//!
//! [`gpu_runtime::planner::plan`] places buffers whose steps do not overlap on the same bytes
//! ("greedy by size"); the arena a model needs for a batch is exactly [`Arena::total_bytes`]. FP32
//! is the only precision built so far.

use gpu_nn::net::Program;
use gpu_nn::net::host::Arena;
use gpu_runtime::{PlanError, TensorLife, planner};

/// The arena of `program` for `batch` images of FP32 activations; a buffer no step touches takes
/// no space.
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena(program: &Program, batch: usize) -> Result<Arena, PlanError> {
    let lives: Vec<TensorLife> = program
        .buffer_lives(batch)
        .into_iter()
        .map(|(bytes, first, last)| TensorLife { bytes, first, last })
        .collect();
    let plan = planner::plan(&lives)?;
    Ok(Arena {
        offsets: plan.offsets,
        total_bytes: plan.total_bytes,
    })
}
