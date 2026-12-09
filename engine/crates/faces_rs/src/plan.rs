//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch size
//! (plan section 6.3) by [`gpu_runtime::planner::plan`], as the other families do.

use gpu_nn::net::Program;
use gpu_nn::net::host::Arena;
use gpu_runtime::{PlanError, TensorLife, planner};

/// The arena of `program` for `batch` images of FP32 activations. A buffer no step touches takes no
/// space.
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
    let placed = planner::plan(&lives)?;
    Ok(Arena {
        offsets: placed.offsets,
        total_bytes: placed.total_bytes,
    })
}
