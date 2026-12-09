//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch
//! size (plan section 6.3). FP32 is the only precision built so far.

use gpu_nn::net::Program;
use gpu_nn::net::host::Arena;
use gpu_runtime::{PlanError, TensorLife, planner};

/// What the planner packs: each buffer's bytes for `batch` images and the steps that first and
/// last touch it; a buffer no step touches takes no space.
fn lives(program: &Program, batch: usize) -> Vec<TensorLife> {
    let mut out = Vec::new();
    for (bytes, first, last) in program.buffer_lives(batch) {
        out.push(TensorLife { bytes, first, last });
    }
    out
}

/// The arena of `program` for `batch` images.
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena(program: &Program, batch: usize) -> Result<Arena, PlanError> {
    let packed = planner::plan(&lives(program, batch))?;
    Ok(Arena {
        offsets: packed.offsets,
        total_bytes: packed.total_bytes,
    })
}
