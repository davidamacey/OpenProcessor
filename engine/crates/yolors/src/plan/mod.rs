//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch
//! size and precision (plan section 6.3).
//!
//! [`gpu_runtime::planner::plan`] places buffers whose steps do not overlap on the same bytes
//! ("greedy by size", as TensorFlow Lite's and ONNX Runtime's planners do); the arena a model needs
//! for a batch is exactly [`Arena::total_bytes`], which `ModelBuilder::scratch_bytes` returns.
//! FP32 is the only precision built so far; the FP16 plan (card P2.3) halves the activation
//! sizes through the same function.

pub mod tune;

use gpu_nn::net::host::Arena;
use gpu_nn::net::{BufferId, Program};
use gpu_runtime::{PlanError, TensorLife, planner};

/// The arena of `program` for `batch` images of FP32 activations.
///
/// A buffer no step touches takes no space.
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena(program: &Program, batch: usize) -> Result<Arena, PlanError> {
    let lives: Vec<TensorLife> = program
        .lifetimes()
        .iter()
        .enumerate()
        .map(|(i, span)| match span {
            Some((first, last)) => TensorLife {
                bytes: program.buffer_bytes(BufferId(i as u32), batch),
                first: *first,
                last: *last,
            },
            None => TensorLife {
                bytes: 0,
                first: 0,
                last: 0,
            },
        })
        .collect();
    let plan = planner::plan(&lives)?;
    Ok(Arena {
        offsets: plan.offsets,
        total_bytes: plan.total_bytes,
    })
}
