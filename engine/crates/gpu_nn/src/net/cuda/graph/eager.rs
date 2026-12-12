//! Which batch sizes of a session need an eager pass before their graph is captured.
//!
//! A pass is needed for one of two reasons.
//!
//! - **cuBLASLt.** A plan with a linear step prepares cuBLASLt products, and cudakit 0.3.0's
//!   `Gpu::capture` documents that lazy library setup has to be finished before a capture starts
//!   (`src/graph.rs`, "finish lazy library setup and weight uploads before calling this"); an eager
//!   run of each size fills the plan cache of that size.
//! - **A kernel not launched yet.** The CUDA C++ Programming Guide (13.5, "Lazy Loading") makes
//!   loading automatic on first use, forces it only through `cuModuleGetFunction` (a module) and
//!   `cudaFuncGetAttributes` (a kernel), and says nothing on a first launch made during stream
//!   capture ("CUDA Graphs", "Prohibited and Unhandled Operations", does not list one either).
//!   That is not a proof that such a launch is safe, so the rule is fail closed: a size whose plan
//!   launches an entry point no earlier size of the load launched gets a pass, which loads it
//!   outside a capture.
//!
//! A program of convolutions only (the detectors) launches the same entry points at every size but
//! where the tile choice changes with the batch bucket, so a load runs one pass per distinct
//! kernel set (a handful) instead of one per size (up to 64).

use std::collections::HashSet;

use crate::kernels::NnKernels;
use crate::net::cuda::lower::{LaunchPlan, Op};

/// An entry point of a kernel area.
type Entry = (NnKernels, &'static str);

/// Decides, size by size in load order, whether a plan needs an eager pass.
#[derive(Debug, Default)]
pub struct EagerRule {
    launched: HashSet<Entry>,
}

impl EagerRule {
    /// Whether `plan` needs an eager pass before its capture, and the entry points it launches count
    /// as launched from here on.
    pub fn needs_eager(&mut self, plan: &LaunchPlan) -> bool {
        let mut new_kernel = false;
        for op in &plan.ops {
            for entry in entries(op) {
                new_kernel |= self.launched.insert(entry);
            }
        }
        new_kernel || plan.ops.iter().any(Op::needs_linear)
    }
}

/// Every entry point `op` launches: the ones [`Op::entries`] lists and the two tiles of the
/// two-product attention, which it leaves to the op.
fn entries(op: &Op) -> Vec<Entry> {
    let mut all = op.entries().to_vec();
    if let Op::AttnGemm(a) = op {
        let (scores, context) = a.tiles;
        all.push((NnKernels::Convmma, scores.entry()));
        all.push((NnKernels::Convmma, context.entry()));
    }
    all
}
