//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch
//! size and precision (plan section 6.3).
//!
//! `gpu_nn`'s [`session`] packs the buffers (through [`gpu_runtime::planner::plan`]: buffers whose
//! steps do not overlap share bytes, "greedy by size" as TensorFlow Lite's and ONNX Runtime's
//! planners do); the arena a model needs for a batch is exactly [`Arena::total_bytes`], which
//! the engine's builder leases from the card's ledger (`frame_engine::models::wired`). The FP16
//! plan packs the buffers of an [`Fp16Program`] (two bytes for what the tensor-core kernels touch,
//! four for the FP32 island, plus the casts' and the attention's scratch) through the same
//! function.

pub mod tune;

use gpu_nn::net::Program;
use gpu_nn::net::fp16::{Fp16Error, Fp16Program};
use gpu_nn::net::host::Arena;
use gpu_nn::net::session;
pub use gpu_nn::net::session::arena_fp16;
use gpu_runtime::PlanError;

/// The precision of the activations a forward pass keeps in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// FP32 everywhere: the reference.
    Fp32,
    /// FP16 activations for the steps that have FP16 kernels (the tensor-core convolution, the
    /// pools, the upsample and the attention); the heads stay FP32 behind casts.
    Fp16,
}

impl Precision {
    /// The name the command line and the plan use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
        }
    }
}

/// Why an arena could not be planned.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ArenaError {
    /// The packing failed (a size overflows).
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// The program has no FP16 form.
    #[error(transparent)]
    Fp16(#[from] Fp16Error),
}

/// The arena of `program` for `batch` images of activations at `precision`.
///
/// A buffer no step touches takes no space.
///
/// # Errors
///
/// [`ArenaError::Plan`] when a size overflows; [`ArenaError::Fp16`] when `precision` is FP16 and the
/// program has no FP16 form (the max-blur pool, a convolution input off a multiple of 8 channels).
pub fn arena(program: &Program, batch: usize, precision: Precision) -> Result<Arena, ArenaError> {
    match precision {
        Precision::Fp32 => Ok(session::arena(program, batch)?),
        Precision::Fp16 => Ok(session::arena_fp16(&Fp16Program::new(program)?, batch)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_nn::net::{
        BufferDesc, BufferId, Conv, ConvKind, ProgramInput, Step, View, WeightDesc, WeightId,
    };
    use gpu_nn::shape::Activation;

    fn conv(src: u32, dst: u32, kind: ConvKind) -> Step {
        let view = |b: u32| View {
            buf: BufferId(b),
            c_off: 0,
            c: 8,
            row_off: 0,
        };
        Step::Conv(Conv {
            kind,
            src: view(src),
            dst: view(dst),
            residual: None,
            weight: WeightId(0),
            bias: WeightId(1),
            wc: 8,
            k: 1,
            stride: 1,
            pad: 0,
            act: Activation::None,
            in_hw: (4, 4),
        })
    }

    fn program(steps: Vec<Step>) -> Program {
        Program {
            buffers: vec![BufferDesc { rows: 16, c: 8 }; 3],
            weights: vec![WeightDesc { len: 64 }, WeightDesc { len: 8 }],
            steps,
            input: ProgramInput::Planes { hw: (4, 4) },
            output: BufferId(2),
        }
    }

    /// The detector family once packed its FP32 buffers with its own element sizes; the FP32 plan
    /// is now the program arena every family shares, and the two agree byte for byte.
    #[test]
    fn the_fp32_arena_is_the_shared_program_arena() {
        let p = program(vec![
            conv(0, 1, ConvKind::Dense),
            conv(1, 2, ConvKind::Dense),
        ]);
        assert_eq!(
            arena(&p, 3, Precision::Fp32).expect("a plan"),
            session::arena(&p, 3).expect("a plan")
        );
    }

    #[test]
    fn the_fp16_arena_is_no_larger_than_the_fp32_one_for_a_program_of_fp16_steps() {
        // Two dense convolutions; the answer buffer is the island's, so it stays four bytes and a
        // twin of two bytes holds what the last convolution writes, alive with it at the cast: for
        // a program this short the peak is the same (the real model's, in `device_fp16_lowering`,
        // is smaller).
        let p = program(vec![
            conv(0, 1, ConvKind::Dense),
            conv(1, 2, ConvKind::Dense),
        ]);
        let fp32 = arena(&p, 2, Precision::Fp32).expect("a plan").total_bytes;
        let fp16 = arena(&p, 2, Precision::Fp16).expect("a plan").total_bytes;
        assert!(fp16 <= fp32, "{fp16} against {fp32}");
    }

    #[test]
    fn a_program_with_no_fp16_form_is_refused_by_the_fp16_plan_only() {
        let mut p = program(vec![conv(0, 1, ConvKind::Dense)]);
        let Step::Conv(c) = &mut p.steps[0] else {
            panic!("a convolution")
        };
        c.src.c = 12;
        c.wc = 16;
        p.buffers[0].c = 12;
        p.weights[0].len = 8 * 16;
        assert!(arena(&p, 1, Precision::Fp32).is_ok());
        assert!(matches!(
            arena(&p, 1, Precision::Fp16),
            Err(ArenaError::Fp16(Fp16Error::ConvInput { .. }))
        ));
    }
}
