//! What every model family's host session does around a [`Program`]: plan its arena, refuse an empty
//! batch, and run the host runner on the plan.
//!
//! The arena is the memory plan of the program's buffer liveness
//! ([`gpu_runtime::planner::plan`], "greedy by size" as the TensorFlow Lite and ONNX Runtime
//! planners do): [`arena`] for FP32 activations, [`arena_fp16`] for an [`Fp16Program`], both
//! through [`arena_of`], so a family has no planner of its own. [`run_host`] is the reference
//! path of `HostSession::run` in every family.

use gpu_runtime::{PlanError, TensorLife, planner};

use super::Program;
use super::fp16::Fp16Program;
use super::host::{self, Arena, HostError};

/// Why a host run did not start or finish.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    /// The batch is empty.
    #[error("a batch has at least one image")]
    EmptyBatch,
    /// The memory plan overflowed.
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// The host runner refused the program or its operands.
    #[error(transparent)]
    Host(#[from] HostError),
}

/// The arena for buffers with the given `(bytes, first step, last step)` lives, in buffer order.
/// A buffer no step touches is `(0, 0, 0)` and takes no space.
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena_of(lives: &[(u64, u32, u32)]) -> Result<Arena, PlanError> {
    let lives: Vec<TensorLife> = lives
        .iter()
        .map(|&(bytes, first, last)| TensorLife { bytes, first, last })
        .collect();
    let plan = planner::plan(&lives)?;
    Ok(Arena {
        offsets: plan.offsets,
        total_bytes: plan.total_bytes,
    })
}

/// The arena of `program` for `batch` images of FP32 activations.
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena(program: &Program, batch: usize) -> Result<Arena, PlanError> {
    arena_of(&program.buffer_lives(batch))
}

/// The arena of an FP16 program for `batch` images (two bytes for what the tensor-core kernels
/// touch, four for the FP32 island, plus the casts' and the attention's scratch).
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena_fp16(program: &Fp16Program, batch: usize) -> Result<Arena, PlanError> {
    arena_of(&program.buffer_lives(batch))
}

/// The arena of `program` for `batch` images, once the batch is known to be non-empty.
///
/// # Errors
///
/// [`SessionError::EmptyBatch`] for `batch == 0`; [`SessionError::Plan`] when a size overflows.
pub fn arena_for_batch(program: &Program, batch: usize) -> Result<Arena, SessionError> {
    if batch == 0 {
        return Err(SessionError::EmptyBatch);
    }
    Ok(arena(program, batch)?)
}

/// Runs `program` on the host runner for `batch` images of planar `uint8` input with the arena of
/// its memory plan, and returns the output buffer (`[batch][rows][c]`).
///
/// # Errors
///
/// [`SessionError::EmptyBatch`] for `batch == 0`; [`SessionError::Plan`] for a plan that
/// overflows; [`SessionError::Host`] for operands the program refuses (an input of the wrong
/// size, weights that do not fit).
pub fn run_host(
    program: &Program,
    weights: &[Vec<f32>],
    batch: usize,
    input: &[u8],
) -> Result<Vec<f32>, SessionError> {
    let arena = arena_for_batch(program, batch)?;
    Ok(host::run(program, weights, &arena, batch, input)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::{
        BufferDesc, BufferId, Conv, ConvKind, ProgramInput, Step, View, WeightDesc, WeightId,
    };
    use crate::shape::Activation;

    fn conv(src: u32, dst: u32) -> Step {
        let view = |b: u32| View {
            buf: BufferId(b),
            c_off: 0,
            c: 8,
            row_off: 0,
        };
        Step::Conv(Conv {
            kind: ConvKind::Dense,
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

    /// Three buffers of 16 rows x 8 channels, a chain 0 -> 1 -> 2: 0 and 2 are never alive
    /// together, so a planner that reuses bytes holds two buffers, not three.
    fn chain() -> Program {
        Program {
            buffers: vec![BufferDesc { rows: 16, c: 8 }; 3],
            weights: vec![WeightDesc { len: 64 }, WeightDesc { len: 8 }],
            steps: vec![conv(0, 1), conv(1, 2)],
            input: ProgramInput::Planes { hw: (4, 4) },
            output: BufferId(2),
        }
    }

    #[test]
    fn buffers_that_are_never_alive_together_share_bytes() {
        let one = 2 * 16 * 8 * 4;
        let planned = arena(&chain(), 2).expect("a plan");
        assert_eq!(planned.total_bytes, 2 * one);
        assert_eq!(planned.offsets.len(), 3);
        assert_eq!(planned.offsets[0], planned.offsets[2]);
        assert_ne!(planned.offsets[0], planned.offsets[1]);
    }

    #[test]
    fn a_buffer_no_step_touches_takes_no_space() {
        let planned = arena_of(&[(1024, 0, 1), (0, 0, 0)]).expect("a plan");
        assert_eq!(planned.total_bytes, 1024);
        assert_eq!(planned.offsets.len(), 2);
    }

    #[test]
    fn the_program_arena_is_the_arena_of_its_lives() {
        let p = chain();
        assert_eq!(
            arena(&p, 3).expect("a plan"),
            arena_of(&p.buffer_lives(3)).expect("a plan")
        );
    }

    #[test]
    fn a_plan_whose_size_overflows_is_a_typed_refusal() {
        assert!(matches!(
            arena_of(&[(u64::MAX, 0, 1), (u64::MAX, 0, 1)]),
            Err(PlanError::TooLarge { .. })
        ));
    }

    #[test]
    fn an_empty_batch_is_refused_before_anything_is_planned_or_run() {
        let p = chain();
        assert_eq!(arena_for_batch(&p, 0), Err(SessionError::EmptyBatch));
        assert_eq!(run_host(&p, &[], 0, &[]), Err(SessionError::EmptyBatch));
        assert!(arena_for_batch(&p, 1).is_ok());
    }

    #[test]
    fn operands_the_program_refuses_come_back_as_the_host_runners_error() {
        let p = chain();
        // No weights for a program of two, and no input bytes for one image.
        assert!(matches!(
            run_host(&p, &[], 1, &[]),
            Err(SessionError::Host(HostError::Operands(_)))
        ));
        let weights = vec![vec![0.0; 64], vec![0.0; 8]];
        let Err(SessionError::Host(HostError::Operands(message))) =
            run_host(&p, &weights, 1, &[0; 3])
        else {
            panic!("an input of the wrong size must be refused");
        };
        assert!(message.contains("input has 3 bytes"), "{message}");
    }
}
