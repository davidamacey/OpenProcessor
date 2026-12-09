//! The memory plan of a forward pass: liveness of every buffer, packed into one arena per batch
//! size and precision (plan section 6.3).
//!
//! [`gpu_runtime::planner::plan`] places buffers whose steps do not overlap on the same bytes
//! ("greedy by size", as TensorFlow Lite's and ONNX Runtime's planners do); the arena a model needs
//! for a batch is exactly [`Arena::total_bytes`], which `ModelBuilder::scratch_bytes` returns.
//! The FP16 plan (card P2.3) halves the sizes of the buffers an FP16 kernel reads and writes
//! through the same function.

pub mod tune;

use gpu_nn::net::host::Arena;
use gpu_nn::net::{BufferId, ConvKind, Program, Step};
use gpu_runtime::{PlanError, TensorLife, planner};

/// The precision of the activations a forward pass keeps in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// FP32 everywhere: the reference.
    Fp32,
    /// FP16 activations for the steps that have FP16 kernels (the tensor-core convolution, the
    /// pools, the upsample and the attention); every other step keeps four-byte buffers.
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

/// Bytes per element of every buffer of `program` at `precision`.
///
/// A buffer is two bytes in FP16 when every step that touches it has an FP16 kernel; the
/// end-to-end decode reads the class and box maps as FP16 but keeps its own buffers (indices,
/// selections, rows) as four-byte words.
fn element_bytes(program: &Program, precision: Precision) -> Vec<u64> {
    let mut half = vec![precision == Precision::Fp16; program.buffers.len()];
    let mut demote = |id: BufferId| {
        if let Some(slot) = half.get_mut(id.0 as usize) {
            *slot = false;
        }
    };
    for step in &program.steps {
        match step {
            Step::First(_) | Step::MaxPool5(_) | Step::Upsample2(_) | Step::Attn(_) => {}
            Step::Conv(c) if c.kind == ConvKind::Dense => {}
            Step::Decode(d) => {
                for id in step.buffers() {
                    if id != d.cls && id != d.boxes {
                        demote(id);
                    }
                }
            }
            other => other.buffers().into_iter().for_each(&mut demote),
        }
    }
    half.into_iter().map(|h| if h { 2 } else { 4 }).collect()
}

/// The arena of `program` for `batch` images of activations at `precision`.
///
/// A buffer no step touches takes no space.
///
/// # Errors
///
/// [`PlanError`] when a size overflows.
pub fn arena(program: &Program, batch: usize, precision: Precision) -> Result<Arena, PlanError> {
    let bytes = element_bytes(program, precision);
    let lives: Vec<TensorLife> = program
        .lifetimes()
        .iter()
        .enumerate()
        .map(|(i, span)| match span {
            Some((first, last)) => {
                let desc = &program.buffers[i];
                TensorLife {
                    bytes: (batch * desc.rows * desc.c) as u64 * bytes[i],
                    first: *first,
                    last: *last,
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_nn::net::{BufferDesc, View};
    use gpu_nn::net::{Conv, ConvKind, ProgramInput, WeightDesc, WeightId};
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

    #[test]
    fn the_fp16_arena_halves_buffers_whose_steps_all_have_fp16_kernels() {
        let all_dense = program(vec![
            conv(0, 1, ConvKind::Dense),
            conv(1, 2, ConvKind::Dense),
        ]);
        let fp32 = arena(&all_dense, 2, Precision::Fp32)
            .expect("a plan")
            .total_bytes;
        let fp16 = arena(&all_dense, 2, Precision::Fp16)
            .expect("a plan")
            .total_bytes;
        // Three buffers, at most two alive at once, 256 bytes aligned: exactly half.
        assert_eq!((fp32, fp16), (2 * 2 * 16 * 8 * 4, 2 * 2 * 16 * 8 * 2));
    }

    #[test]
    fn a_depthwise_step_keeps_its_buffers_four_bytes_wide() {
        let mixed = program(vec![
            conv(0, 1, ConvKind::Dense),
            conv(1, 2, ConvKind::Depthwise),
        ]);
        let bytes = element_bytes(&mixed, Precision::Fp16);
        assert_eq!(bytes, [2, 4, 4]);
        assert_eq!(element_bytes(&mixed, Precision::Fp32), [4, 4, 4]);
    }
}
