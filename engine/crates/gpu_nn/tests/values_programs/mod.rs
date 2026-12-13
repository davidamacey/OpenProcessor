//! The programs of the values step, shared by the host tests (`net_values.rs`) and the device leg
//! (`gpu/values.rs`): the input values loaded into a buffer, then a 1 x 1 convolution that is the
//! identity (its weights are exact in FP16), so every runner answers the input itself.

#![allow(
    dead_code,
    reason = "each test uses a different subset of the helpers and programs"
)]

use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::host::Arena;
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, LoadValues, Program, ProgramInput, Step, View,
    WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

/// `(rows, c)` of the input: the blendshape model's padded points and a second shape.
pub const SHAPES: [(usize, usize); 2] = [(8, 152), (3, 8)];

/// The batches the byte-exact rows run at.
pub const BATCHES: [usize; 3] = [1, 2, 16];

pub fn whole(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

/// The input of `batch` images: distinct values, all exact in FP16 (multiples of 1/64 below 32).
pub fn values(batch: usize, rows: usize, c: usize) -> Vec<f32> {
    (0..batch * rows * c)
        .map(|i| ((i * 37 % 4001) as f32 - 2000.0) / 64.0)
        .collect()
}

/// The values as the little-endian bytes of a session's input.
pub fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The values loaded, then the identity as a 1 x 1 convolution into the answer.
pub fn program(rows: usize, c: usize) -> (Program, Vec<Vec<f32>>) {
    let mut identity = vec![0.0; c * c];
    for i in 0..c {
        identity[i * c + i] = 1.0;
    }
    let program = Program {
        buffers: vec![BufferDesc { rows, c }, BufferDesc { rows, c }],
        weights: vec![WeightDesc { len: c * c }, WeightDesc { len: c }],
        steps: vec![
            Step::LoadValues(LoadValues { dst: whole(0, c) }),
            Step::Conv(Conv {
                kind: ConvKind::Dense,
                src: whole(0, c),
                dst: whole(1, c),
                residual: None,
                weight: WeightId(0),
                bias: WeightId(1),
                wc: c,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                in_hw: (rows, 1),
            }),
        ],
        input: ProgramInput::Values { rows, c },
        output: BufferId(1),
    };
    (program, vec![identity, vec![0.0; c]])
}

/// Every buffer one after another, 256-byte aligned.
pub fn arena_of(program: &Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..program.buffers.len())
        .map(|i| {
            let here = at;
            at += program
                .buffer_bytes(BufferId(u32::try_from(i).expect("few")), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

/// The same at the FP16 form's sizes.
pub fn arena_of16(fp: &Fp16Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..fp.program.buffers.len())
        .map(|i| {
            let here = at;
            at += fp
                .buffer_bytes(BufferId(u32::try_from(i).expect("few")), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
