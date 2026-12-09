//! Small CLIP-family programs shared by the host and device tests: a squeeze-excite block from the
//! global pool, two 1x1 convolutions and the gate product, and a text tower in miniature fed token
//! ids (gather, positions, causal attention, end-of-text pooling).

use gpu_nn::net::clip::{ChannelScale, Gather, PoolEot};
use gpu_nn::net::heads::GlobalPool;
use gpu_nn::net::host::Arena;
use gpu_nn::net::vit::{Rows, Sdpa};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Program, ProgramInput, Step, View, WeightDesc, WeightId,
};
use gpu_nn::shape::Activation;

pub fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

pub fn program(
    input: ProgramInput,
    buffers: &[(usize, usize)],
    weights: &[usize],
    steps: Vec<Step>,
    output: u32,
) -> Program {
    Program {
        buffers: buffers
            .iter()
            .map(|&(rows, c)| BufferDesc { rows, c })
            .collect(),
        weights: weights.iter().map(|&len| WeightDesc { len }).collect(),
        steps,
        input,
        output: BufferId(output),
    }
}

/// Every buffer one after another, 256-byte aligned.
pub fn arena_of(program: &Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..program.buffers.len())
        .map(|i| {
            let here = at;
            at += program
                .buffer_bytes(BufferId(i as u32), batch)
                .next_multiple_of(256);
            here
        })
        .collect();
    Arena {
        offsets,
        total_bytes: at,
    }
}

pub fn conv_1x1(src: View, dst: View, weight: u32, act: Activation) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual: None,
        weight: WeightId(weight),
        bias: WeightId(weight + 1),
        wc: src.c,
        k: 1,
        stride: 1,
        pad: 0,
        act,
        in_hw: (1, 1),
    })
}

/// Two images of a 2 x 2 map of 3 channels, squeezed to 2, excited back to 3 and applied.
pub fn squeeze_excite() -> (Program, Vec<Vec<f32>>) {
    let steps = vec![
        Step::GlobalPool(GlobalPool {
            src: view(0, 3),
            dst: view(1, 3),
            in_hw: (2, 2),
        }),
        conv_1x1(view(1, 3), view(2, 2), 0, Activation::Relu),
        conv_1x1(view(2, 2), view(3, 3), 2, Activation::Sigmoid),
        Step::ChannelScale(ChannelScale {
            x: view(0, 3),
            gate: view(3, 3),
            hw: (2, 2),
        }),
    ];
    let program = program(
        ProgramInput::Planes { hw: (0, 0) },
        &[(4, 3), (1, 3), (1, 2), (1, 3)],
        &[6, 2, 6, 3],
        steps,
        0,
    );
    // reduce [[1, 0, 0], [0, 1, 1]] with bias [-1, 0]; expand [[1, 0], [0, 1], [1, 1]] with 0.
    let weights = vec![
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        vec![-1.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0],
    ];
    (program, weights)
}

/// A text tower in miniature: 4 token ids of vocabulary 6 into 2 channels (the table), a position
/// row table, one causal attention of a head of 32 (so 32 channels), and the end-of-text row.
pub fn token_program(causal: bool) -> (Program, Vec<Vec<f32>>) {
    let (t, w) = (4usize, 32usize);
    let steps = vec![
        Step::Gather(Gather {
            dst: view(0, w),
            table: WeightId(0),
            tokens: t,
        }),
        Step::AddRows(Rows {
            x: view(0, w),
            rows: t,
            table: WeightId(1),
        }),
        Step::Sdpa(Sdpa {
            q: view(0, w),
            k: view(0, w),
            v: view(0, w),
            out: view(1, w),
            lq: t,
            lk: t,
            heads: 1,
            head_dim: w,
            scale: 1.0,
            causal,
        }),
        Step::PoolEot(PoolEot {
            src: view(1, w),
            dst: view(2, w),
            tokens: t,
        }),
    ];
    let program = program(
        ProgramInput::Tokens { len: t, vocab: 6 },
        &[(t, w), (t, w), (1, w)],
        &[6 * w, t * w],
        steps,
        2,
    );
    let table: Vec<f32> = (0..6 * w)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0)
        .collect();
    let positions: Vec<f32> = (0..t * w)
        .map(|i| ((i * 5 % 11) as f32 - 5.0) / 16.0)
        .collect();
    (program, vec![table, positions])
}
