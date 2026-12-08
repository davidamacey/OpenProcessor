//! Small programs for the device runner's tests: a first layer from `uint8`, convolutions writing
//! two channel ranges of one buffer (a concatenation) that the next convolution reads whole, a
//! pool and an upsample over an offset view, and a decode.

use gpu_nn::net::host::Arena;
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Decode, DecodeBuffers, FirstConv, Pool, Program, Step,
    View, WeightDesc, WeightId,
};
use gpu_nn::shape::{Activation, Levels};

pub const BATCH: usize = 2;

pub fn view(buf: u32, c_off: usize, c: usize, row_off: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off,
    }
}

/// Four 4x4 maps. Buffer 0 (8 channels) is a concatenation: the first layer writes channels 0..4,
/// a 1x1 convolution of those writes 4..8; a 3x3 convolution reads all 8 into the second half of
/// buffer 3 (row offset 16 of 32), after a max pool of channels 4..8 into buffer 1 and an
/// upsample of buffer 1's pixels' top-left 2x2 into buffer 2.
pub fn concat() -> (Program, Vec<Vec<f32>>, Arena) {
    let first = FirstConv {
        dst: view(0, 0, 4, 0),
        weight: WeightId(0),
        bias: WeightId(1),
        wc: 8,
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::Silu,
        in_hw: (4, 4),
    };
    let conv = |src: View, dst: View, residual: Option<View>, w: u32, k: usize, wc: usize| {
        Step::Conv(Conv {
            kind: ConvKind::Dense,
            src,
            dst,
            residual,
            weight: WeightId(w),
            bias: WeightId(w + 1),
            wc,
            k,
            stride: 1,
            pad: k / 2,
            act: Activation::Silu,
            in_hw: (4, 4),
        })
    };
    let program = Program {
        buffers: vec![
            BufferDesc { rows: 16, c: 8 },
            BufferDesc { rows: 16, c: 4 },
            BufferDesc { rows: 64, c: 4 },
            BufferDesc { rows: 32, c: 4 },
        ],
        weights: vec![
            WeightDesc { len: 4 * 8 },
            WeightDesc { len: 4 },
            WeightDesc { len: 4 * 8 },
            WeightDesc { len: 4 },
            WeightDesc { len: 4 * 9 * 8 },
            WeightDesc { len: 4 },
        ],
        steps: vec![
            Step::First(first),
            conv(view(0, 0, 4, 0), view(0, 4, 4, 0), None, 2, 1, 8),
            Step::MaxPool5(Pool {
                src: view(0, 4, 4, 0),
                dst: view(1, 0, 4, 0),
                in_hw: (4, 4),
            }),
            Step::Upsample2(Pool {
                src: view(1, 0, 4, 0),
                dst: view(2, 0, 4, 0),
                in_hw: (4, 4),
            }),
            conv(
                view(0, 0, 8, 0),
                view(3, 0, 4, 16),
                Some(view(1, 0, 4, 0)),
                4,
                3,
                8,
            ),
        ],
        input_hw: (4, 4),
        output: BufferId(3),
    };
    let weights = program
        .weights
        .iter()
        .enumerate()
        .map(|(i, d)| {
            (0..d.len)
                .map(|j| (((i * 31 + j * 7) % 13) as f32 - 6.0) / 9.0)
                .collect()
        })
        .collect();
    let arena = Arena {
        offsets: vec![0, 2048, 2048 + 512, 8192],
        total_bytes: 8192 + 1024,
    };
    (program, weights, arena)
}

/// A decode over `anchors` anchors of `nc` classes with the scratch buffer sized `scratch` words.
pub fn decode(nc: usize, anchors: usize, k: usize, scratch: usize) -> (Program, Arena) {
    let buffer = |rows, c| BufferDesc { rows, c };
    let id = BufferId;
    let program = Program {
        buffers: vec![
            buffer(anchors, nc),
            buffer(anchors, 4),
            buffer(anchors, 1),
            buffer(2 * k, 1),
            buffer(k * nc, 1),
            buffer(2 * k, 1),
            buffer(k, 6),
            buffer(scratch, 1),
            buffer(anchors, 1),
        ],
        weights: vec![],
        steps: vec![Step::Decode(Decode {
            cls: id(0),
            boxes: id(1),
            nc,
            anchors,
            k,
            levels: Levels {
                widths: [8, 4, 2],
                offsets: [0, 64, 80],
                strides: [8.0, 16.0, 32.0],
            },
            buffers: DecodeBuffers {
                best: id(2),
                best_index: id(8),
                sel1: id(3),
                cand: id(4),
                sel2: id(5),
                rows: id(6),
                scratch: id(7),
            },
        })],
        input_hw: (0, 0),
        output: id(6),
    };
    // Every buffer one after another, each aligned like the planner's.
    let mut at = 0u64;
    let offsets = (0..program.buffers.len())
        .map(|i| {
            let here = at;
            at += program
                .buffer_bytes(id(i as u32), BATCH)
                .next_multiple_of(256);
            here
        })
        .collect();
    (
        program,
        Arena {
            offsets,
            total_bytes: at,
        },
    )
}
