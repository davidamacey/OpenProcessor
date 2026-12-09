//! Small programs for the device runner's tests: a first layer from `uint8`, convolutions writing
//! two channel ranges of one buffer (a concatenation) that the next convolution reads whole, a
//! pool and an upsample over an offset view, and a decode.

use gpu_nn::net::faces::{MapLinear, Prelu};
use gpu_nn::net::host::Arena;
use gpu_nn::net::vit::{InPlace, L2Norm, LayerNorm, Linear, Rope, Rows, Sdpa};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, Decode, DecodeBuffers, FirstConv, MaxBlur, Pool, Program,
    ProgramInput, RowForm, Step, View, WeightDesc, WeightId,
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
        centred: false,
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
        input: ProgramInput::Planes { hw: (4, 4) },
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

/// A first layer from the `uint8` planes of a 6 x 9 image into 4 channels, then the max-blur pool
/// into a 3 x 4 map (the odd width makes both end paddings bite), twice per batch.
pub fn maxblur() -> (Program, Vec<Vec<f32>>, Arena) {
    let first = FirstConv {
        dst: view(0, 0, 4, 0),
        weight: WeightId(0),
        bias: WeightId(1),
        wc: 4,
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::None,
        centred: false,
        in_hw: (6, 9),
    };
    let program = Program {
        buffers: vec![BufferDesc { rows: 54, c: 4 }, BufferDesc { rows: 12, c: 4 }],
        weights: vec![
            WeightDesc { len: 4 * 4 },
            WeightDesc { len: 4 },
            WeightDesc { len: 9 * 4 },
        ],
        steps: vec![
            Step::First(first),
            Step::MaxBlur(MaxBlur {
                src: view(0, 0, 4, 0),
                dst: view(1, 0, 4, 0),
                weight: WeightId(2),
                in_hw: (6, 9),
            }),
        ],
        input: ProgramInput::Planes { hw: (6, 9) },
        output: BufferId(1),
    };
    let weights = program
        .weights
        .iter()
        .enumerate()
        .map(|(i, d)| {
            (0..d.len)
                .map(|j| (((i * 29 + j * 5) % 11) as f32 - 5.0) / 7.0)
                .collect()
        })
        .collect();
    let arena = Arena {
        offsets: vec![0, 2048],
        total_bytes: 2048 + 512,
    };
    (program, weights, arena)
}

/// The face family's steps in one program: a centred first layer (3 x 3, padded) on a 4 x 4 image,
/// a convolution whose `ReLU` follows its residual (the first layer's own output), a per-channel
/// `PReLU` in place, and the classifier over the whole map into 4 outputs.
pub fn faces() -> (Program, Vec<Vec<f32>>, Arena) {
    let first = FirstConv {
        dst: view(0, 0, 8, 0),
        weight: WeightId(0),
        bias: WeightId(1),
        wc: 4,
        k: 3,
        stride: 1,
        pad: 1,
        act: Activation::Relu,
        centred: true,
        in_hw: (4, 4),
    };
    let program = Program {
        buffers: vec![
            BufferDesc { rows: 16, c: 8 },
            BufferDesc { rows: 16, c: 8 },
            BufferDesc { rows: 1, c: 4 },
        ],
        weights: vec![
            WeightDesc { len: 8 * 9 * 4 },
            WeightDesc { len: 8 },
            WeightDesc { len: 8 * 9 * 8 },
            WeightDesc { len: 8 },
            WeightDesc { len: 8 },
            WeightDesc { len: 4 * 16 * 8 },
            WeightDesc { len: 4 },
        ],
        steps: vec![
            Step::First(first),
            Step::Conv(Conv {
                kind: ConvKind::Dense,
                src: view(0, 0, 8, 0),
                dst: view(1, 0, 8, 0),
                residual: Some(view(0, 0, 8, 0)),
                weight: WeightId(2),
                bias: WeightId(3),
                wc: 8,
                k: 3,
                stride: 1,
                pad: 1,
                act: Activation::ReluAfterResidual,
                in_hw: (4, 4),
            }),
            Step::Prelu(Prelu {
                x: view(1, 0, 8, 0),
                hw: (4, 4),
                slope: WeightId(4),
            }),
            Step::MapLinear(MapLinear {
                src: view(1, 0, 8, 0),
                dst: view(2, 0, 4, 0),
                hw: (4, 4),
                weight: WeightId(5),
                bias: WeightId(6),
            }),
        ],
        input: ProgramInput::Planes { hw: (4, 4) },
        output: BufferId(2),
    };
    let weights = program
        .weights
        .iter()
        .enumerate()
        .map(|(i, d)| {
            (0..d.len)
                .map(|j| (((i * 29 + j * 13) % 17) as f32 - 8.0) / 9.0)
                .collect()
        })
        .collect();
    let arena = Arena {
        offsets: vec![0, 1024, 2048],
        total_bytes: 2048 + 32,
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
            form: RowForm::Boxes,
        })],
        input: ProgramInput::Planes { hw: (0, 0) },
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

/// The steps of [`transformer`]: 4 tokens of 32 channels.
fn transformer_steps(t: usize, w: usize) -> Vec<Step> {
    let ch = |b: u32, off: usize, c: usize| view(b, off, c, 0);
    let wt = WeightId;
    let linear = |src: View, dst: View, residual: bool, weight: u32, rows: usize| {
        Step::Linear(Linear {
            src,
            dst,
            residual: residual.then_some(dst),
            weight: wt(weight),
            bias: wt(weight + 1),
            rows,
        })
    };
    let x = ch(0, 0, w);
    let norm = |src: View, dst: View| {
        Step::LayerNorm(LayerNorm {
            src,
            dst,
            weight: wt(2),
            bias: wt(3),
            rows: t,
            eps: 1e-5,
        })
    };
    vec![
        Step::SetRows(Rows {
            x,
            rows: 1,
            table: wt(0),
        }),
        Step::AddRows(Rows {
            x: view(0, 0, w, 1),
            rows: t - 1,
            table: wt(1),
        }),
        norm(x, x),
        norm(x, ch(1, 0, w)),
        linear(ch(1, 0, w), ch(2, 0, 3 * w), false, 4, t),
        Step::Rope(Rope {
            x: ch(2, 0, 2 * w),
            rows: t,
            heads: 2,
            head_dim: w,
            cos: wt(6),
            sin: wt(7),
        }),
        Step::Sdpa(Sdpa {
            q: ch(2, 0, w),
            k: ch(2, w, w),
            v: ch(2, 2 * w, w),
            out: ch(3, 0, w),
            lq: t,
            lk: t,
            heads: 1,
            head_dim: w,
            scale: (w as f32).powf(-0.5),
            causal: false,
        }),
        linear(ch(3, 0, w), x, true, 8, t),
        linear(x, ch(4, 0, 2 * w), false, 10, t),
        Step::Gelu(InPlace {
            x: ch(4, 0, 2 * w),
            rows: t,
        }),
        linear(ch(4, 0, 2 * w), x, true, 12, t),
        linear(x, ch(5, 0, w), false, 14, 1),
        Step::L2Norm(L2Norm {
            src: ch(5, 0, w),
            dst: ch(6, 0, w),
            rows: 1,
            eps: 1e-12,
        }),
    ]
}

/// One transformer block over 4 tokens of 32 channels (one head of 32, fed by the host runner's
/// `Feed`, no input planes): the class row and a position table into the stream, an in-place and a
/// separate layer norm, the fused product, the rotary embedding on its first 64 channels,
/// attention, the output product with the stream as its residual, the MLP with its GELU, a
/// product over the first token only, and the L2 normalisation of that row. Every vit step.
pub fn transformer() -> (Program, Vec<Vec<f32>>, Arena) {
    let (t, w) = (4usize, 32usize);
    let buffers = [
        (t, w),
        (t, w),
        (t, 3 * w),
        (t, w),
        (t, 2 * w),
        (1, w),
        (1, w),
    ];
    let lens = [
        w,
        (t - 1) * w,
        w,
        w,
        3 * w * w,
        3 * w,
        t * w,
        t * w,
        w * w,
        w,
        2 * w * w,
        2 * w,
        w * 2 * w,
        w,
        w * w,
        w,
    ];
    let program = Program {
        buffers: buffers
            .iter()
            .map(|&(rows, c)| BufferDesc { rows, c })
            .collect(),
        weights: lens.iter().map(|&len| WeightDesc { len }).collect(),
        steps: transformer_steps(t, w),
        input: ProgramInput::Planes { hw: (0, 0) },
        output: BufferId(6),
    };
    let weights = program
        .weights
        .iter()
        .enumerate()
        .map(|(i, d)| {
            (0..d.len)
                .map(|j| (((i * 29 + j * 11) % 17) as f32 - 8.0) / 40.0)
                .collect()
        })
        .collect();
    let mut at = 0u64;
    let offsets = (0..program.buffers.len())
        .map(|i| {
            let here = at;
            at += program
                .buffer_bytes(BufferId(i as u32), BATCH)
                .next_multiple_of(256);
            here
        })
        .collect();
    (
        program,
        weights,
        Arena {
            offsets,
            total_bytes: at,
        },
    )
}
