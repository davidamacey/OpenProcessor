//! The programs of the FP16 forms of the sequence and squeeze-excite steps, shared by the host tests
//! (`net_fp16_seq.rs`) and the device leg (`session_seq16.rs`).

#![allow(
    dead_code,
    reason = "each test uses a different subset of the helpers and programs"
)]

use gpu_nn::net::clip::ChannelScale;
use gpu_nn::net::heads::{GlobalPool, Softmax};
use gpu_nn::net::vit::{InPlace, LayerNorm, Linear, Rope, Rows, Sdpa};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Program, ProgramInput, Step, View, WeightDesc,
    WeightId, Window,
};
use gpu_nn::shape::{Activation, WindowMode};

pub fn view(buf: u32, c_off: usize, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off: 0,
    }
}

pub fn whole(buf: u32, c: usize) -> View {
    view(buf, 0, c)
}

pub fn desc(rows: usize, c: usize) -> BufferDesc {
    BufferDesc { rows, c }
}

pub fn weight(len: usize) -> WeightDesc {
    WeightDesc { len }
}

pub fn conv(src: View, dst: View, w: u32, hw: (usize, usize), act: Activation) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual: None,
        weight: WeightId(w),
        bias: WeightId(w + 1),
        wc: src.c,
        k: 1,
        stride: 1,
        pad: 0,
        act,
        in_hw: hw,
    })
}

pub fn linear(src: View, dst: View, w: u32, rows: usize) -> Step {
    Step::Linear(Linear {
        src,
        dst,
        residual: None,
        weight: WeightId(w),
        bias: WeightId(w + 1),
        rows,
    })
}

/// A block of the OCR networks and a classification tail, over an 8 x 8 map of 64 pixels:
/// first layer 3 -> 8, dense 8 -> 16, a 2 x 2 max window padded at the end, a squeeze-excite gate
/// (pool, dense, product), a linear layer 16 -> 32 with GELU, a layer norm of the 32 channels, a
/// class head 32 -> 12 whose bias holds a pad logit and a softmax (the program's answer).
pub fn block() -> Program {
    Program {
        buffers: vec![
            desc(64, 8),  // 0: first layer
            desc(64, 16), // 1: dense
            desc(64, 16), // 2: window
            desc(1, 16),  // 3: pooled
            desc(1, 16),  // 4: gate
            desc(64, 32), // 5: linear
            desc(64, 32), // 6: layer norm
            desc(64, 12), // 7: logits
            desc(64, 12), // 8: probabilities
        ],
        weights: vec![
            weight(8 * 8),   // 0 first weight
            weight(8),       // 1 first bias
            weight(16 * 8),  // 2 dense
            weight(16),      // 3
            weight(16 * 16), // 4 gate dense
            weight(16),      // 5
            weight(32 * 16), // 6 linear weight
            weight(32),      // 7 linear bias
            weight(32),      // 8 layer norm gain
            weight(32),      // 9 layer norm bias
            weight(12 * 32), // 10 head weight
            weight(12),      // 11 head bias
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: whole(0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                centred: false,
                in_hw: (8, 8),
            }),
            conv(whole(0, 8), whole(1, 16), 2, (8, 8), Activation::Relu),
            Step::Window(Window {
                mode: WindowMode::Max,
                src: whole(1, 16),
                dst: whole(2, 16),
                in_hw: (8, 8),
                window: (2, 2),
                stride: (1, 1),
                pad_end: (1, 1),
            }),
            Step::GlobalPool(GlobalPool {
                src: whole(2, 16),
                dst: whole(3, 16),
                in_hw: (8, 8),
            }),
            conv(
                whole(3, 16),
                whole(4, 16),
                4,
                (1, 1),
                Activation::HardSigmoid,
            ),
            Step::ChannelScale(ChannelScale {
                x: whole(2, 16),
                gate: whole(4, 16),
                hw: (8, 8),
            }),
            linear(whole(2, 16), whole(5, 32), 6, 64),
            Step::Gelu(InPlace {
                x: whole(5, 32),
                rows: 64,
            }),
            Step::LayerNorm(LayerNorm {
                src: whole(5, 32),
                dst: whole(6, 32),
                weight: WeightId(8),
                bias: WeightId(9),
                rows: 64,
                eps: 1e-5,
            }),
            linear(whole(6, 32), whole(7, 12), 10, 64),
            Step::Softmax(Softmax {
                src: whole(7, 12),
                dst: whole(8, 12),
                rows: 64,
            }),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(8),
    }
}

/// First layer to a `qkv` buffer of two heads of 8 channels (16 tokens), a row table added to the
/// first two tokens, rotary embedding of the queries, attention, a projection, GELU, a layer norm and
/// a class head into the program's answer.
pub fn attention() -> Program {
    Program {
        buffers: vec![
            desc(16, 48), // 0: qkv
            desc(16, 16), // 1: context
            desc(16, 16), // 2: projection
            desc(16, 16), // 3: layer norm
            desc(16, 8),  // 4: head
        ],
        weights: vec![
            weight(48 * 8),  // 0 first weight
            weight(48),      // 1 first bias
            weight(16 * 8),  // 2 rope cos
            weight(16 * 8),  // 3 rope sin
            weight(2 * 48),  // 4 row table
            weight(16 * 16), // 5 projection weight
            weight(16),      // 6 projection bias
            weight(16),      // 7 layer norm gain
            weight(16),      // 8 layer norm bias
            weight(8 * 16),  // 9 head weight
            weight(8),       // 10 head bias
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: whole(0, 48),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::None,
                centred: false,
                in_hw: (4, 4),
            }),
            Step::AddRows(Rows {
                x: whole(0, 48),
                rows: 2,
                table: WeightId(4),
            }),
            Step::Rope(Rope {
                x: view(0, 0, 16),
                rows: 16,
                heads: 2,
                head_dim: 8,
                cos: WeightId(2),
                sin: WeightId(3),
            }),
            Step::Sdpa(Sdpa {
                q: view(0, 0, 16),
                k: view(0, 16, 16),
                v: view(0, 32, 16),
                out: whole(1, 16),
                lq: 16,
                lk: 16,
                heads: 2,
                head_dim: 8,
                scale: 0.353_553_4,
                causal: false,
            }),
            linear(whole(1, 16), whole(2, 16), 5, 16),
            Step::Gelu(InPlace {
                x: whole(2, 16),
                rows: 16,
            }),
            Step::LayerNorm(LayerNorm {
                src: whole(2, 16),
                dst: whole(3, 16),
                weight: WeightId(7),
                bias: WeightId(8),
                rows: 16,
                eps: 1e-5,
            }),
            linear(whole(3, 16), whole(4, 8), 9, 16),
        ],
        input: ProgramInput::Planes { hw: (4, 4) },
        output: BufferId(4),
    }
}
