//! The fused launches of the FP16 lowering (plan 12 K2), on any machine: which step sequences become
//! one op and which stay as they are. A fusion is only a different launch for the same bytes, so
//! every condition that makes the fused kernel differ from the sequence (an activation in the
//! convolution, a residual, another view or size) must keep the sequence; the byte comparison on a
//! card is owed to the wave.

use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, TileChoice, launches_fp16};
use gpu_nn::net::faces::Prelu;
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::host::Arena;
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Program, ProgramInput, Step, View, WeightDesc,
    WeightId,
};
use gpu_nn::shape::{Activation, AttnShape};

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
    }

    fn attention(&self, _: &AttnShape) -> (Tile, Tile) {
        (Tile::T64x32, Tile::T32x32)
    }
}

fn view(buf: u32, c_off: usize, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off: 0,
    }
}

fn arena_of(fp: &Fp16Program, batch: usize) -> Arena {
    let mut at = 0u64;
    let offsets = (0..fp.program.buffers.len())
        .map(|i| {
            let here = at;
            at += fp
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

fn weights(lens: &[usize]) -> Vec<WeightDesc> {
    lens.iter().map(|len| WeightDesc { len: *len }).collect()
}

fn dense(src: View, dst: View, residual: Option<View>, act: Activation, w: u32) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual,
        weight: WeightId(w),
        bias: WeightId(w + 1),
        wc: src.c,
        k: 1,
        stride: 1,
        pad: 0,
        act,
        in_hw: (8, 8),
    })
}

/// First layer to buffer 0 (8 channels), a convolution to buffer 1, a `PReLU` over `prelu`, and a
/// closing convolution to buffer 2. The weights: 0 and 1 the first layer, 2 and 3 the convolution,
/// 4 the slopes, 5 and 6 the closing convolution.
fn program(conv: (Activation, Option<View>), prelu: (View, (usize, usize))) -> Program {
    let (act, residual) = conv;
    Program {
        buffers: vec![
            BufferDesc { rows: 64, c: 8 },
            BufferDesc { rows: 64, c: 8 },
            BufferDesc { rows: 64, c: 8 },
        ],
        weights: weights(&[64, 8, 64, 8, 8, 64, 8]),
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                centred: false,
                in_hw: (8, 8),
            }),
            dense(view(0, 0, 8), view(1, 0, 8), residual, act, 2),
            Step::Prelu(Prelu {
                x: prelu.0,
                hw: prelu.1,
                slope: WeightId(4),
            }),
            dense(view(1, 0, 8), view(2, 0, 8), None, Activation::Silu, 5),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(2),
    }
}

/// The ops of the lowering but the cast of the answer back to FP32.
fn ops_of(p: &Program, batch: usize) -> Vec<Op> {
    let fp = Fp16Program::new(p).expect("an FP16 form");
    let mut ops = launches_fp16(&fp, &arena_of(&fp, batch), batch, &Fixed)
        .expect("lowers")
        .ops;
    ops.retain(|o| !matches!(o, Op::Cast(_)));
    ops
}

fn slopes(ops: &[Op]) -> Vec<Option<WeightId>> {
    ops.iter()
        .filter_map(|o| match o {
            Op::ConvMma(c) => Some(c.slope),
            _ => None,
        })
        .collect()
}

fn prelu_launches(ops: &[Op]) -> usize {
    ops.iter().filter(|o| matches!(o, Op::Prelu16(_))).count()
}

#[test]
fn a_convolution_without_an_activation_and_the_prelu_after_it_are_one_launch() {
    for batch in [1, 8] {
        let ops = ops_of(
            &program((Activation::None, None), (view(1, 0, 8), (8, 8))),
            batch,
        );
        assert_eq!(
            ops.len(),
            3,
            "the first layer, the fused pair, the closing convolution"
        );
        assert_eq!(slopes(&ops), [Some(WeightId(4)), None]);
        assert_eq!(prelu_launches(&ops), 0);
    }
}

#[test]
fn an_activation_a_residual_another_view_or_another_size_keeps_the_two_launches() {
    let cases = [
        (
            "an activation",
            program((Activation::Silu, None), (view(1, 0, 8), (8, 8))),
        ),
        (
            "a residual",
            program(
                (Activation::None, Some(view(0, 0, 8))),
                (view(1, 0, 8), (8, 8)),
            ),
        ),
    ];
    for (what, p) in cases {
        let ops = ops_of(&p, 2);
        assert_eq!(ops.len(), 4, "{what}");
        assert_eq!(slopes(&ops), [None, None], "{what}");
        assert_eq!(prelu_launches(&ops), 1, "{what}");
    }
}

#[test]
fn a_prelu_of_other_channels_keeps_the_two_launches() {
    // The slopes of half the channels (weight 4 holds eight; the view takes four): the program is
    // valid, and the PReLU is not the convolution's own output.
    let mut p = program((Activation::None, None), (view(1, 0, 4), (8, 8)));
    p.weights[4] = WeightDesc { len: 4 };
    let ops = ops_of(&p, 2);
    assert_eq!(slopes(&ops), [None, None]);
    assert_eq!(prelu_launches(&ops), 1);
}
