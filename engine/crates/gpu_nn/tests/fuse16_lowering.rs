//! The fused launches of the FP16 lowering (plan 12 K2), on any machine: which step sequences become
//! one op and which stay as they are. A fusion is only a different launch for the same bytes, so
//! every condition that makes the fused kernel differ from the sequence (an activation in the
//! convolution, a residual, another view or size) must keep the sequence; the byte comparison on a
//! card is owed to the wave.

use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::clip::ChannelScale;
use gpu_nn::net::cuda::{Op, TileChoice, launches_fp16};
use gpu_nn::net::faces::Prelu;
use gpu_nn::net::fp16::Fp16Program;
use gpu_nn::net::heads::GlobalPool;
use gpu_nn::net::host::Arena;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Program, ProgramInput, Step, View, WeightDesc,
    WeightId,
};
use gpu_nn::shape::Activation;

struct Fixed;

impl TileChoice for Fixed {
    fn conv(&self, _: &Conv, _: usize) -> Tile {
        Tile::T64x64W8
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
    ops_with(p, batch, &Fixed)
}

fn ops_with(p: &Program, batch: usize, tiles: &dyn TileChoice) -> Vec<Op> {
    let fp = Fp16Program::new(p).expect("an FP16 form");
    let mut ops = launches_fp16(&fp, &arena_of(&fp, batch), batch, tiles)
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

/// A first layer to a 16-channel map (buffer 0), the squeeze-excite block of PP-OCRv6 over it (the pool
/// to buffer 1, the convolutions to buffers 2 and 3) and the gate's product with the map, in place.
/// The weights: 0 and 1 the first layer, 2 and 3 the squeeze, 4 and 5 the excite.
fn gate_program(acts: (Activation, Activation), extra_reader: bool) -> Program {
    let one = |src: View, dst: View, act, w: u32| {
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
            in_hw: (1, 1),
        })
    };
    let mut buffers = vec![
        BufferDesc { rows: 64, c: 16 },
        BufferDesc { rows: 1, c: 16 },
        BufferDesc { rows: 1, c: 8 },
        BufferDesc { rows: 1, c: 16 },
    ];
    let mut steps = vec![
        Step::First(FirstConv {
            dst: view(0, 0, 16),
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
        Step::GlobalPool(GlobalPool {
            src: view(0, 0, 16),
            dst: view(1, 0, 16),
            in_hw: (8, 8),
        }),
        one(view(1, 0, 16), view(2, 0, 8), acts.0, 2),
        one(view(2, 0, 8), view(3, 0, 16), acts.1, 4),
        Step::ChannelScale(ChannelScale {
            x: view(0, 0, 16),
            gate: view(3, 0, 16),
            hw: (8, 8),
        }),
    ];
    if extra_reader {
        buffers.push(BufferDesc { rows: 1, c: 8 });
        steps.push(one(view(1, 0, 16), view(4, 0, 8), Activation::None, 6));
    }
    Program {
        buffers,
        weights: weights(&[128, 16, 128, 8, 128, 16, 128, 8]),
        steps,
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(0),
    }
}

fn gates(ops: &[Op]) -> usize {
    ops.iter().filter(|o| matches!(o, Op::SeGate16(_))).count()
}

#[test]
fn the_pool_and_the_two_convolutions_of_a_squeeze_excite_block_are_one_launch() {
    let relu_then_hard = (Activation::Relu, Activation::HardSigmoid);
    for batch in [1, 8] {
        let ops = ops_of(&gate_program(relu_then_hard, false), batch);
        assert_eq!(ops.len(), 3, "the first layer, the gate, the product");
        assert_eq!(gates(&ops), 1);
        assert!(matches!(ops[2], Op::Scale16(_)));
        let Op::SeGate16(g) = ops[1] else {
            panic!("the gate")
        };
        assert_eq!((g.shape.c, g.se), (16, 8));
    }
}

#[test]
fn the_gate_arm_launches_the_three_steps_of_the_group_apart() {
    let program = gate_program((Activation::Relu, Activation::HardSigmoid), false);
    let mut table = TuneTable::new();
    table.add_arm("gate_apart").expect("a known arm");
    for batch in [1, 8] {
        let joined = ops_of(&program, batch);
        let apart = ops_with(&program, batch, &Tiles(&table));
        assert_eq!(apart.len(), joined.len() + 2, "one launch becomes three");
        assert_eq!(gates(&apart), 0);
        assert!(matches!(
            apart[..],
            [
                Op::First16(_),
                Op::GlobalPool16(_),
                Op::ConvMma(_),
                Op::ConvMma(_),
                Op::Scale16(_)
            ]
        ));
        assert_eq!(
            gates(&ops_with(&program, batch, &Tiles(&TuneTable::new()))),
            1
        );
    }
}

#[test]
fn another_activation_or_another_reader_of_the_pooled_vector_keeps_the_launches() {
    let cases = [
        (
            "a squeeze with another activation",
            gate_program((Activation::Silu, Activation::HardSigmoid), false),
        ),
        (
            "an excite with another activation",
            gate_program((Activation::Relu, Activation::Sigmoid), false),
        ),
        (
            "a reader of the pooled vector",
            gate_program((Activation::Relu, Activation::HardSigmoid), true),
        ),
    ];
    for (what, p) in cases {
        let ops = ops_of(&p, 2);
        assert_eq!(gates(&ops), 0, "{what}");
        assert!(
            ops.iter().any(|o| matches!(o, Op::GlobalPool16(_))),
            "{what}"
        );
    }
}

/// A first layer to a `c`-channel map of 64 rows (buffer 0) and a pair of pointwise depthwise
/// convolutions from it into buffer 1 (the dynamic tanh of the reader's norms); `second_in` and
/// `second_out` name the buffers the second convolution reads and writes.
fn pair_program(second: (u32, u32), acts: (Activation, Activation), residual: bool) -> Program {
    let dw = |src: u32, dst: u32, act, w: u32, residual: Option<View>| {
        Step::Conv(Conv {
            kind: ConvKind::Depthwise,
            src: view(src, 0, 16),
            dst: view(dst, 0, 16),
            residual,
            weight: WeightId(w),
            bias: WeightId(w + 1),
            wc: 16,
            k: 1,
            stride: 1,
            pad: 0,
            act,
            in_hw: (64, 1),
        })
    };
    Program {
        buffers: vec![
            BufferDesc { rows: 64, c: 16 },
            BufferDesc { rows: 64, c: 16 },
            BufferDesc { rows: 64, c: 16 },
        ],
        weights: weights(&[128, 16, 16, 16, 16, 16]),
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 0, 16),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                centred: false,
                in_hw: (64, 1),
            }),
            dw(0, 1, acts.0, 2, None),
            dw(
                second.0,
                second.1,
                acts.1,
                4,
                residual.then(|| view(0, 0, 16)),
            ),
        ],
        input: ProgramInput::Planes { hw: (64, 1) },
        output: BufferId(1),
    }
}

fn pairs(ops: &[Op]) -> usize {
    ops.iter().filter(|o| matches!(o, Op::DwPair16(_))).count()
}

fn depthwise_launches(ops: &[Op]) -> usize {
    ops.iter().filter(|o| matches!(o, Op::Dw16(_))).count()
}

#[test]
fn two_pointwise_depthwise_convolutions_on_one_view_are_one_launch() {
    let sigmoid_then_none = (Activation::Sigmoid, Activation::None);
    for batch in [1, 8] {
        let ops = ops_of(&pair_program((1, 1), sigmoid_then_none, false), batch);
        assert_eq!(ops.len(), 2, "the first layer and the pair");
        assert_eq!(pairs(&ops), 1);
        assert_eq!(depthwise_launches(&ops), 0);
        let Op::DwPair16(p) = ops[1] else {
            panic!("the pair")
        };
        assert_eq!((p.first.act, p.second.act), sigmoid_then_none);
    }
}

#[test]
fn a_second_convolution_elsewhere_or_with_a_residual_keeps_the_two_launches() {
    let acts = (Activation::Sigmoid, Activation::None);
    let cases = [
        // The second one writes another buffer, so the first one's result is a value somebody may read.
        ("another destination", pair_program((1, 2), acts, false)),
        ("a residual", pair_program((1, 1), acts, true)),
        // The second one reads a buffer the first did not write.
        ("another source", pair_program((0, 1), acts, false)),
    ];
    for (what, p) in cases {
        let ops = ops_of(&p, 2);
        assert_eq!(pairs(&ops), 0, "{what}");
        assert_eq!(depthwise_launches(&ops), 2, "{what}");
    }
}
