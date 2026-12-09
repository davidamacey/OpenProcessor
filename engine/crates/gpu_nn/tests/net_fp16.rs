//! The FP16 host runner (card P2.3, the FP16 lowering): a program run through `run_fp16` is, step by
//! step, the composition of the kernels' emulations; an overflowing activation is a typed error; a
//! convolution that has no tensor-core form is refused.

use gpu_nn::net::host::{Arena, HostError, run, run_fp16};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Pool, Program, ProgramInput, Step, View,
    WeightDesc, WeightId,
};
use gpu_nn::reference::conv::Residual;
use gpu_nn::reference::convmma;
use gpu_nn::shape::{Activation, ConvShape, Layout, MapShape};
use half::f16;

fn view(buf: u32, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off: 0,
        c,
        row_off: 0,
    }
}

/// First layer 3 -> 8 (3x3), dense 1x1 8 -> 16 with `SiLU`, 5x5 max pool: all on 8 x 8 pixels.
fn chain(c_mid: usize) -> (Program, Vec<Vec<f32>>) {
    let program = Program {
        buffers: vec![
            BufferDesc { rows: 64, c: 8 },
            BufferDesc { rows: 64, c: 16 },
            BufferDesc { rows: 64, c: 16 },
        ],
        weights: vec![
            WeightDesc { len: 8 * 9 * 8 },
            WeightDesc { len: 8 },
            WeightDesc {
                len: 16 * c_mid.next_multiple_of(8),
            },
            WeightDesc { len: 16 },
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 3,
                stride: 1,
                pad: 1,
                act: Activation::Silu,
                centred: false,
                in_hw: (8, 8),
            }),
            Step::Conv(Conv {
                kind: ConvKind::Dense,
                src: view(0, c_mid),
                dst: view(1, 16),
                residual: None,
                weight: WeightId(2),
                bias: WeightId(3),
                wc: c_mid.next_multiple_of(8),
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                in_hw: (8, 8),
            }),
            Step::MaxPool5(Pool {
                src: view(1, 16),
                dst: view(2, 16),
                in_hw: (8, 8),
            }),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(2),
    };
    let ramp = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 120.0)
            .collect()
    };
    let weights = vec![
        ramp(8 * 9 * 8, 1),
        ramp(8, 2),
        ramp(16 * c_mid.next_multiple_of(8), 3),
        ramp(16, 4),
    ];
    (program, weights)
}

fn arena(batch: u64) -> Arena {
    let words = |c: u64| batch * 64 * c * 4;
    Arena {
        offsets: vec![0, words(8), words(8) + words(16)],
        total_bytes: words(8) + 2 * words(16),
    }
}

fn input(batch: usize) -> Vec<u8> {
    (0..batch * 3 * 64).map(|i| (i * 7 % 256) as u8).collect()
}

#[test]
fn a_program_in_fp16_is_the_composition_of_the_kernels_emulations() {
    let (program, weights) = chain(8);
    let batch = 2;
    let got = run_fp16(
        &program,
        &weights,
        &arena(batch as u64),
        batch,
        &input(batch),
    )
    .expect("runs");

    // The same three kernels, by hand.
    let half = |w: &[f32]| w.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
    let first_shape = ConvShape {
        batch,
        h: 8,
        w: 8,
        c_in: 3,
        c_out: 8,
        k: 3,
        stride: 1,
        pad: 1,
    };
    let a = convmma::first_u8(
        &first_shape,
        &input(batch),
        (&half(&weights[0]), 8),
        &weights[1],
        (Activation::Silu, false),
    );
    let conv_shape = ConvShape {
        batch,
        h: 8,
        w: 8,
        c_in: 8,
        c_out: 16,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let b = convmma::conv(
        &conv_shape,
        8,
        (&a, Layout::dense(8, 8, 8)),
        &half(&weights[2]),
        &weights[3],
        Activation::Silu,
        None,
    );
    let map = MapShape {
        batch,
        h: 8,
        w: 8,
        c: 16,
    };
    let c = convmma::maxpool5(&map, &b, Layout::dense(8, 8, 16));
    let want: Vec<f32> = c.iter().map(|v| v.to_f32()).collect();
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // The FP32 path is close but not the same: the FP16 rounding is real.
    let reference = run(
        &program,
        &weights,
        &arena(batch as u64),
        batch,
        &input(batch),
    )
    .expect("fp32");
    let worst = got
        .iter()
        .zip(&reference)
        .map(|(g, r)| (g - r).abs())
        .fold(0.0f32, f32::max);
    assert!(worst > 0.0 && worst < 5e-3, "worst difference {worst}");
}

#[test]
fn an_overflowing_activation_is_a_typed_error_not_an_answer() {
    let (program, mut weights) = chain(8);
    for v in &mut weights[2] {
        *v *= 2.0e5;
    }
    let result = run_fp16(&program, &weights, &arena(1), 1, &input(1));
    assert_eq!(result, Err(HostError::Fp16Overflow));
    // The FP32 path serves the same batch.
    assert!(run(&program, &weights, &arena(1), 1, &input(1)).is_ok());
}

#[test]
fn a_convolution_input_that_is_not_a_multiple_of_8_channels_is_refused() {
    let (program, weights) = chain(4);
    match run_fp16(&program, &weights, &arena(1), 1, &input(1)) {
        Err(HostError::Operands(message)) => {
            assert!(message.contains("multiple of 8"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A 1 x 1 convolution of one pixel whose sum is `sum` and whose residual is `res`, through the
/// emulation of the tensor-core epilogue with `act`.
fn epilogue_of(act: Activation, sum: f32, res: f32) -> f32 {
    let shape = ConvShape {
        batch: 1,
        h: 1,
        w: 1,
        c_in: 8,
        c_out: 1,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let src = [f16::from_f32(1.0); 8];
    let mut weight = [f16::ZERO; 8];
    weight[0] = f16::from_f32(sum);
    let residual = [f16::from_f32(res)];
    convmma::conv(
        &shape,
        8,
        (&src, Layout::dense(1, 1, 8)),
        &weight,
        &[0.0],
        act,
        Some(Residual {
            data: &residual,
            layout: Layout::dense(1, 1, 1),
        }),
    )[0]
    .to_f32()
}

#[test]
fn a_relu_after_the_residual_clamps_the_sum_not_the_convolution() {
    // The ReLU of a basic block acts on `conv + shortcut`; a ReLU before the residual would give
    // 0.5 for the first case and 3 for the third.
    assert_eq!(epilogue_of(Activation::ReluAfterResidual, -1.0, 0.5), 0.0);
    assert_eq!(epilogue_of(Activation::ReluAfterResidual, 1.0, -0.25), 0.75);
    assert_eq!(epilogue_of(Activation::ReluAfterResidual, -1.0, 3.0), 2.0);
    assert_eq!(epilogue_of(Activation::Relu, -1.0, 0.5), 0.5);
}

#[test]
fn a_program_with_a_relu_after_the_residual_runs_in_fp16_as_the_kernels_emulations() {
    let (mut program, weights) = chain(8);
    let Step::Conv(conv) = &mut program.steps[1] else {
        panic!("the second step is the convolution");
    };
    conv.act = Activation::ReluAfterResidual;
    conv.residual = Some(view(2, 16));
    let got = run_fp16(&program, &weights, &arena(1), 1, &input(1)).expect("runs in FP16");

    let half = |w: &[f32]| w.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
    let a = convmma::first_u8(
        &ConvShape {
            batch: 1,
            h: 8,
            w: 8,
            c_in: 3,
            c_out: 8,
            k: 3,
            stride: 1,
            pad: 1,
        },
        &input(1),
        (&half(&weights[0]), 8),
        &weights[1],
        (Activation::Silu, false),
    );
    // The residual buffer is untouched when the convolution runs: zeros.
    let zeros = vec![f16::ZERO; 64 * 16];
    let b = convmma::conv(
        &ConvShape {
            batch: 1,
            h: 8,
            w: 8,
            c_in: 8,
            c_out: 16,
            k: 1,
            stride: 1,
            pad: 0,
        },
        8,
        (&a, Layout::dense(8, 8, 8)),
        &half(&weights[2]),
        &weights[3],
        Activation::ReluAfterResidual,
        Some(Residual {
            data: &zeros,
            layout: Layout::dense(8, 8, 16),
        }),
    );
    let c = convmma::maxpool5(
        &MapShape {
            batch: 1,
            h: 8,
            w: 8,
            c: 16,
        },
        &b,
        Layout::dense(8, 8, 16),
    );
    let want: Vec<u32> = c.iter().map(|v| v.to_f32().to_bits()).collect();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
    assert!(got.iter().all(|v| *v >= 0.0));
}
