//! The FP16 form of the 2 x 2 transposed convolution (the prototype head's upsample) on the host:
//! its expression through the tensor-core convolution writes every element where the float kernel
//! does, the launches take the geometry written here as literals, and a segmentation head's mask
//! branch has an FP16 form, lowers to it and runs it.

#[expect(
    dead_code,
    reason = "the helpers of the shared module serve the other numerics tests"
)]
mod common;
#[expect(
    dead_code,
    reason = "the other kernels' bounds serve their own numerics tests"
)]
#[path = "common/fp16_bound.rs"]
mod fp16_bound;

use common::{halves, passes, round16, values, wide, wide32};
use fp16_bound::{cmp16_bounded, sum_bound};
use gpu_nn::kernels::NnKernels;
use gpu_nn::kernels::convmma::Tile;
use gpu_nn::net::cuda::{Op, TileChoice, launches, launches_fp16};
use gpu_nn::net::fp16::{Format, Fp16Error, Fp16Program};
use gpu_nn::net::host::{HostError, run, run_fp16};
use gpu_nn::net::segpose::ConvT2;
use gpu_nn::net::session::{arena, arena_fp16};
use gpu_nn::net::tune::{BatchBucket, ConvKey, Tiles, TuneTable, layer_keys};
use gpu_nn::net::{
    BufferDesc, BufferId, Conv, ConvKind, FirstConv, Program, ProgramInput, Step, View, WeightDesc,
    WeightId,
};
use gpu_nn::reference::convmma;
use gpu_nn::reference::segpose::convt2;
use gpu_nn::shape::{Activation, ConvShape, ConvT2Products, Layout, MapShape};
use half::f16;

/// The oracle of the float kernel (`yolo_convt2_f32`) in f64 on the same FP16 values.
fn oracle(
    map: MapShape,
    src: &[f64],
    weight: &[f64],
    bias: &[f64],
    (c_out, wc): (usize, usize),
) -> Vec<f64> {
    let layout = Layout::dense(map.h, map.w, map.c);
    convt2(&map, src, layout, (weight, bias), (c_out, wc))
}

// ------------------------------------------------------------------------- where each element goes

/// `(destination, input pixel y * 2 + x, tap a * 2 + b, output channel)` of all 32 elements of the
/// dense `[4][4][2]` output of a 2 x 2 input with two channels: output row `2y + a`, column
/// `2x + b`.
const TABLE: [(usize, usize, usize, usize); 32] = [
    // Output row 0: y 0, a 0.
    (0, 0, 0, 0),
    (1, 0, 0, 1),
    (2, 0, 1, 0),
    (3, 0, 1, 1),
    (4, 1, 0, 0),
    (5, 1, 0, 1),
    (6, 1, 1, 0),
    (7, 1, 1, 1),
    // Output row 1: y 0, a 1.
    (8, 0, 2, 0),
    (9, 0, 2, 1),
    (10, 0, 3, 0),
    (11, 0, 3, 1),
    (12, 1, 2, 0),
    (13, 1, 2, 1),
    (14, 1, 3, 0),
    (15, 1, 3, 1),
    // Output row 2: y 1, a 0.
    (16, 2, 0, 0),
    (17, 2, 0, 1),
    (18, 2, 1, 0),
    (19, 2, 1, 1),
    (20, 3, 0, 0),
    (21, 3, 0, 1),
    (22, 3, 1, 0),
    (23, 3, 1, 1),
    // Output row 3: y 1, a 1.
    (24, 2, 2, 0),
    (25, 2, 2, 1),
    (26, 2, 3, 0),
    (27, 2, 3, 1),
    (28, 3, 2, 0),
    (29, 3, 2, 1),
    (30, 3, 3, 0),
    (31, 3, 3, 1),
];

#[test]
fn every_element_of_the_small_case_lands_where_the_float_kernel_writes_it() {
    // One image, 2 x 2 pixels of two channels; the weights' stride is 8, and what lies past the
    // two channels of a row is a value no output may contain.
    let pixels: [[u16; 2]; 4] = [[2, 1], [3, 5], [7, 4], [6, 9]];
    let bias = [0.5f32, -2.0];
    let src: Vec<f16> = pixels
        .iter()
        .flatten()
        .map(|v| f16::from_f32(f32::from(*v)))
        .collect();
    let weight_of = |tap: usize, o: usize, c: usize| (16 * tap + 4 * o + c + 1) as u16;
    let mut weight = vec![f16::from_f32(1000.0); 4 * 2 * 8];
    for tap in 0..4 {
        for o in 0..2 {
            for c in 0..2 {
                weight[(tap * 2 + o) * 8 + c] = f16::from_f32(f32::from(weight_of(tap, o, c)));
            }
        }
    }
    let map = MapShape {
        batch: 1,
        h: 2,
        w: 2,
        c: 2,
    };
    let got = convmma::convt2(map, (&src, Layout::dense(2, 2, 2)), &weight, &bias, (2, 8));
    assert_eq!(got.len(), 32);
    let mut seen = Vec::new();
    for (row, &(to, pixel, tap, o)) in TABLE.iter().enumerate() {
        assert_eq!(to, row, "the table lists every destination once, in order");
        let sum: u16 = (0..2)
            .map(|c| pixels[pixel][c] * weight_of(tap, o, c))
            .sum();
        let want = f32::from(sum) + bias[o];
        assert_eq!(
            got[to].to_f32().to_bits(),
            want.to_bits(),
            "element {to}: pixel {pixel}, tap {tap}, channel {o} wants {want}, got {}",
            got[to]
        );
        seen.push(want.to_bits());
    }
    // Every element has its own value, so two exchanged destinations cannot both match.
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 32);
    let float = oracle(map, &wide(&src), &wide(&weight), &wide32(&bias), (2, 8));
    assert_eq!(got, round16(float.into_iter()));
}

#[test]
fn the_launches_take_these_strides_and_offsets() {
    // Two images of 2 x 3 pixels, 8 channels read from a buffer of 12, 16 written.
    let map = MapShape {
        batch: 2,
        h: 2,
        w: 3,
        c: 8,
    };
    let even = ConvT2Products::new(map, 12, 16, 8);
    assert_eq!(
        even.shape,
        ConvShape {
            batch: 4,
            h: 1,
            w: 3,
            c_in: 8,
            c_out: 16,
            k: 1,
            stride: 1,
            pad: 0,
        }
    );
    assert_eq!(even.src, Layout { pix: 12, img: 36 });
    assert_eq!(even.dst, Layout { pix: 32, img: 192 });
    assert_eq!((even.dst_z, even.w_z, even.wc), (16, 128, 8));
    assert_eq!((even.dst_start(0), even.dst_start(1)), (0, 96));
    assert_eq!((even.weight_start(0), even.weight_start(1)), (0, 256));
    // An odd channel count and a map higher than wide.
    let tall = MapShape {
        batch: 1,
        h: 3,
        w: 2,
        c: 2,
    };
    let odd = ConvT2Products::new(tall, 2, 3, 8);
    assert_eq!((odd.shape.batch, odd.shape.w, odd.shape.c_out), (3, 2, 3));
    assert_eq!(odd.src, Layout { pix: 2, img: 4 });
    assert_eq!(odd.dst, Layout { pix: 6, img: 24 });
    assert_eq!((odd.dst_z, odd.w_z), (3, 24));
    assert_eq!((odd.dst_start(1), odd.weight_start(1)), (12, 48));
}

#[test]
fn integer_data_match_the_float_kernel_element_for_element() {
    let whole = |len: usize, seed: u32| -> Vec<f32> {
        values(len, seed, -3.0, 3.0)
            .iter()
            .map(|v| v.round())
            .collect()
    };
    for (c_in, c_out) in [(8, 3), (16, 8)] {
        let map = MapShape {
            batch: 2,
            h: 3,
            w: 2,
            c: c_in,
        };
        let src = halves(&whole(2 * 3 * 2 * c_in, 11));
        let weight = halves(&whole(4 * c_out * c_in, 12));
        let bias = whole(c_out, 13);
        let got = convmma::convt2(
            map,
            (&src, Layout::dense(3, 2, c_in)),
            &weight,
            &bias,
            (c_out, c_in),
        );
        let float = oracle(
            map,
            &wide(&src),
            &wide(&weight),
            &wide32(&bias),
            (c_out, c_in),
        );
        assert_eq!(got, round16(float.into_iter()), "{c_in} -> {c_out}");
    }
}

#[test]
fn real_values_stay_inside_the_derived_bound() {
    // Each element is one dot product of `c_in` exact FP16 products in an FP32 accumulator, the
    // bias and one FP16 store: |got - want| <= step16(want) + 2 * 8 * sqrt(c_in + 8) * 2^-23 * M,
    // M = sum |x w| + |bias| (`common/fp16_bound.rs`, Higham and Mary 2019, Theorem 3.1). The
    // splitting into launches and groups adds no rounding.
    let (c_in, c_out) = (32, 24);
    let map = MapShape {
        batch: 2,
        h: 3,
        w: 5,
        c: c_in,
    };
    let src = halves(&values(2 * 3 * 5 * c_in, 21, -2.0, 2.0));
    let weight = halves(&values(4 * c_out * c_in, 22, -0.3, 0.3));
    let bias = values(c_out, 23, -0.5, 0.5);
    let got = convmma::convt2(
        map,
        (&src, Layout::dense(3, 5, c_in)),
        &weight,
        &bias,
        (c_out, c_in),
    );
    let (x, w, b) = (wide(&src), wide(&weight), wide32(&bias));
    let want = round16(oracle(map, &x, &w, &b, (c_out, c_in)).into_iter());
    let abs = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x.abs()).collect() };
    let magnitude = oracle(map, &abs(&x), &abs(&w), &abs(&b), (c_out, c_in));
    passes(
        "convmma_f16_t64x64w8",
        "transposed 2 x 3 x 5 x 32 -> 24",
        &cmp16_bounded(&got, &want, &sum_bound(&magnitude, c_in)),
    );
}

// ----------------------------------------------------------------------- the mask branch as a program

const HW: (usize, usize) = (4, 6);
/// Pixels of the input map and of the upsampled one.
const PIXELS: (usize, usize) = (24, 96);

fn view(buf: u32, c_off: usize, c: usize) -> View {
    View {
        buf: BufferId(buf),
        c_off,
        c,
        row_off: 0,
    }
}

fn dense(src: View, dst: View, weight: u32, in_hw: (usize, usize)) -> Step {
    Step::Conv(Conv {
        kind: ConvKind::Dense,
        src,
        dst,
        residual: None,
        weight: WeightId(weight),
        bias: WeightId(weight + 1),
        wc: src.c.next_multiple_of(8),
        k: 1,
        stride: 1,
        pad: 0,
        act: Activation::Silu,
        in_hw,
    })
}

/// A first layer (3 -> 8, 3 x 3), then the shape of a mask branch: a 1 x 1 convolution (8 -> 16),
/// the transposed convolution (16 -> 16, 4 x 6 to 8 x 12) and a 1 x 1 convolution (16 -> 8).
fn mask_branch() -> Program {
    let buffers = [(PIXELS.0, 8), (PIXELS.0, 16), (PIXELS.1, 16), (PIXELS.1, 8)];
    let weights = [8 * 9 * 8, 8, 16 * 8, 16, 4 * 16 * 16, 16, 8 * 16, 8];
    Program {
        buffers: buffers
            .iter()
            .map(|&(rows, c)| BufferDesc { rows, c })
            .collect(),
        weights: weights.iter().map(|&len| WeightDesc { len }).collect(),
        steps: vec![
            Step::First(FirstConv {
                dst: view(0, 0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 3,
                stride: 1,
                pad: 1,
                act: Activation::Silu,
                centred: false,
                in_hw: HW,
            }),
            dense(view(0, 0, 8), view(1, 0, 16), 2, HW),
            Step::ConvT2(ConvT2 {
                src: view(1, 0, 16),
                dst: view(2, 0, 16),
                weight: WeightId(4),
                bias: WeightId(5),
                wc: 16,
                in_hw: HW,
            }),
            dense(view(2, 0, 16), view(3, 0, 8), 6, (8, 12)),
        ],
        input: ProgramInput::Planes { hw: HW },
        output: BufferId(3),
    }
}

fn mask_weights(program: &Program) -> Vec<Vec<f32>> {
    program
        .weights
        .iter()
        .zip(31..)
        .map(|(w, seed)| values(w.len, seed, -0.25, 0.25))
        .collect()
}

/// A tile of its own for the launches that write the upsampled buffer from the input's pixels.
struct Rule;

impl TileChoice for Rule {
    fn conv(&self, conv: &Conv, _batch: usize) -> Tile {
        if conv.dst.buf == BufferId(2) && conv.in_hw == HW {
            Tile::T128x128
        } else {
            Tile::T64x64W8
        }
    }
}

#[test]
fn a_mask_branch_has_an_fp16_form_and_lowers_to_the_two_launches() {
    let batch = 3;
    let fp = Fp16Program::new(&mask_branch()).expect("an FP16 form");
    assert!(fp.fp16_steps.iter().all(|fp16| *fp16));
    assert_eq!(fp.formats[1..3], [Format::F16, Format::F16]);
    assert_eq!(
        fp.weight_formats[4..6],
        [Format::F16, Format::F32],
        "the transposed convolution's weight and bias"
    );
    let arena = arena_fp16(&fp, batch).expect("an arena");
    let plan = launches_fp16(&fp, &arena, batch, &Rule).expect("lowers");
    let Op::ConvT2Mma(op) = plan.ops[2] else {
        panic!("{:?}", plan.ops[2])
    };
    assert_eq!(op.tile, Tile::T128x128);
    assert_eq!(
        op.products.shape,
        ConvShape {
            batch: batch * 4,
            h: 1,
            w: 6,
            c_in: 16,
            c_out: 16,
            k: 1,
            stride: 1,
            pad: 0,
        }
    );
    assert_eq!(op.products.src, Layout { pix: 16, img: 96 });
    assert_eq!(op.products.dst, Layout { pix: 32, img: 384 });
    assert_eq!(
        (op.products.dst_z, op.products.w_z, op.products.wc),
        (16, 256, 16)
    );
    assert_eq!((op.weight, op.bias), (WeightId(4), WeightId(5)));
    let src = plan.pools.u16_read.as_slice()[op.src];
    let dst = plan.pools.u16_write.as_slice()[op.dst];
    assert_eq!(
        (src.byte, src.len),
        (arena.offsets[1], batch * PIXELS.0 * 16)
    );
    assert_eq!(
        (dst.byte, dst.len),
        (arena.offsets[2], batch * PIXELS.1 * 16)
    );
    assert!(plan.ops[2].needs_convmma());
    assert_eq!(
        plan.ops[2].entries(),
        [(NnKernels::Convmma, "convmma_f16_t128x128")]
    );
}

#[test]
fn a_tune_lists_the_upsample_and_the_lowering_takes_the_tile_recorded_for_it() {
    let program = mask_branch();
    // The 1 x 1 convolution of the images' own pixels with the step's channels. Neither
    // convolution of the branch has that shape.
    let key = ConvKey {
        c_in: 16,
        c_out: 16,
        k: 1,
        stride: 1,
        pad: 0,
        out_hw: HW,
        residual: false,
    };
    assert!(layer_keys(&program).contains(&key));

    let fp = Fp16Program::new(&program).expect("an FP16 form");
    let arena = arena_fp16(&fp, 3).expect("an arena");
    let mut table = TuneTable::new();
    table.record(key, BatchBucket::of(3), Tile::T64x64W8);
    let plan = launches_fp16(&fp, &arena, 3, &Tiles(&table)).expect("lowers");
    let Op::ConvT2Mma(op) = plan.ops[2] else {
        panic!("{:?}", plan.ops[2])
    };
    assert_eq!(op.tile, Tile::T64x64W8);
}

#[test]
fn the_fp32_lowering_of_a_mask_branch_keeps_the_float_kernel() {
    let batch = 3;
    let program = mask_branch();
    let arena = arena(&program, batch).expect("an arena");
    let plan = launches(&program, &arena, batch).expect("lowers");
    let Op::ConvT2(op) = plan.ops[2] else {
        panic!("{:?}", plan.ops[2])
    };
    assert_eq!(
        op.shape,
        MapShape {
            batch,
            h: 4,
            w: 6,
            c: 16
        }
    );
    assert_eq!((op.c_out, op.wc), (16, 16));
    assert_eq!(op.src.layout, Layout { pix: 16, img: 384 });
    assert_eq!(op.dst.layout, Layout { pix: 16, img: 1536 });
    let src = plan.pools.f32_read.as_slice()[op.src.slot];
    let dst = plan.pools.f32_write.as_slice()[op.dst.slot];
    assert_eq!(
        (src.byte, src.len),
        (arena.offsets[1], batch * PIXELS.0 * 16)
    );
    assert_eq!(
        (dst.byte, dst.len),
        (arena.offsets[2], batch * PIXELS.1 * 16)
    );
    assert_eq!(
        plan.ops[2].entries(),
        [(NnKernels::Yolo, "yolo_convt2_f32")]
    );
}

/// The FP16 emulations of the mask branch's kernels, one after another.
fn composed(weights: &[Vec<f32>], input: &[u8], batch: usize) -> Vec<f32> {
    let conv_shape = |h, w, c_in, c_out, k, pad| ConvShape {
        batch,
        h,
        w,
        c_in,
        c_out,
        k,
        stride: 1,
        pad,
    };
    let first = convmma::first_u8(
        &conv_shape(4, 6, 3, 8, 3, 1),
        input,
        (&halves(&weights[0]), 8),
        &weights[1],
        (Activation::Silu, false),
    );
    let narrow = convmma::conv(
        &conv_shape(4, 6, 8, 16, 1, 0),
        8,
        (&first, Layout::dense(4, 6, 8)),
        &halves(&weights[2]),
        &weights[3],
        Activation::Silu,
        None,
    );
    let map = MapShape {
        batch,
        h: 4,
        w: 6,
        c: 16,
    };
    let up = convmma::convt2(
        map,
        (&narrow, Layout::dense(4, 6, 16)),
        &halves(&weights[4]),
        &weights[5],
        (16, 16),
    );
    let out = convmma::conv(
        &conv_shape(8, 12, 16, 8, 1, 0),
        16,
        (&up, Layout::dense(8, 12, 16)),
        &halves(&weights[6]),
        &weights[7],
        Activation::Silu,
        None,
    );
    out.iter().map(|v| v.to_f32()).collect()
}

#[test]
fn a_mask_branch_runs_in_fp16_as_its_kernels_compose_and_an_image_alone_the_same() {
    let program = mask_branch();
    let weights = mask_weights(&program);
    let image = 3 * PIXELS.0;
    let input: Vec<u8> = (0..2 * image).map(|i| (i * 37 % 251) as u8).collect();
    let both = run_fp16(
        &program,
        &weights,
        &arena(&program, 2).expect("an arena"),
        2,
        &input,
    )
    .expect("a run");
    assert_eq!(both, composed(&weights, &input, 2));
    let second = run_fp16(
        &program,
        &weights,
        &arena(&program, 1).expect("an arena"),
        1,
        &input[image..],
    )
    .expect("a run");
    assert_eq!(second, both[PIXELS.1 * 8..]);
}

/// The mask branch with a transposed convolution the tensor cores cannot take, each case valid for
/// the float kernel.
fn refused_branches() -> [(&'static str, Program); 5] {
    let range = |c_off: usize| {
        let mut p = mask_branch();
        p.buffers[2].c = 24;
        if let Step::ConvT2(t) = &mut p.steps[2] {
            t.dst.c_off = c_off;
        }
        if let Step::Conv(c) = &mut p.steps[3] {
            c.src.c_off = c_off;
        }
        p
    };
    let mut longer_output = mask_branch();
    longer_output.buffers[2].rows += 4;
    let mut longer_input = mask_branch();
    longer_input.buffers[1].rows += 4;
    let mut twelve = mask_branch();
    twelve.buffers[2].c = 12;
    twelve.weights[4].len = 4 * 12 * 16;
    twelve.weights[5].len = 12;
    if let Step::ConvT2(t) = &mut twelve.steps[2] {
        t.dst.c = 12;
    }
    if let Step::Conv(c) = &mut twelve.steps[3] {
        c.src.c = 12;
    }
    [
        ("the first channels of a wider output", range(0)),
        ("later channels of a wider output", range(8)),
        ("an output buffer with further rows", longer_output),
        ("an input buffer with further rows", longer_input),
        ("12 output channels", twelve),
    ]
}

#[test]
fn a_transposed_convolution_the_tensor_cores_cannot_take_is_refused_naming_its_step() {
    for (case, program) in refused_branches() {
        let weights = mask_weights(&program);
        let arena = arena(&program, 1).expect("an arena");
        let input = vec![0u8; 3 * PIXELS.0];
        assert!(
            run(&program, &weights, &arena, 1, &input).is_ok(),
            "{case}: the float path runs it"
        );
        assert!(
            launches(&program, &arena, 1).is_ok(),
            "{case}: and lowers for the card at FP32"
        );
        let form = Fp16Program::new(&program);
        assert!(
            matches!(form, Err(Fp16Error::TransposedConv { step: 2, .. })),
            "{case}: {form:?}"
        );
        let ran = run_fp16(&program, &weights, &arena, 1, &input);
        assert!(
            matches!(&ran, Err(HostError::Operands(what))
                if what.starts_with("step 2: an FP16 transposed convolution")),
            "{case}: {ran:?}"
        );
    }
}
