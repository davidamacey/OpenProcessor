//! Rung 2 of the parity ladder on the host for the `conv` and `yolo` areas (plan section 7): each
//! kernel's arithmetic as written (the host references instantiated with `f32`) against its f64
//! oracle (the same bodies with `f64`), judged by the kernel's row of
//! `engine/kernels/tolerances.toml`, and then with a defect the kernel could plausibly carry,
//! which must miss its limit by at least [`gpu_parity::PLANTED_MARGIN`].
//! `OP_NUMERICS_MEASURE=1` prints every figure and judges nothing.

#[expect(
    dead_code,
    reason = "the FP16 helpers of the shared module serve the other numerics tests"
)]
mod common;

use common::{cmp32, measuring, passes, round32, tolerance, values, wide32};
use gpu_nn::reference::conv::{
    ConvOperands, Residual, conv, conv_first_u8, dwconv, max_blur, prelu,
};
use gpu_nn::reference::yolo::{attn_emulate, attn_oracle, dfl, maxpool5, upsample2};
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};
use gpu_parity::{Agreement, PLANTED_MARGIN};

/// Checks that a planted defect misses the row by the margin.
fn caught(kernel: &str, defect: &str, agreement: &Agreement) {
    if measuring() {
        eprintln!("{kernel}, planted {defect}: {agreement:?}");
        return;
    }
    let ratio = tolerance(kernel)
        .check_planted(agreement, defect, PLANTED_MARGIN)
        .unwrap_or_else(|error| panic!("{kernel}: {error}; {agreement:?}"));
    eprintln!("{kernel}, planted {defect}: {ratio:.1} times the limit");
}

/// One convolution case: shape, activation, whether a residual joins.
struct Case {
    name: &'static str,
    shape: ConvShape,
    act: Activation,
    residual: bool,
}

fn cases() -> Vec<Case> {
    let s = |batch, h, w, c_in, c_out, k, stride, pad| ConvShape {
        batch,
        h,
        w,
        c_in,
        c_out,
        k,
        stride,
        pad,
    };
    vec![
        Case {
            name: "3x3 s2 odd map",
            shape: s(2, 11, 13, 5, 7, 3, 2, 1),
            act: Activation::Silu,
            residual: false,
        },
        Case {
            name: "1x1 sigmoid",
            shape: s(2, 7, 9, 16, 9, 1, 1, 0),
            act: Activation::Sigmoid,
            residual: false,
        },
        Case {
            name: "3x3 s1 residual",
            shape: s(1, 10, 10, 24, 8, 3, 1, 1),
            act: Activation::Silu,
            residual: true,
        },
        Case {
            name: "3x3 s1 relu after residual",
            shape: s(2, 9, 9, 24, 8, 3, 1, 1),
            act: Activation::ReluAfterResidual,
            residual: true,
        },
        Case {
            name: "3x3 s1 deep",
            shape: s(1, 8, 8, 96, 16, 3, 1, 1),
            act: Activation::None,
            residual: false,
        },
    ]
}

/// Weights `[oc][k * k][wc]`, the channels past `c_in` set to 1000 so a kernel that reads them fails.
fn weights(shape: &ConvShape, wc: usize, seed: u32) -> Vec<f32> {
    let mut w = values(shape.c_out * shape.k * shape.k * wc, seed, -0.5, 0.5);
    for (i, v) in w.iter_mut().enumerate() {
        if i % wc >= shape.c_in {
            *v = 1000.0;
        }
    }
    w
}

/// Each output channel's kernel taps in reverse order.
fn flip_taps(weight: &[f32], taps: usize, wc: usize) -> Vec<f32> {
    weight
        .chunks(taps * wc)
        .flat_map(|oc| oc.chunks(wc).rev().flatten().copied().collect::<Vec<_>>())
        .collect()
}

fn widen(v: &[f32]) -> Vec<f64> {
    wide32(v)
}

struct Data {
    src: Vec<f32>,
    weight: Vec<f32>,
    bias: Vec<f32>,
    res: Vec<f32>,
    wc: usize,
}

fn data(case: &Case, seed: u32) -> Data {
    let s = &case.shape;
    let wc = s.c_in.next_multiple_of(8);
    let (oh, ow) = s.out_size().expect("a valid case");
    Data {
        src: values(s.batch * s.h * s.w * s.c_in, seed, -2.0, 2.0),
        weight: weights(s, wc, seed + 1),
        bias: values(s.c_out, seed + 2, -1.0, 1.0),
        res: values(s.batch * oh * ow * s.c_out, seed + 3, -1.0, 1.0),
        wc,
    }
}

fn run<R: gpu_nn::reference::real::Real>(
    case: &Case,
    d: (&[R], &[R], &[R], &[R]),
    wc: usize,
    act: Activation,
) -> Vec<R> {
    let s = &case.shape;
    let (oh, ow) = s.out_size().expect("a valid case");
    let operands = ConvOperands {
        src: d.0,
        src_layout: Layout::dense(s.h, s.w, s.c_in),
        weight: d.1,
        wc,
        bias: d.2,
        act,
        residual: case.residual.then_some(Residual {
            data: d.3,
            layout: Layout::dense(oh, ow, s.c_out),
        }),
    };
    conv(s, &operands)
}

#[test]
fn the_dense_conv_as_written_passes_and_planted_defects_are_caught() {
    for (n, case) in cases().iter().enumerate() {
        let d = data(case, 100 + 10 * n as u32);
        let want = round32(
            run(
                case,
                (
                    &widen(&d.src),
                    &widen(&d.weight),
                    &widen(&d.bias),
                    &widen(&d.res),
                ),
                d.wc,
                case.act,
            )
            .into_iter()
            .map(|v: f64| v),
        );
        let got = run(case, (&d.src, &d.weight, &d.bias, &d.res), d.wc, case.act);
        passes("conv_nhwc_f32", case.name, &cmp32(&got, &want));
        if n != 0 {
            continue;
        }
        let no_bias = run(
            case,
            (&d.src, &d.weight, &vec![0.0; d.bias.len()], &d.res),
            d.wc,
            case.act,
        );
        caught("conv_nhwc_f32", "bias omitted", &cmp32(&no_bias, &want));
        let swapped = run(
            case,
            (&d.src, &d.weight, &d.bias, &d.res),
            d.wc,
            Activation::Sigmoid,
        );
        caught("conv_nhwc_f32", "sigmoid for silu", &cmp32(&swapped, &want));
        let flipped = flip_taps(&d.weight, case.shape.k * case.shape.k, d.wc);
        let wrong = run(case, (&d.src, &flipped, &d.bias, &d.res), d.wc, case.act);
        caught(
            "conv_nhwc_f32",
            "kernel taps flipped",
            &cmp32(&wrong, &want),
        );
    }
}

#[test]
fn the_first_layer_as_written_passes_and_a_missing_scale_is_caught() {
    let shape = ConvShape {
        batch: 2,
        h: 15,
        w: 17,
        c_in: 3,
        c_out: 8,
        k: 3,
        stride: 2,
        pad: 1,
    };
    let bytes: Vec<u8> = values(2 * 3 * 15 * 17, 301, 0.0, 255.9)
        .iter()
        .map(|v| *v as u8)
        .collect();
    let w = weights(&shape, 8, 302);
    let b = values(8, 303, -1.0, 1.0);
    let want = round32(
        conv_first_u8(
            &shape,
            &bytes,
            &widen(&w),
            8,
            &widen(&b),
            Activation::Silu,
            false,
        )
        .into_iter(),
    );
    let got = conv_first_u8(&shape, &bytes, &w, 8, &b, Activation::Silu, false);
    passes(
        "conv_first_u8_f32",
        "2 x 3 x 15 x 17, 3x3 s2",
        &cmp32(&got, &want),
    );
    // The centred layer: (v - 127.5) / 255, judged by the same row.
    let centred_want = round32(
        conv_first_u8(
            &shape,
            &bytes,
            &widen(&w),
            8,
            &widen(&b),
            Activation::Relu,
            true,
        )
        .into_iter(),
    );
    let centred = conv_first_u8(&shape, &bytes, &w, 8, &b, Activation::Relu, true);
    passes(
        "conv_first_u8_f32",
        "2 x 3 x 15 x 17, 3x3 s2, centred",
        &cmp32(&centred, &centred_want),
    );
    // A centring forgotten: the plain division in its place.
    let uncentred = conv_first_u8(&shape, &bytes, &w, 8, &b, Activation::Relu, false);
    caught(
        "conv_first_u8_f32",
        "centring forgotten",
        &cmp32(&uncentred, &centred_want),
    );
    // The bytes fed as raw 0..255 (no division): off by a factor of 255 before the activation.
    let unscaled: Vec<f32> = {
        let plane = 15 * 17;
        let src: Vec<f32> = bytes.iter().map(|v| f32::from(*v)).collect();
        let nhwc: Vec<f32> = (0..2 * plane)
            .flat_map(|i| (0..3).map(move |c| (i, c)))
            .map(|(i, c)| src[(i / plane) * 3 * plane + c * plane + i % plane])
            .collect();
        let op = ConvOperands {
            src: &nhwc,
            src_layout: Layout::dense(15, 17, 3),
            weight: &w,
            wc: 8,
            bias: &b,
            act: Activation::Silu,
            residual: None,
        };
        conv(&shape, &op)
    };
    caught(
        "conv_first_u8_f32",
        "no division by 255",
        &cmp32(&unscaled, &want),
    );
}

fn dw_operands<'a>(src: &'a [f32], w: &'a [f32], b: &'a [f32]) -> ConvOperands<'a, f32> {
    ConvOperands {
        src,
        src_layout: Layout::dense(9, 11, 12),
        weight: w,
        wc: 16,
        bias: b,
        act: Activation::Silu,
        residual: None,
    }
}

#[test]
fn the_depthwise_conv_as_written_passes_and_channel_mixing_is_caught() {
    let shape = ConvShape {
        batch: 2,
        h: 9,
        w: 11,
        c_in: 12,
        c_out: 12,
        k: 3,
        stride: 1,
        pad: 1,
    };
    let wc = 16;
    let src = values(2 * 9 * 11 * 12, 311, -2.0, 2.0);
    let w = values(9 * wc, 312, -0.5, 0.5);
    let b = values(12, 313, -1.0, 1.0);
    let wide_w = widen(&w);
    let (ws, wb) = (widen(&src), widen(&b));
    let oracle = ConvOperands {
        src: &ws,
        src_layout: Layout::dense(9, 11, 12),
        weight: &wide_w,
        wc,
        bias: &wb,
        act: Activation::Silu,
        residual: None,
    };
    let want = round32(dwconv(&shape, &oracle).into_iter());
    passes(
        "conv_dw_f32",
        "2 x 9 x 11 x 12",
        &cmp32(&dwconv(&shape, &dw_operands(&src, &w, &b)), &want),
    );
    // Reading the neighbouring channel instead of its own.
    let mut shifted = src;
    shifted.rotate_left(1);
    caught(
        "conv_dw_f32",
        "reads channel c + 1",
        &cmp32(&dwconv(&shape, &dw_operands(&shifted, &w, &b)), &want),
    );
}

/// `src` (`pixels` of `c` channels) with output channel `o` reading input channel `pick(o)`: the
/// input a plain depthwise convolution of `c * mult` channels needs to equal one with a multiplier.
fn expanded(src: &[f32], c: usize, out: usize, pick: impl Fn(usize) -> usize) -> Vec<f32> {
    src.chunks(c)
        .flat_map(|pixel| (0..out).map(|o| pixel[pick(o)]).collect::<Vec<_>>())
        .collect()
}

#[test]
fn the_depthwise_conv_with_a_channel_multiplier_passes_and_the_interleaved_grouping_is_caught() {
    let (c_in, mult) = (6, 2);
    let c_out = c_in * mult;
    let shape = ConvShape {
        batch: 2,
        h: 9,
        w: 11,
        c_in,
        c_out,
        k: 3,
        stride: 2,
        pad: 1,
    };
    let wc = 16;
    let src = values(2 * 9 * 11 * c_in, 331, -2.0, 2.0);
    let w = values(9 * wc, 332, -0.5, 0.5);
    let b = values(c_out, 333, -1.0, 1.0);
    let (wide_w, wb, ws) = (widen(&w), widen(&b), widen(&src));
    let oracle = ConvOperands {
        src: &ws,
        src_layout: Layout::dense(9, 11, c_in),
        weight: &wide_w,
        wc,
        bias: &wb,
        act: Activation::Relu,
        residual: None,
    };
    let want = round32(dwconv(&shape, &oracle).into_iter());
    let got = ConvOperands {
        src: &src,
        src_layout: Layout::dense(9, 11, c_in),
        weight: &w,
        wc,
        bias: &b,
        act: Activation::Relu,
        residual: None,
    };
    passes(
        "conv_dw_f32",
        "multiplier 2, 2 x 9 x 11 x 6, ReLU, stride 2",
        &cmp32(&dwconv(&shape, &got), &want),
    );
    // The multiplier is `PyTorch`'s grouping: output `o` reads input `o / 2`, which is what a plain
    // depthwise convolution over the input with each channel repeated twice computes.
    let plain = ConvShape {
        c_in: c_out,
        ..shape
    };
    let repeated = expanded(&src, c_in, c_out, |o| o / mult);
    let same = dwconv(
        &plain,
        &ConvOperands {
            src: &repeated,
            src_layout: Layout::dense(9, 11, c_out),
            ..got
        },
    );
    assert_eq!(
        same,
        dwconv(&shape, &got),
        "the multiplier is the repeated input"
    );
    // Output `o` reading input `o % 6`: the interleaved grouping, the classic slip.
    let interleaved = expanded(&src, c_in, c_out, |o| o % c_in);
    let wrong = dwconv(
        &plain,
        &ConvOperands {
            src: &interleaved,
            src_layout: Layout::dense(9, 11, c_out),
            ..got
        },
    );
    caught(
        "conv_dw_f32",
        "interleaved channel grouping",
        &cmp32(&wrong, &want),
    );
}

#[test]
fn relu_in_the_conv_epilogue_clamps_after_the_bias_and_a_leak_is_caught() {
    let shape = ConvShape {
        batch: 1,
        h: 5,
        w: 5,
        c_in: 8,
        c_out: 8,
        k: 1,
        stride: 1,
        pad: 0,
    };
    let src = values(25 * 8, 341, -2.0, 2.0);
    let w = values(8 * 8, 342, -1.0, 1.0);
    let b = values(8, 343, -0.5, 0.5);
    let operands = |act| ConvOperands {
        src: &src,
        src_layout: Layout::dense(5, 5, 8),
        weight: &w,
        wc: 8,
        bias: &b,
        act,
        residual: None,
    };
    let linear = conv(&shape, &operands(Activation::None));
    let wide_src = widen(&src);
    let (ww, wb) = (widen(&w), widen(&b));
    let oracle = ConvOperands {
        src: &wide_src,
        src_layout: Layout::dense(5, 5, 8),
        weight: &ww,
        wc: 8,
        bias: &wb,
        act: Activation::Relu,
        residual: None,
    };
    let want = round32(conv(&shape, &oracle).into_iter());
    passes(
        "conv_nhwc_f32",
        "1x1, ReLU",
        &cmp32(&conv(&shape, &operands(Activation::Relu)), &want),
    );
    assert!(
        linear.iter().any(|v| *v < 0.0),
        "the case has negative sums"
    );
    let leaky: Vec<f32> = linear
        .iter()
        .map(|v| if *v < 0.0 { v * 0.1 } else { *v })
        .collect();
    caught("conv_nhwc_f32", "leaky ReLU", &cmp32(&leaky, &want));
}

#[test]
fn pool_and_upsample_are_exact_and_planted_defects_are_caught() {
    let shape = MapShape {
        batch: 2,
        h: 9,
        w: 13,
        c: 6,
    };
    let src = values(2 * 9 * 13 * 6, 321, -3.0, 3.0);
    let layout = Layout::dense(9, 13, 6);
    let want = round32(maxpool5(&shape, &widen(&src), layout).into_iter());
    passes(
        "yolo_maxpool5_f32",
        "2 x 9 x 13 x 6",
        &cmp32(&maxpool5(&shape, &src, layout), &want),
    );
    // Half the maxima lowered: a pool that reads the wrong window at every other element.
    let small = maxpool5(&shape, &src, layout);
    let tilted: Vec<f32> = small
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 0 { *v - 0.5 } else { *v })
        .collect();
    caught(
        "yolo_maxpool5_f32",
        "half the elements lowered",
        &cmp32(&tilted, &want),
    );
    let want = round32(upsample2(&shape, &widen(&src), layout).into_iter());
    passes(
        "yolo_upsample2_f32",
        "2 x 9 x 13 x 6",
        &cmp32(&upsample2(&shape, &src, layout), &want),
    );
    let mut shifted = upsample2(&shape, &src, layout);
    shifted.rotate_left(6);
    caught(
        "yolo_upsample2_f32",
        "shifted by one pixel",
        &cmp32(&shifted, &want),
    );
}

#[test]
fn the_dfl_as_written_passes_and_taking_the_arg_max_is_caught() {
    let shape = MapShape {
        batch: 2,
        h: 5,
        w: 7,
        c: 64,
    };
    let src = values(2 * 5 * 7 * 64, 331, -4.0, 4.0);
    let layout = Layout::dense(5, 7, 64);
    let want = round32(dfl(&shape, &widen(&src), layout, 16).into_iter());
    passes(
        "yolo_dfl_f32",
        "2 x 5 x 7, reg_max 16",
        &cmp32(&dfl(&shape, &src, layout, 16), &want),
    );
    let hard: Vec<f32> = src
        .chunks(16)
        .map(|bins| {
            bins.iter()
                .enumerate()
                .fold(
                    (0, f32::MIN),
                    |a, (i, v)| if *v > a.1 { (i, *v) } else { a },
                )
                .0 as f32
        })
        .collect();
    caught(
        "yolo_dfl_f32",
        "arg-max instead of expectation",
        &cmp32(&hard, &want),
    );
}

#[test]
fn attention_as_written_passes_and_a_missing_scale_is_caught() {
    let shape = AttnShape {
        batch: 2,
        tokens: 37,
        heads: 2,
        key_dim: 8,
        head_dim: 16,
        scale: 8f32.powf(-0.5),
    };
    let layout = Layout::dense(1, 37, 2 * (2 * 8 + 16));
    let qkv = values(2 * 37 * 64, 341, -1.5, 1.5);
    let want = attn_oracle::<f64>(&shape, &widen(&qkv), layout);
    let got = attn_emulate(&shape, &qkv, layout);
    passes(
        "yolo_attn_f32",
        "2 x 37 tokens x 2 heads",
        &cmp32(&got.ctx, &round32(want.ctx.iter().copied())),
    );
    passes(
        "yolo_attn_f32",
        "value copy",
        &cmp32(&got.v, &round32(want.v.iter().copied())),
    );
    let unscaled = attn_emulate(
        &AttnShape {
            scale: 1.0,
            ..shape
        },
        &qkv,
        layout,
    );
    caught(
        "yolo_attn_f32",
        "query scale omitted",
        &cmp32(&unscaled.ctx, &round32(want.ctx.iter().copied())),
    );
}

/// Where the 2 x 2 pool of a max-blur defect looks.
#[derive(Clone, Copy)]
enum PoolWindow {
    /// The real one: the pixel and the three after it (padding at the end).
    After,
    /// A defect: no pool, the pixel itself.
    None,
    /// A defect: the pixel and the three before it (padding at the beginning).
    Before,
}

/// The max-blur pool with a plausible slip: the pool forgotten, or padded at the wrong side.
fn max_blur_defective(
    shape: &MapShape,
    src: &[f32],
    weight: &[f32],
    window: PoolWindow,
) -> Vec<f32> {
    let MapShape { batch, h, w, c } = *shape;
    let (oh, ow) = shape.max_blur_size().expect("a valid case");
    let layout = Layout::dense(h, w, c);
    let pooled = |n: usize, y: usize, x: usize, ch: usize| -> f32 {
        let offsets: &[(i64, i64)] = match window {
            PoolWindow::After => &[(0, 0), (0, 1), (1, 0), (1, 1)],
            PoolWindow::None => &[(0, 0)],
            PoolWindow::Before => &[(0, 0), (0, -1), (-1, 0), (-1, -1)],
        };
        offsets
            .iter()
            .filter_map(|(dy, dx)| {
                let (iy, ix) = (y as i64 + dy, x as i64 + dx);
                (iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < w)
                    .then(|| src[layout.at(n, iy as usize * w + ix as usize, ch)])
            })
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let mut out = Vec::new();
    for n in 0..batch {
        for y in 0..oh {
            for x in 0..ow {
                for ch in 0..c {
                    let mut acc = 0.0f32;
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (py, px) = (2 * y + ky, 2 * x + kx);
                            if py < h && px < w {
                                acc += pooled(n, py, px, ch) * weight[(ky * 3 + kx) * c + ch];
                            }
                        }
                    }
                    out.push(acc);
                }
            }
        }
    }
    out
}

#[test]
fn the_max_blur_pool_as_written_passes_and_the_classic_defects_are_caught() {
    // An even map, an odd one (the end padding of the pool and of the blur both bite) and a wide one.
    for (shape, seed) in [
        (
            MapShape {
                batch: 2,
                h: 10,
                w: 14,
                c: 6,
            },
            331,
        ),
        (
            MapShape {
                batch: 2,
                h: 9,
                w: 13,
                c: 5,
            },
            332,
        ),
        (
            MapShape {
                batch: 1,
                h: 16,
                w: 40,
                c: 12,
            },
            333,
        ),
    ] {
        let layout = Layout::dense(shape.h, shape.w, shape.c);
        let src = values(shape.batch * shape.h * shape.w * shape.c, seed, -3.0, 3.0);
        let weight = values(9 * shape.c, seed + 1, -0.5, 0.5);
        let want = round32(max_blur(&shape, &widen(&src), layout, &widen(&weight)).into_iter());
        let label = format!("{} x {} x {} x {}", shape.batch, shape.h, shape.w, shape.c);
        passes(
            "conv_maxblur_f32",
            &label,
            &cmp32(&max_blur(&shape, &src, layout, &weight), &want),
        );
        // The emulation as written is the shared body; the slips are separate code.
        let as_written = max_blur_defective(&shape, &src, &weight, PoolWindow::After);
        passes(
            "conv_maxblur_f32",
            &format!("{label}, the slip-free copy"),
            &cmp32(&as_written, &want),
        );
        if shape.h == 10 {
            for (window, defect) in [
                (PoolWindow::None, "pool forgotten"),
                (PoolWindow::Before, "pool padded at the beginning"),
            ] {
                let wrong = max_blur_defective(&shape, &src, &weight, window);
                caught("conv_maxblur_f32", defect, &cmp32(&wrong, &want));
            }
        }
    }
}

#[test]
fn conv_prelu_is_exact_and_a_wrong_branch_or_axis_is_caught() {
    for (shape, seed) in [
        (
            MapShape {
                batch: 2,
                h: 7,
                w: 9,
                c: 5,
            },
            341,
        ),
        (
            MapShape {
                batch: 1,
                h: 14,
                w: 14,
                c: 64,
            },
            342,
        ),
    ] {
        let layout = Layout::dense(shape.h, shape.w, shape.c);
        let x = values(shape.batch * shape.h * shape.w * shape.c, seed, -3.0, 3.0);
        let slope = values(shape.c, seed + 1, -1.5, 1.5);
        let want = round32(prelu(&shape, (&widen(&x), layout), &widen(&slope)).into_iter());
        let label = format!("{} x {} x {} x {}", shape.batch, shape.h, shape.w, shape.c);
        passes(
            "conv_prelu_f32",
            &label,
            &cmp32(&prelu(&shape, (&x, layout), &slope), &want),
        );
        if shape.c == 5 {
            // The slope read per pixel instead of per channel, and a ReLU where a slope belongs.
            let by_pixel: Vec<f32> = x
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if *v < 0.0 {
                        v * slope[(i / shape.c) % shape.c]
                    } else {
                        *v
                    }
                })
                .collect();
            caught(
                "conv_prelu_f32",
                "slope on the wrong axis",
                &cmp32(&by_pixel, &want),
            );
            let relu: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
            caught("conv_prelu_f32", "a plain ReLU", &cmp32(&relu, &want));
        }
    }
}
