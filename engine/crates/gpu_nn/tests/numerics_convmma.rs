//! Rung 2 on the host for the `convmma` area (card P2.3, kernels K1 and K7): the tensor-core
//! convolution, attention arm A (the stride trick on the convolution) and arm B (the fused
//! kernel), each as the device computes it ([`gpu_nn::reference::convmma`]) against the f64
//! oracle on the same FP16 values, judged by the rows of `engine/kernels/tolerances.toml` under the
//! derived FP16 bound (`common/fp16_bound.rs`), then with defects a kernel could plausibly carry
//! (a dropped term, a dropped tile edge, a write one pixel off, an FP16 accumulator, a wrong
//! scale), which must miss the bound by the planted margin. Integer data, the CUTLASS testbed's
//! method, makes every sum exact, so there the tiles must match the oracle bit for bit. The last
//! test is the FP16 path against the FP32 path on one set of FP32 data, at the documented bound of
//! the product precision.

#[expect(
    dead_code,
    reason = "the FP32 helpers of the shared module serve the other numerics tests"
)]
mod common;
#[path = "common/fp16_bound.rs"]
mod fp16_bound;

use common::{cmp16, halves, measuring, passes, round16, tolerance, values, wide, wide32};
use fp16_bound::{attn_bound, cmp16_bounded, conv_bound, dw_bound, first_u8_bound, maxblur_bound};
use gpu_nn::reference::conv::{ConvOperands, Residual, conv as conv_oracle};
use gpu_nn::reference::convmma::{
    self, MmaOperands, attn_flash, attn_gemm, conv as conv_mma, vtrans,
};
use gpu_nn::reference::yolo::attn_oracle;
use gpu_nn::shape::{Activation, AttnShape, ConvShape, Layout};
use gpu_parity::{Agreement, PLANTED_MARGIN};
use half::f16;

/// The tile entries share one body, so one set of figures judges all eight rows.
const TILES: [&str; 8] = [
    "convmma_f16_t128x256",
    "convmma_f16_t128x128",
    "convmma_f16_t128x64",
    "convmma_f16_t64x128",
    "convmma_f16_t64x64w8",
    "convmma_f16_t64x64w4",
    "convmma_f16_t64x32",
    "convmma_f16_t32x32",
];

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

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    shape: ConvShape,
    act: Activation,
    residual: bool,
    /// Elements between two input pixels: more than `c_in` is a view of a wider buffer.
    src_pix: usize,
}

const fn shape(
    batch: usize,
    (h, w): (usize, usize),
    (c_in, c_out): (usize, usize),
    (k, stride, pad): (usize, usize, usize),
) -> ConvShape {
    ConvShape {
        batch,
        h,
        w,
        c_in,
        c_out,
        k,
        stride,
        pad,
    }
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "1x1 s1",
            shape: shape(2, (7, 9), (16, 24), (1, 1, 0)),
            act: Activation::Silu,
            residual: false,
            src_pix: 16,
        },
        Case {
            name: "3x3 s1 residual",
            shape: shape(1, (10, 10), (24, 40), (3, 1, 1)),
            act: Activation::Silu,
            residual: true,
            src_pix: 24,
        },
        Case {
            name: "3x3 s2",
            shape: shape(2, (13, 11), (16, 33), (3, 2, 1)),
            act: Activation::Silu,
            residual: false,
            src_pix: 16,
        },
        Case {
            name: "3x3 s1 deep, view of a wider buffer",
            shape: shape(1, (8, 8), (96, 16), (3, 1, 1)),
            act: Activation::None,
            residual: false,
            src_pix: 104,
        },
        Case {
            name: "1x1 odd output channels",
            shape: shape(1, (6, 6), (32, 9), (1, 1, 0)),
            act: Activation::Relu,
            residual: false,
            src_pix: 32,
        },
    ]
}

#[derive(Clone)]
struct Data {
    src: Vec<f16>,
    weight: Vec<f16>,
    bias: Vec<f32>,
    res: Vec<f16>,
    wc: usize,
}

fn data(case: &Case, seed: u32) -> Data {
    let s = &case.shape;
    let wc = s.c_in.next_multiple_of(8);
    let (oh, ow) = s.out_size().expect("a valid case");
    let mut src = values(s.batch * s.h * s.w * case.src_pix, seed, -2.0, 2.0);
    // Channels of the wider buffer past `c_in` hold 1000: a kernel that reads them fails.
    for (i, v) in src.iter_mut().enumerate() {
        if i % case.src_pix >= s.c_in {
            *v = 1000.0;
        }
    }
    Data {
        src: halves(&src),
        weight: halves(&values(s.c_out * s.k * s.k * wc, seed + 1, -0.5, 0.5)),
        bias: values(s.c_out, seed + 2, -1.0, 1.0),
        res: halves(&values(s.batch * oh * ow * s.c_out, seed + 3, -1.0, 1.0)),
        wc,
    }
}

fn src_layout(case: &Case) -> Layout {
    Layout {
        pix: case.src_pix,
        img: case.shape.h * case.shape.w * case.src_pix,
    }
}

fn emulated(case: &Case, d: &Data) -> Vec<f16> {
    let s = &case.shape;
    let (oh, ow) = s.out_size().expect("a valid case");
    conv_mma(
        s,
        d.wc,
        (&d.src, src_layout(case)),
        &d.weight,
        &d.bias,
        case.act,
        case.residual.then_some(Residual {
            data: &d.res,
            layout: Layout::dense(oh, ow, s.c_out),
        }),
    )
}

/// The f64 oracle on the same FP16 values, rounded once to FP16, and the derived bound of each
/// element.
fn oracle(case: &Case, d: &Data) -> (Vec<f16>, Vec<f64>) {
    let s = &case.shape;
    let (oh, ow) = s.out_size().expect("a valid case");
    let (src, weight, res) = (wide(&d.src), wide(&d.weight), wide(&d.res));
    let bias = wide32(&d.bias);
    // The oracle reads `c_in` channels of each pixel, so give it a layout with the view's stride.
    let op = ConvOperands {
        src: &src,
        src_layout: src_layout(case),
        weight: &weight,
        wc: d.wc,
        bias: &bias,
        act: case.act,
        residual: case.residual.then_some(Residual {
            data: &res,
            layout: Layout::dense(oh, ow, s.c_out),
        }),
    };
    (
        round16(conv_oracle::<f64>(s, &op).into_iter()),
        conv_bound(s, &op),
    )
}

#[test]
fn the_tensor_core_conv_agrees_with_the_oracle_under_the_derived_bound() {
    for (i, case) in cases().iter().enumerate() {
        let d = data(case, 11 + 10 * i as u32);
        let (want, bound) = oracle(case, &d);
        let got = emulated(case, &d);
        for row in TILES {
            passes(row, case.name, &cmp16_bounded(&got, &want, &bound));
        }
    }
}

/// The convolution of `case` with an FP16 accumulator (`HFMA`: each product added and rounded to
/// FP16), the epilogue in FP32: the ACC16 path yolo.cu rejected.
fn conv_acc16(case: &Case, d: &Data) -> Vec<f16> {
    let s = &case.shape;
    let (oh, ow) = s.out_size().expect("a valid case");
    let layout = src_layout(case);
    let mut out = Vec::with_capacity(s.batch * oh * ow * s.c_out);
    for n in 0..s.batch {
        for y in 0..oh {
            for x in 0..ow {
                for o in 0..s.c_out {
                    let mut acc = f16::ZERO;
                    for ky in 0..s.k {
                        for kx in 0..s.k {
                            let iy = (y * s.stride + ky).checked_sub(s.pad).filter(|v| *v < s.h);
                            let ix = (x * s.stride + kx).checked_sub(s.pad).filter(|v| *v < s.w);
                            let (Some(iy), Some(ix)) = (iy, ix) else {
                                continue;
                            };
                            for c in 0..s.c_in {
                                let a = d.src[layout.at(n, iy * s.w + ix, c)].to_f32();
                                let b = d.weight[(o * s.k * s.k + ky * s.k + kx) * d.wc + c];
                                acc = f16::from_f32(b.to_f32().mul_add(a, acc.to_f32()));
                            }
                        }
                    }
                    let sum = acc.to_f32() + d.bias[o];
                    let residual = case
                        .residual
                        .then(|| d.res[Layout::dense(oh, ow, s.c_out).at(n, y * ow + x, o)]);
                    let v = match (residual, case.act) {
                        (r, Activation::ReluAfterResidual) => {
                            (sum + r.map_or(0.0, f16::to_f32)).max(0.0)
                        }
                        (r, act) => {
                            gpu_nn::reference::conv::activate(sum, act) + r.map_or(0.0, f16::to_f32)
                        }
                    };
                    out.push(f16::from_f32(v));
                }
            }
        }
    }
    out
}

/// The oracle on weights with `drop` set to zero: what a kernel that skips those terms computes.
fn without_terms(case: &Case, d: &Data, drop: impl Fn(usize, usize, usize) -> bool) -> Vec<f16> {
    let s = &case.shape;
    let mut weight = d.weight.clone();
    for o in 0..s.c_out {
        for tap in 0..s.k * s.k {
            for c in 0..s.c_in {
                if drop(o, tap, c) {
                    weight[(o * s.k * s.k + tap) * d.wc + c] = f16::ZERO;
                }
            }
        }
    }
    oracle(
        case,
        &Data {
            weight,
            ..d.clone()
        },
    )
    .0
}

#[test]
fn faults_a_tensor_core_conv_could_carry_miss_the_derived_bound() {
    let row = TILES[0];
    for (i, case) in cases().iter().enumerate() {
        let d = data(case, 11 + 10 * i as u32);
        let (want, bound) = oracle(case, &d);
        let got = emulated(case, &d);
        let s = &case.shape;
        let k_total = s.k * s.k * d.wc;
        let judge = |defect: &str, bad: &[f16]| {
            caught(
                row,
                &format!("{defect} [{}]", case.name),
                &cmp16_bounded(bad, &want, &bound),
            );
        };
        // One product left out: the last input channel of the centre tap.
        let centre = s.k * s.k / 2;
        judge(
            "one term dropped",
            &without_terms(case, &d, |_, tap, c| tap == centre && c + 1 == s.c_in),
        );
        // The last 16-wide slice of K left out: the tile edge where K is not a multiple of the tile.
        let last = (k_total - 1) / 16 * 16;
        judge(
            "the last K slice dropped",
            &without_terms(case, &d, |_, tap, c| tap * d.wc + c >= last),
        );
        // Every output written one pixel late from the second pixel on: a wrong tile offset.
        let late: Vec<f16> = got
            .iter()
            .take(s.c_out)
            .chain(got.iter().take(got.len() - s.c_out))
            .copied()
            .collect();
        judge("outputs written one pixel off", &late);
        judge("an FP16 accumulator", &conv_acc16(case, &d));
        // A 0.5 % gain error: a scale applied twice or a divisor of 256 for 255 is larger.
        let skewed: Vec<f16> = got
            .iter()
            .map(|v| f16::from_f32(v.to_f32() * 0.995))
            .collect();
        judge("a 0.5 % gain error", &skewed);
    }
}

/// Integer data in [-16, 16] (the CUTLASS testbeds fill FP16 operands with integers, `bits = 0`, and
/// compare with `TensorEquals`): every product and partial sum is an integer below 2^24, exact in
/// FP32 whatever the order or the truncation, so the output is the exact sum rounded once and the
/// kernel must match the oracle bit for bit. Sums past 2,048 land between FP16 steps of 2 and 4,
/// with ties, so the store's rounding mode is checked too.
fn integer_data(case: &Case, seed: u32) -> Data {
    let mut d = data(case, seed);
    let int = |v: &[f32]| -> Vec<f16> { v.iter().map(|x| f16::from_f32(x.floor())).collect() };
    let s = &case.shape;
    d.src = int(&values(d.src.len(), seed + 7, -16.0, 17.0));
    for (i, v) in d.src.iter_mut().enumerate() {
        if i % case.src_pix >= s.c_in {
            *v = f16::from_f32(1000.0);
        }
    }
    d.weight = int(&values(d.weight.len(), seed + 8, -16.0, 17.0));
    d.bias = values(s.c_out, seed + 9, -16.0, 17.0)
        .into_iter()
        .map(f32::floor)
        .collect();
    d.res = int(&values(d.res.len(), seed + 10, -16.0, 17.0));
    d
}

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn on_integer_data_the_tensor_core_conv_is_exact_and_a_truncating_store_is_caught() {
    let mut ties = 0;
    for (i, case) in cases().iter().enumerate() {
        let case = Case {
            act: Activation::None,
            ..*case
        };
        let d = integer_data(&case, 300 + i as u32);
        let s = &case.shape;
        let (oh, ow) = s.out_size().expect("a valid case");
        let (src, weight, res, bias) =
            (wide(&d.src), wide(&d.weight), wide(&d.res), wide32(&d.bias));
        let exact = conv_oracle::<f64>(
            s,
            &ConvOperands {
                src: &src,
                src_layout: src_layout(&case),
                weight: &weight,
                wc: d.wc,
                bias: &bias,
                act: Activation::None,
                residual: case.residual.then_some(Residual {
                    data: &res,
                    layout: Layout::dense(oh, ow, s.c_out),
                }),
            },
        );
        let want = round16(exact.iter().copied());
        assert_eq!(bits(&emulated(&case, &d)), bits(&want), "{}", case.name);
        ties += exact
            .iter()
            .filter(|v| v.abs() > 2048.0 && f64::from(f16::from_f64(**v)).to_bits() != v.to_bits())
            .count();
        // A store that truncates (`cvt.rz`) instead of rounding to nearest even.
        let truncated: Vec<f16> = exact
            .iter()
            .map(|v| {
                let near = f16::from_f64(*v);
                if f64::from(near).abs() > v.abs() {
                    f16::from_bits(near.to_bits() - 1)
                } else {
                    near
                }
            })
            .collect();
        if exact.iter().any(|v| v.abs() > 2048.0) {
            assert_ne!(
                bits(&truncated),
                bits(&want),
                "{}: the truncating store",
                case.name
            );
        }
    }
    assert!(
        ties > 0,
        "the integer cases reach the FP16 steps above 2,048"
    );
    eprintln!("integer data: {ties} sums above 2,048 needed rounding");
}

#[test]
fn the_padded_channels_never_reach_the_sum() {
    // c_in 20 is padded to a stride of 24; the padded weights are 1000, the padded inputs too.
    let s = shape(1, (5, 5), (20, 8), (3, 1, 1));
    let wc = 24;
    let mut w = values(8 * 9 * wc, 5, -0.5, 0.5);
    for (i, v) in w.iter_mut().enumerate() {
        if i % wc >= 20 {
            *v = 1000.0;
        }
    }
    let src = halves(&values(5 * 5 * 20, 6, -1.0, 1.0));
    let weight = halves(&w);
    let bias = vec![0.0f32; 8];
    let got = conv_mma(
        &s,
        wc,
        (&src, Layout::dense(5, 5, 20)),
        &weight,
        &bias,
        Activation::None,
        None,
    );
    let (src64, w64, bias64) = (wide(&src), wide(&weight), wide32(&bias));
    let op = ConvOperands {
        src: &src64,
        src_layout: Layout::dense(5, 5, 20),
        weight: &w64,
        wc,
        bias: &bias64,
        act: Activation::None,
        residual: None,
    };
    let want = round16(conv_oracle::<f64>(&s, &op).into_iter());
    let bound = conv_bound(&s, &op);
    for row in TILES {
        passes(row, "padded channels", &cmp16_bounded(&got, &want, &bound));
    }
}

fn attn_shape(batch: usize) -> AttnShape {
    AttnShape {
        batch,
        tokens: 72,
        heads: 2,
        key_dim: 32,
        head_dim: 64,
        scale: 32f32.powf(-0.5),
    }
}

fn qkv(shape: &AttnShape, seed: u32) -> (Vec<f16>, Layout) {
    let span = shape.heads * (2 * shape.key_dim + shape.head_dim);
    let layout = Layout::dense(shape.tokens, 1, span);
    (
        halves(&values(shape.batch * shape.tokens * span, seed, -1.5, 1.5)),
        layout,
    )
}

#[test]
fn both_attention_arms_agree_with_the_oracle_and_defects_are_caught() {
    let shape = attn_shape(2);
    let (qkv, layout) = qkv(&shape, 31);
    let oracle = attn_oracle::<f64>(&shape, &wide(&qkv), layout);
    let want = round16(oracle.ctx.iter().copied());
    let want_v = round16(oracle.v.iter().copied());
    let bound = attn_bound(&shape, &wide(&qkv), layout);
    for (arm, got) in [
        ("arm A, stride trick", attn_gemm(&shape, &qkv, layout)),
        ("arm B, fused", attn_flash(&shape, &qkv, layout)),
    ] {
        passes(
            "convmma_attn_f16",
            arm,
            &cmp16_bounded(&got.ctx, &want, &bound),
        );
        assert_eq!(got.v, want_v, "{arm}: the value copy is exact");
    }
    // A fused kernel that rescales its running sum wrongly shows as a gain error on the context.
    let got = attn_flash(&shape, &qkv, layout);
    let skewed: Vec<f16> = got
        .ctx
        .iter()
        .map(|v| f16::from_f32(v.to_f32() * 1.01))
        .collect();
    caught(
        "convmma_attn_f16",
        "a 1 % gain error on the context",
        &cmp16_bounded(&skewed, &want, &bound),
    );
}

#[test]
fn the_value_transpose_is_exact() {
    let shape = attn_shape(2);
    let (qkv, layout) = qkv(&shape, 5);
    let vt = vtrans(&shape, &qkv, layout);
    let span = 2 * shape.key_dim + shape.head_dim;
    let (n, hd) = (shape.tokens, shape.head_dim);
    for (image, head, c, token) in [(1, 1, 63, 71), (0, 0, 0, 0), (1, 0, 17, 40)] {
        let at = ((image * shape.heads + head) * hd + c) * n + token;
        assert_eq!(
            vt[at],
            qkv[layout.at(image, token, head * span + 2 * shape.key_dim + c)]
        );
    }
}

/// The FP16 path against the FP32 path on the same FP32 data: the inputs and weights are rounded
/// to FP16 (relative error up to 2^-11 each) and the output once more, so the relative L2 error
/// of a deep sum stays near 5e-4. The documented bound is 2e-3, and the FP32 path is the
/// reference of `docs/design/v080_rust/00_plan.md` section 7 rung 3.
#[test]
fn the_fp16_conv_stays_within_the_documented_bound_of_the_fp32_conv() {
    const BOUND: f64 = 2e-3;
    for (i, case) in cases().iter().enumerate() {
        let s = &case.shape;
        let wc = s.c_in.next_multiple_of(8);
        let (oh, ow) = s.out_size().expect("a valid case");
        let src = values(s.batch * s.h * s.w * s.c_in, 40 + i as u32, -2.0, 2.0);
        let weight = values(s.c_out * s.k * s.k * wc, 50 + i as u32, -0.5, 0.5);
        let bias = values(s.c_out, 60 + i as u32, -1.0, 1.0);
        let fp32 = conv_oracle::<f32>(
            s,
            &ConvOperands {
                src: &src,
                src_layout: Layout::dense(s.h, s.w, s.c_in),
                weight: &weight,
                wc,
                bias: &bias,
                act: case.act,
                residual: None,
            },
        );
        let fp16 = conv_mma(
            s,
            wc,
            (&halves(&src), Layout::dense(s.h, s.w, s.c_in)),
            &halves(&weight),
            &bias,
            case.act,
            None,
        );
        assert_eq!(fp16.len(), s.batch * oh * ow * s.c_out);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (a, b) in fp16.iter().zip(&fp32) {
            let (a, b) = (f64::from(a.to_f32()), f64::from(*b));
            num += (a - b) * (a - b);
            den += b * b;
        }
        let rel = (num / den).sqrt();
        eprintln!("fp16 against fp32 [{}]: relative L2 {rel:.2e}", case.name);
        assert!(rel < BOUND, "{}: relative L2 {rel:e}", case.name);
    }
    let _ = convmma::KEY_TILE;
}

#[test]
fn a_tolerance_row_exists_for_every_tile() {
    for row in TILES {
        let _ = tolerance(row);
    }
}

/// Plan 12 K2 (a): a per-channel `PReLU` slope in the epilogue rounds the convolution to FP16 first and
/// then scales the negative values, so the bytes are those of the convolution followed by the separate
/// `PReLU` layer, whatever the shape (odd output channels, a view of a wider buffer, a stride of 2).
#[test]
fn the_prelu_epilogue_is_the_conv_then_the_separate_prelu_bit_for_bit() {
    let mut negatives = 0;
    for (i, case) in cases().into_iter().enumerate() {
        let case = Case {
            act: Activation::None,
            residual: false,
            ..case
        };
        let d = data(&case, 40 + i as u32);
        let s = &case.shape;
        let (oh, ow) = s.out_size().expect("a valid case");
        let slope = values(s.c_out, 90 + i as u32, 0.0, 0.5);
        let two_steps = convmma::prelu(
            &MapShape {
                batch: s.batch,
                h: oh,
                w: ow,
                c: s.c_out,
            },
            (&emulated(&case, &d), Layout::dense(oh, ow, s.c_out)),
            &slope,
        );
        let mut fused = vec![f16::ZERO; two_steps.len()];
        let g = convmma::Geometry {
            shape: *s,
            wc: d.wc,
            w_stride: s.k * s.k * d.wc,
            src: src_layout(&case),
            src_z: 0,
            w_z: 0,
            dst: Layout::dense(oh, ow, s.c_out),
            dst_z: 0,
            groups: 1,
        };
        convmma::conv_into(
            &mut fused,
            &g,
            &MmaOperands {
                src: &d.src,
                weight: &d.weight,
                bias: &d.bias,
                act: Activation::None,
                alpha: 1.0,
                residual: None,
                slope: Some(&slope),
            },
        );
        assert_eq!(bits(&fused), bits(&two_steps), "{}", case.name);
        negatives += two_steps.iter().filter(|v| v.to_f32() < 0.0).count();
    }
    assert!(negatives > 100, "the cases must hold negative results");
}

#[test]
fn the_operands_struct_names_what_the_kernel_reads() {
    // The kernel takes `alpha` before the bias: scale 0.5 halves the sum, not the bias.
    let s = shape(1, (2, 2), (8, 8), (1, 1, 0));
    let src = halves(&[1.0; 2 * 2 * 8]);
    let weight = halves(&[0.25; 8 * 8]);
    let bias = vec![1.0f32; 8];
    let mut out = vec![f16::ZERO; 2 * 2 * 8];
    let g = convmma::Geometry {
        shape: s,
        wc: 8,
        w_stride: 8,
        src: Layout::dense(2, 2, 8),
        src_z: 0,
        w_z: 0,
        dst: Layout::dense(2, 2, 8),
        dst_z: 0,
        groups: 1,
    };
    convmma::conv_into(
        &mut out,
        &g,
        &MmaOperands {
            src: &src,
            weight: &weight,
            bias: &bias,
            act: Activation::None,
            alpha: 0.5,
            residual: None,
            slope: None,
        },
    );
    // sum = 8 * 0.25 = 2; 2 * 0.5 + 1 = 2.
    assert!(out.iter().all(|v| (v.to_f32() - 2.0).abs() < 1e-6));
}

// ---- the FP16 layers around the convolution (card P2.3, the FP16 lowering) ----

use gpu_nn::reference::conv::{conv_first_u8, dwconv};
use gpu_nn::reference::yolo::{maxpool5 as maxpool5_oracle, upsample2 as upsample2_oracle};
use gpu_nn::shape::MapShape;

fn bytes(len: usize, seed: u32) -> Vec<u8> {
    values(len, seed, 0.0, 255.999)
        .into_iter()
        .map(|v| v as u8)
        .collect()
}

#[test]
fn the_fp16_first_layer_agrees_with_the_oracle_and_a_wrong_scale_is_caught() {
    let s = shape(2, (11, 9), (3, 16), (3, 2, 1));
    let wc = 8;
    let src = bytes(2 * 3 * 11 * 9, 3);
    let weight = halves(&values(16 * 9 * wc, 4, -0.5, 0.5));
    let bias = values(16, 5, -1.0, 1.0);
    let got = convmma::first_u8(&s, &src, (&weight, wc), &bias, (Activation::Silu, false));
    let want = round16(
        conv_first_u8::<f64>(
            &s,
            &src,
            &wide(&weight),
            wc,
            &wide32(&bias),
            Activation::Silu,
            false,
        )
        .into_iter(),
    );
    let first_bound = |src: &[u8], centred: bool| {
        first_u8_bound(
            &s,
            src,
            (&wide(&weight), wc),
            &wide32(&bias),
            (Activation::Silu, centred),
        )
    };
    let bound = first_bound(&src, false);
    passes(
        "convmma_first_u8_f16",
        "3x3 s2 silu",
        &cmp16_bounded(&got, &want, &bound),
    );
    // The centred form `(v - 127.5) / 255` on its own pixels, and it differs from the plain one.
    let src_c = bytes(2 * 3 * 11 * 9, 13);
    let centred = convmma::first_u8(&s, &src_c, (&weight, wc), &bias, (Activation::Silu, true));
    let centred_want = round16(
        conv_first_u8::<f64>(
            &s,
            &src_c,
            &wide(&weight),
            wc,
            &wide32(&bias),
            Activation::Silu,
            true,
        )
        .into_iter(),
    );
    let centred_bound = first_bound(&src_c, true);
    passes(
        "convmma_first_u8_f16",
        "3x3 s2 silu centred",
        &cmp16_bounded(&centred, &centred_want, &centred_bound),
    );
    let plain = convmma::first_u8(&s, &src_c, (&weight, wc), &bias, (Activation::Silu, false));
    caught(
        "convmma_first_u8_f16",
        "the plain scale where the centred one is asked",
        &cmp16_bounded(&plain, &centred_want, &centred_bound),
    );
    // A kernel that divides by 256 instead of 255 is 0.4 % off.
    let scaled: Vec<f16> = got
        .iter()
        .map(|v| f16::from_f32(v.to_f32() * 0.996))
        .collect();
    caught(
        "convmma_first_u8_f16",
        "a divisor of 256",
        &cmp16_bounded(&scaled, &want, &bound),
    );
}

#[test]
fn the_fp16_depthwise_conv_agrees_with_the_oracle_with_a_residual_and_a_multiplier() {
    for (name, c_in, c_out, residual) in [("plain", 24, 24, true), ("multiplier 2", 12, 24, false)]
    {
        let s = shape(2, (9, 10), (c_in, c_out), (3, 1, 1));
        let src_layout = Layout::dense(9, 10, c_in);
        let src = halves(&values(2 * 9 * 10 * c_in, 7, -2.0, 2.0));
        let weight = values(9 * c_out, 8, -0.5, 0.5);
        let bias = values(c_out, 9, -1.0, 1.0);
        let res = halves(&values(2 * 9 * 10 * c_out, 10, -1.0, 1.0));
        let res_layout = Layout::dense(9, 10, c_out);
        let got = convmma::dw(
            &s,
            (&src, src_layout),
            (&weight, c_out),
            &bias,
            Activation::Silu,
            residual.then_some(Residual {
                data: &res,
                layout: res_layout,
            }),
        );
        let (src64, res64, w64, bias64) = (wide(&src), wide(&res), wide32(&weight), wide32(&bias));
        let op = ConvOperands {
            src: &src64,
            src_layout,
            weight: &w64,
            wc: c_out,
            bias: &bias64,
            act: Activation::Silu,
            residual: residual.then_some(Residual {
                data: &res64,
                layout: res_layout,
            }),
        };
        let want = round16(dwconv::<f64>(&s, &op).into_iter());
        let bound = dw_bound(&s, &op);
        passes("convmma_dw_f16", name, &cmp16_bounded(&got, &want, &bound));
        // The centre tap left out, and a 0.5 % gain error.
        let mut no_centre = w64.clone();
        no_centre[4 * c_out..5 * c_out].fill(0.0);
        let dropped = round16(
            dwconv::<f64>(
                &s,
                &ConvOperands {
                    weight: &no_centre,
                    ..op
                },
            )
            .into_iter(),
        );
        caught(
            "convmma_dw_f16",
            &format!("the centre tap dropped [{name}]"),
            &cmp16_bounded(&dropped, &want, &bound),
        );
        let skewed: Vec<f16> = got
            .iter()
            .map(|v| f16::from_f32(v.to_f32() * 0.995))
            .collect();
        caught(
            "convmma_dw_f16",
            &format!("a 0.5 % gain error [{name}]"),
            &cmp16_bounded(&skewed, &want, &bound),
        );
    }
}

#[test]
fn pools_upsample_and_casts_are_exact_and_the_flag_names_an_overflow() {
    let m = MapShape {
        batch: 2,
        h: 7,
        w: 9,
        c: 8,
    };
    let layout = Layout::dense(7, 9, 8);
    let mut raw = values(2 * 7 * 9 * 8, 12, -3.0, 3.0);
    raw[40] = f32::NAN;
    let src = halves(&raw);
    let pooled = convmma::maxpool5(&m, &src, layout);
    let want = round16(maxpool5_oracle::<f64>(&m, &wide(&src), layout).into_iter());
    // NaN compares unequal in value, so compare the bits.
    let bits = |v: &[f16]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&pooled),
        bits(&want),
        "the pool copies the winning bits"
    );
    let up = convmma::upsample2(&m, &src, layout);
    assert_eq!(bits(&up), bits(&upsample2_oracle(&m, &src, layout)));
    // The casts: exact one way, the flag only for what FP16 cannot hold.
    let finite = halves(&values(100, 13, -50.0, 50.0));
    let (wide_values, flag) = convmma::cast_to_f32(&finite);
    assert!(!flag);
    assert!(
        finite
            .iter()
            .zip(&wide_values)
            .all(|(h, f)| h.to_f32().to_bits() == f.to_bits())
    );
    let (_, flag) = convmma::cast_to_f32(&[f16::INFINITY]);
    assert!(flag, "an infinity from an overflowed layer raises the flag");
    let (narrow, flag) = convmma::cast_to_f16(&values(100, 14, -60_000.0, 60_000.0));
    assert!(!flag);
    assert_eq!(narrow.len(), 100);
    let (_, flag) = convmma::cast_to_f16(&[1.0, 70_000.0]);
    assert!(flag, "70,000 does not fit FP16");
    let (_, flag) = convmma::cast_to_f16(&[f32::NAN]);
    assert!(flag);
}

#[test]
fn the_fp16_max_blur_agrees_with_the_oracle_and_a_wrong_window_is_caught() {
    use gpu_nn::reference::conv::max_blur as max_blur_oracle;
    for (name, h, w) in [("even", 10, 12), ("odd", 9, 11)] {
        let m = MapShape {
            batch: 2,
            h,
            w,
            c: 16,
        };
        let layout = Layout::dense(h, w, 16);
        let src = halves(&values(2 * h * w * 16, 15, -3.0, 3.0));
        let weight = values(9 * 16, 16, -0.5, 0.5);
        let got = convmma::max_blur(&m, &src, layout, &weight);
        let want =
            round16(max_blur_oracle::<f64>(&m, &wide(&src), layout, &wide32(&weight)).into_iter());
        let bound = maxblur_bound(&m, &wide(&src), layout, &wide32(&weight));
        passes(
            "convmma_maxblur_f16",
            name,
            &cmp16_bounded(&got, &want, &bound),
        );
    }
    // The stem pool of the detector: a one-tap kernel makes it a 2 x 2 max at stride 2, exactly.
    let m = MapShape {
        batch: 1,
        h: 8,
        w: 8,
        c: 8,
    };
    let layout = Layout::dense(8, 8, 8);
    let src = halves(&values(8 * 8 * 8, 17, -3.0, 3.0));
    let mut one_tap = vec![0.0f32; 9 * 8];
    one_tap[..8].fill(1.0);
    let pooled = convmma::max_blur(&m, &src, layout, &one_tap);
    for y in 0..4 {
        for x in 0..4 {
            for c in 0..8 {
                let at = |dy: usize, dx: usize| src[((2 * y + dy) * 8 + 2 * x + dx) * 8 + c];
                let best = [at(0, 0), at(0, 1), at(1, 0), at(1, 1)]
                    .into_iter()
                    .fold(f16::NEG_INFINITY, f16::max);
                assert_eq!(pooled[(y * 4 + x) * 8 + c].to_bits(), best.to_bits());
            }
        }
    }
    // A kernel that blurs over a 3 x 3 window of unpooled values is far from the row.
    let weight = values(9 * 16, 16, -0.5, 0.5);
    let m = MapShape {
        batch: 2,
        h: 10,
        w: 12,
        c: 16,
    };
    let layout = Layout::dense(10, 12, 16);
    let src = halves(&values(2 * 10 * 12 * 16, 15, -3.0, 3.0));
    let want =
        round16(max_blur_oracle::<f64>(&m, &wide(&src), layout, &wide32(&weight)).into_iter());
    let bound = maxblur_bound(&m, &wide(&src), layout, &wide32(&weight));
    let shifted: Vec<f16> = want
        .iter()
        .skip(16)
        .chain(want.iter().take(16))
        .copied()
        .collect();
    caught(
        "convmma_maxblur_f16",
        "outputs shifted by one pixel",
        &cmp16_bounded(&shifted, &want, &bound),
    );
}

#[test]
fn the_fp16_prelu_scales_only_the_negative_values_and_is_exact() {
    use gpu_nn::reference::conv::prelu as prelu_oracle;
    let m = MapShape {
        batch: 2,
        h: 5,
        w: 7,
        c: 16,
    };
    let layout = Layout::dense(5, 7, 16);
    let mut raw = values(2 * 5 * 7 * 16, 18, -3.0, 3.0);
    raw[3] = f32::NAN;
    let src = halves(&raw);
    let slope = values(16, 19, 0.0, 0.5);
    let got = convmma::prelu(&m, (&src, layout), &slope);
    // The device multiplies in FP32 and rounds once; the oracle's f64 product rounds to the same FP16
    // except where the FP32 product sits on a tie, which these values do not hit.
    let want = round16(prelu_oracle::<f64>(&m, (&wide(&src), layout), &wide32(&slope)).into_iter());
    let bits = |v: &[f16]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want));
    assert!(got[3].is_nan(), "a NaN stays a NaN");
    // A slope applied to the positive side too is caught.
    let flipped: Vec<f16> = src
        .iter()
        .enumerate()
        .map(|(i, v)| f16::from_f32(v.to_f32().abs() * slope[i % 16]))
        .collect();
    caught(
        "convmma_prelu_f16",
        "the slope on every value",
        &cmp16(&flipped, &want),
    );
}
